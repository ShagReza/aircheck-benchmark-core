"""Cross-validation folds: made once per dataset, saved to files, and used by every model.

Methods (add a new one by writing a function that returns a list of `Fold` and adding it to `METHODS`):
  random             KFold on shuffled rows
  stratified         StratifiedKFold: each fold keeps the label ratio
  cluster_positives  cluster the actives, hold out whole clusters, as `cv_method: 'cluster'` in
                     ml-pipeline-aircheck (`_build_cluster_folds` in model_utils.py) and the forks'
                     `cluster_cv_folds.ipynb`
  cluster_all        cluster every molecule, actives and inactives, and give each fold whole clusters

The two cluster methods choose their clustering with `algorithm` (see `CLUSTERERS`): `agglomerative`
(the default, what ml-pipeline-aircheck used), `butina` or `bitbirch`.

`make_folds(pos_filter_col=...)` keeps only the actives a numeric column says are strong enough, e.g.
`pos_filter_col="target_count"` (at least 5 reads) or `pos_filter_col="target_zscore",
pos_filter_min=0.56`. Any column of the training file works; the inactives are never filtered.

Output of `make_folds` (in `out_dir`):
  <train name>_<method>_cv_data.csv    SMILES, LABEL, source_row: the rows the fold indices refer to
  <train name>_<method>_cv_folds.npz   fold0_train, fold0_test, fold1_train, ... (0-based rows of the CSV)
  <train name>_<method>_cv_folds.json  method, settings, input file checksum, core version, per-fold counts
"""

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import KFold, StratifiedKFold

from . import __version__

# `agglomerative` and `butina` build an n x n distance matrix, so their memory grows with the square of
# the number of molecules clustered. The guard turns an out-of-memory kill into a readable error.
MAX_PAIRWISE_GB = 8.0
BYTES_PER_PAIR = 16  # the live int32/float32 n x n arrays in tanimoto_distance, plus sklearn's copy


@dataclass
class Fold:
    train: np.ndarray  # 0-based row indices
    test: np.ndarray
    info: dict = field(default_factory=dict)  # method-specific details, saved in the JSON


def random_folds(labels, n_folds=5, seed=42) -> list:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [Fold(tr, te) for tr, te in kf.split(np.zeros(len(labels)))]


def stratified_folds(labels, n_folds=5, seed=42) -> list:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [Fold(tr, te) for tr, te in skf.split(np.zeros(len(labels)), labels)]


def tanimoto_distance(X) -> np.ndarray:
    """Pairwise Tanimoto distance between binary fingerprints (rows of X)."""
    X = (np.asarray(X) > 0).astype(np.int32)  # int32 counts, so large fingerprints cannot overflow
    intersection = X @ X.T
    bit_counts = X.sum(axis=1, keepdims=True)
    union = bit_counts + bit_counts.T - intersection
    sim = np.divide(intersection, union, out=np.zeros(intersection.shape, dtype=np.float32),
                    where=union != 0).astype(np.float32)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


# --- Clustering algorithms: fingerprints -> one cluster id per row -------------------------------------
# Each takes the binary fingerprint matrix and ignores the settings that are not its own, so a fold
# method can pass all of them through.

def cluster_agglomerative(X, n_clusters=20, linkage="average", **_) -> np.ndarray:
    """Agglomerative clustering on the Tanimoto distance matrix: exactly `n_clusters` groups."""
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed",
                                   linkage=linkage).fit_predict(tanimoto_distance(X))


def cluster_butina(X, cutoff=0.35, **_) -> np.ndarray:
    """Taylor-Butina clustering: the molecule with the most neighbours within `cutoff` Tanimoto distance
    claims all of its unclustered neighbours, then the next, until every molecule has a cluster.

    The number of clusters comes out of the data instead of being asked for. The same algorithm as
    RDKit's `Butina.ClusterData`, written here so core needs no RDKit.
    """
    neighbours = tanimoto_distance(X) <= cutoff
    labels = np.full(len(neighbours), -1)
    cluster_id = 0
    for i in np.argsort(-neighbours.sum(axis=1), kind="stable"):  # densest first, ties by row order
        if labels[i] != -1:
            continue
        labels[neighbours[i] & (labels == -1)] = cluster_id
        cluster_id += 1
    return labels


def cluster_bitbirch(X, bitbirch_threshold=0.65, bitbirch_branching_factor=50, **_) -> np.ndarray:
    """BitBIRCH: builds a tree in one pass, so it needs no n x n distance matrix and scales to the
    whole file. Needs the `bitbirch` package (`pip install git+https://github.com/mqcomplab/bitbirch`).

    UNTESTED: bitbirch is not installed in our environments yet, so this path has never been run.
    """
    try:
        from bitbirch.bitbirch import BitBirch
    except ImportError as exc:  # pragma: no cover - depends on an optional package
        raise ImportError("The 'bitbirch' algorithm needs the bitbirch package: "
                          "pip install git+https://github.com/mqcomplab/bitbirch") from exc

    X = (np.asarray(X) > 0).astype(np.uint8)
    model = BitBirch(threshold=bitbirch_threshold, branching_factor=bitbirch_branching_factor)
    model.fit(X)
    if hasattr(model, "labels_"):
        return np.asarray(model.labels_)
    labels = np.full(len(X), -1)  # older versions only list the row ids of each cluster
    for cluster_id, rows in enumerate(model.get_cluster_mol_ids()):
        labels[np.asarray(rows, dtype=int)] = cluster_id
    return labels


CLUSTERERS = {"agglomerative": cluster_agglomerative, "butina": cluster_butina, "bitbirch": cluster_bitbirch}
PAIRWISE = {"agglomerative", "butina"}  # need the n x n distance matrix


def _check_pairwise_size(n, algorithm):
    needed = n * n * BYTES_PER_PAIR / 1024 ** 3
    if needed > MAX_PAIRWISE_GB:
        raise MemoryError(
            f"'{algorithm}' needs an all-pairs distance matrix for {n:,} molecules: about "
            f"{needed:.1f} GB, over the {MAX_PAIRWISE_GB:.0f} GB guard. Use algorithm='bitbirch', "
            f"fewer rows (nrows=...), or raise folds.MAX_PAIRWISE_GB if the machine has the memory.")


def cluster_labels(X, algorithm="agglomerative", **settings) -> np.ndarray:
    """Cluster ids for the rows of X with the named algorithm; settings it does not use are ignored."""
    if algorithm not in CLUSTERERS:
        raise ValueError(f"Unknown algorithm '{algorithm}'; choose from {sorted(CLUSTERERS)}")
    if algorithm in PAIRWISE:
        _check_pairwise_size(len(X), algorithm)
    return np.asarray(CLUSTERERS[algorithm](X, **settings))


def cluster_positives_folds(labels, fingerprints, n_folds=5, algorithm="agglomerative", n_clusters=20,
                            linkage="average", cutoff=0.35, bitbirch_threshold=0.65,
                            bitbirch_branching_factor=50, test_pos_per_fold=100, test_neg_fraction=0.25,
                            seed=42) -> list:
    """Cluster-held-out folds, clustering the actives only.

    1. Cluster only the positives (`algorithm`, by default agglomerative into `n_clusters` groups).
    2. Each fold's test positives come from whole clusters (largest unused cluster first, topped up with the
       smallest ones until there are `test_pos_per_fold` positives). Every positive in those clusters is
       removed from that fold's training set, so each fold is tested on chemistry it has not trained on.
    3. Test negatives are a random `test_neg_fraction` of all negatives, drawn fresh for each fold (so they
       can repeat across folds); the remaining negatives are used for training.
    4. Up to `n_folds` folds are built, stopping early when unused clusters run out: a fold always takes
       whole clusters, so there can never be more folds than clusters.

    `fingerprints` holds one row per positive only (in the order of the positives in `labels`).
    Defaults are those of ml-pipeline-aircheck, except n_folds (10 there).
    """
    labels = np.asarray(labels).astype(int)
    pos_idx, neg_idx = np.where(labels == 1)[0], np.where(labels == 0)[0]
    if len(pos_idx) < test_pos_per_fold:
        raise ValueError(f"Only {len(pos_idx)} positives; need at least test_pos_per_fold = {test_pos_per_fold}")

    assigned = cluster_labels(fingerprints, algorithm, n_clusters=n_clusters, linkage=linkage, cutoff=cutoff,
                              bitbirch_threshold=bitbirch_threshold,
                              bitbirch_branching_factor=bitbirch_branching_factor)
    if len(assigned) != len(pos_idx):
        raise ValueError(f"Got {len(assigned)} cluster ids for {len(pos_idx)} positives")
    cluster_to_pos = {cid: pos_idx[assigned == cid] for cid in np.unique(assigned)}

    rng = np.random.default_rng(seed)
    unused = set(cluster_to_pos)
    groups = []  # (test positives, excluded positives, cluster ids) per fold
    while len(groups) < n_folds:
        available = sorted(((c, cluster_to_pos[c]) for c in unused), key=lambda x: len(x[1]), reverse=True)
        if not available or sum(len(m) for _, m in available) < test_pos_per_fold:
            break
        # Start from the largest unused cluster; add the smallest others until there are enough positives
        seed_cid, seed_members = available[0]
        selected, members = [seed_cid], list(seed_members)
        if len(members) < test_pos_per_fold:
            for cid, m in sorted(((c, cluster_to_pos[c]) for c in unused if c != seed_cid), key=lambda x: len(x[1])):
                if len(members) >= test_pos_per_fold:
                    break
                selected.append(cid)
                members.extend(m)
        if len(members) < test_pos_per_fold:
            break
        members = np.array(members)
        test_pos = np.sort(rng.choice(members, size=test_pos_per_fold, replace=False))
        groups.append((test_pos, np.sort(members), selected))
        # One at a time, as in ml-pipeline-aircheck: `unused -= set(selected)` leaves the set in another
        # iteration order, which picks a different cluster when two have the same size
        for cid in selected:
            unused.discard(cid)
    if not groups:
        raise ValueError("No folds could be built from the clusters; try a smaller test_pos_per_fold")

    rng = np.random.default_rng(seed)  # ml-pipeline-aircheck uses a fresh RNG with the same seed for the negatives
    n_test_neg = int(round(len(neg_idx) * test_neg_fraction))
    folds = []
    for test_pos, excluded_pos, selected in groups:
        test_neg = rng.choice(neg_idx, size=n_test_neg, replace=False)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test_neg] = False
        train_mask[excluded_pos] = False
        folds.append(Fold(np.where(train_mask)[0], np.sort(np.concatenate([test_pos, test_neg])),
                          info={"clusters": [int(c) for c in selected],
                                "held_out_pos": len(excluded_pos) - len(test_pos)}))
    return folds


def cluster_all_folds(labels, fingerprints, n_folds=5, algorithm="agglomerative", n_clusters=20,
                      linkage="average", cutoff=0.35, bitbirch_threshold=0.65,
                      bitbirch_branching_factor=50) -> list:
    """Cluster-held-out folds, clustering every molecule (actives and inactives).

    PROVISIONAL: the clustering part is settled, the way clusters become folds is a placeholder.
    1. Cluster all the molecules with `algorithm`.
    2. Spread whole clusters over `n_folds`: biggest active count first, each cluster going to the fold with
       the fewest actives so far (ties by fewest molecules), which keeps the folds comparable in size.
    3. A fold's test set is every molecule of its clusters; it trains on all the others. Unlike
       `cluster_positives`, the held-out negatives are chemically separated from training too, and every
       molecule is tested exactly once.

    `fingerprints` holds one row per molecule, in the order of `labels`. No seed: the assignment is
    deterministic.
    """
    labels = np.asarray(labels).astype(int)
    assigned = cluster_labels(fingerprints, algorithm, n_clusters=n_clusters, linkage=linkage, cutoff=cutoff,
                              bitbirch_threshold=bitbirch_threshold,
                              bitbirch_branching_factor=bitbirch_branching_factor)
    if len(assigned) != len(labels):
        raise ValueError(f"Got {len(assigned)} cluster ids for {len(labels)} molecules")
    clusters = {int(cid): np.where(assigned == cid)[0] for cid in np.unique(assigned)}
    if len(clusters) < n_folds:
        raise ValueError(f"{len(clusters)} cluster(s) cannot fill {n_folds} folds: a fold takes whole "
                         f"clusters, so ask for fewer folds or more clusters")

    # Largest active count first, so the folds that are hard to balance are placed while there is room
    order = sorted(clusters, key=lambda c: (-int(labels[clusters[c]].sum()), -len(clusters[c]), c))
    picked = [[] for _ in range(n_folds)]
    n_pos, n_rows = np.zeros(n_folds, dtype=int), np.zeros(n_folds, dtype=int)
    for cid in order:
        members = clusters[cid]
        fold = int(np.lexsort((np.arange(n_folds), n_rows, n_pos))[0])  # fewest actives, then fewest rows
        picked[fold].append(cid)
        n_pos[fold] += int(labels[members].sum())
        n_rows[fold] += len(members)

    folds = []
    for fold, cids in enumerate(picked):
        test = np.sort(np.concatenate([clusters[c] for c in cids]))
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test] = False
        folds.append(Fold(np.where(train_mask)[0], test,
                          info={"clusters": sorted(cids), "n_clusters": len(cids)}))
    return folds


METHODS = {
    "random": random_folds,
    "stratified": stratified_folds,
    "cluster_positives": cluster_positives_folds,
    "cluster_all": cluster_all_folds,
}
# Which rows a method needs fingerprints for; a method not listed here needs none
FINGERPRINTS = {"cluster_positives": "positives", "cluster_all": "all"}


def restrict_positives(df, label_col, column, minimum=None, maximum=None):
    """Keep only the actives whose `column` value is within [minimum, maximum]. Returns (df, what happened).

    Weak actives are dropped, not turned into inactives: a molecule that barely registered is not evidence
    of a non-binder. Inactives are kept whatever the column says, and an active with no value (NaN, as the
    PGK2 inactives have) does not pass. Nothing happens when `column` is None.
    """
    if column is None:
        return df, None
    if column not in df.columns:
        raise ValueError(f"No column '{column}' to filter the actives on; the file has {list(df.columns)}")
    values = pd.to_numeric(df[column], errors="coerce")
    passes = pd.Series(True, index=df.index)
    if minimum is not None:
        passes &= values >= minimum
    if maximum is not None:
        passes &= values <= maximum
    is_pos = df[label_col].astype(int) == 1
    keep = ~is_pos | passes.fillna(False)
    info = {"column": column, "min": minimum, "max": maximum,
            "positives_before": int(is_pos.sum()), "positives_kept": int((is_pos & keep).sum())}
    info["positives_dropped"] = info["positives_before"] - info["positives_kept"]
    if not info["positives_kept"]:
        raise ValueError(f"The filter on '{column}' left no actives at all ({info['positives_before']} "
                         f"had a value outside the range)")
    return df[keep].reset_index(drop=True), info


def read_columns(path, columns, nrows=None) -> pd.DataFrame:
    """Read only the given columns from a parquet or CSV file."""
    path = Path(path)
    if path.suffix.lower() in (".parquet", ".pq"):
        available = pq.ParquetFile(path).schema_arrow.names
        missing = [c for c in columns if c not in available]
        if missing:
            raise ValueError(f"{path.name} has no column(s) {missing}; available: {available}")
        df = pd.read_parquet(path, columns=columns)
    else:
        df = pd.read_csv(path, usecols=columns)
    return df.head(nrows) if nrows is not None else df


def fingerprint_bits(values) -> np.ndarray:
    """Fingerprints stored as arrays or as comma-separated strings -> 0/1 uint8 matrix."""
    rows = [np.fromstring(v, sep=",", dtype=np.float32) if isinstance(v, str) else np.asarray(v) for v in values]
    return (np.vstack(rows) > 0).astype(np.uint8)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_folds(train_path, out_dir, method="cluster_positives", smiles_col="SMILES", label_col="LABEL",
               fingerprint_col="ECFP4", nrows=None, pos_filter_col=None, pos_filter_min=5.0,
               pos_filter_max=None, **params) -> dict:
    """Build folds for one training file and save the CSV, .npz and .json. Returns their paths.

    `params` go to the method function (e.g. n_folds, seed, algorithm); missing ones take its defaults.
    `pos_filter_col` keeps only the actives whose value in that column is within
    [`pos_filter_min`, `pos_filter_max`]; without a column nothing is filtered (see `restrict_positives`).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'; choose from {sorted(METHODS)}")
    fn = METHODS[method]
    accepted = inspect.signature(fn).parameters
    unknown = [p for p in params if p not in accepted]
    if unknown:
        raise ValueError(f"Method '{method}' does not take {unknown}")
    settings = {name: p.default for name, p in accepted.items() if p.default is not inspect.Parameter.empty}
    settings.update(params)

    train_path, out_dir = Path(train_path).expanduser(), Path(out_dir).expanduser()
    fingerprint_rows = FINGERPRINTS.get(method)  # None, "positives" or "all"
    needs_fp = fingerprint_rows is not None
    wanted = [smiles_col, label_col] + ([fingerprint_col] if needs_fp else []) + \
             ([pos_filter_col] if pos_filter_col else [])
    df = read_columns(train_path, list(dict.fromkeys(wanted)), nrows)
    df["source_row"] = np.arange(len(df))  # row in the original file
    # Drop rows without a label (and, for cluster folds, without a fingerprint), then renumber
    df = df.dropna(subset=[label_col] + ([fingerprint_col] if needs_fp else [])).reset_index(drop=True)

    if not set(np.unique(df[label_col].astype(int))) <= {0, 1}:
        raise ValueError(f"Labels must be 0/1, found {np.unique(df[label_col])}")
    df, positive_filter = restrict_positives(df, label_col, pos_filter_col, pos_filter_min, pos_filter_max)
    labels = df[label_col].astype(int).to_numpy()
    if needs_fp:
        rows = df[fingerprint_col] if fingerprint_rows == "all" else df.loc[labels == 1, fingerprint_col]
        folds = fn(labels, fingerprint_bits(rows), **params)
        df = df.drop(columns=[fingerprint_col])
    else:
        folds = fn(labels, **params)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{train_path.stem}_{method}_cv"
    paths = {"data": out_dir / f"{stem}_data.csv", "folds": out_dir / f"{stem}_folds.npz",
             "info": out_dir / f"{stem}_folds.json"}

    df[[smiles_col, label_col, "source_row"]].to_csv(paths["data"], index=False)
    np.savez(paths["folds"], **{f"fold{i}_{part}": idx for i, f in enumerate(folds)
                               for part, idx in (("train", f.train), ("test", f.test))})
    info = {
        "core_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": method,
        "settings": settings,
        "train_file": str(train_path.resolve()),
        "train_sha256": file_sha256(train_path),
        "columns": {"smiles": smiles_col, "label": label_col, **({"fingerprint": fingerprint_col} if needs_fp else {})},
        "fingerprint_rows": fingerprint_rows,
        "positive_filter": positive_filter,
        "nrows": nrows,
        "n_rows": len(df),
        "n_pos": int(labels.sum()),
        "n_folds": len(folds),
        "folds": [{"fold": i, "train": len(f.train), "test": len(f.test), "train_pos": int(labels[f.train].sum()),
                   "test_pos": int(labels[f.test].sum()), **f.info} for i, f in enumerate(folds)],
    }
    paths["info"].write_text(json.dumps(info, indent=2) + "\n")
    return paths


def load_folds(npz_path) -> list:
    """Read a folds .npz back as a list of (train indices, test indices)."""
    data = np.load(npz_path)
    n = len([k for k in data.files if k.endswith("_train")])
    return [(data[f"fold{i}_train"], data[f"fold{i}_test"]) for i in range(n)]
