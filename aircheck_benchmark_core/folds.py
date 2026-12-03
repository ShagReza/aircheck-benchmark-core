"""Cross-validation folds: made once per dataset, saved to files, and used by every model.

Methods (add a new one by writing a function that returns a list of `Fold`, or (folds, dict) when it
has choices worth reporting, and adding it to `METHODS`):
  random             KFold on shuffled rows
  stratified         StratifiedKFold: each fold keeps the label ratio
  cluster_positives  cluster the actives, hold out whole clusters, as `cv_method: 'cluster'` in
                     ml-pipeline-aircheck (`_build_cluster_folds` in model_utils.py) and the forks'
                     `cluster_cv_folds.ipynb`
  cluster_all        cluster every molecule, merge the clusters until each is big enough to be a
                     fold, and hold out one whole cluster per fold
  cluster_all_auto   cluster_all, trying steadily smaller fold sizes until enough folds come out, and
                     falling back to stratified folds if none do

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


def minmax_tanimoto(vector, matrix) -> np.ndarray:
    """Tanimoto between `vector` and each row of `matrix`, as sum(min)/sum(max).

    Cluster centres are means of binary fingerprints, so their values are fractional; this is the usual
    extension of Tanimoto to such vectors and gives the same number as the binary one for 0/1 input.
    """
    low = np.minimum(vector, matrix).sum(axis=1)
    high = np.maximum(vector, matrix).sum(axis=1)
    return np.divide(low, high, out=np.zeros(len(high), dtype=float), where=high > 0)


def _tanimoto_to_one(bits, counts, i) -> np.ndarray:
    """Binary Tanimoto similarity of every row of `bits` to row `i` (`counts` = bits per row)."""
    intersection = bits @ bits[i]
    union = counts + counts[i] - intersection
    return np.divide(intersection, union, out=np.zeros(len(bits), dtype=float), where=union > 0)


def maxmin_pick(fingerprints, rows, k) -> np.ndarray:
    """`k` of `rows` chosen to be as different from each other as possible (MaxMin / farthest point).

    Starts from the row least like the average of them all, then repeatedly adds the row whose closest
    already-picked molecule is the farthest away, which is what RDKit's MaxMinPicker does. Deterministic,
    and it needs no all-pairs matrix: one row against the rest per pick.
    """
    rows = np.asarray(rows)
    if k >= len(rows):
        return np.sort(rows)
    bits = (np.asarray(fingerprints)[rows] > 0).astype(np.int32)
    counts = bits.sum(axis=1)
    start = int(np.argmin(minmax_tanimoto(bits.mean(axis=0), bits)))  # the most unusual row, so no RNG
    picked = [start]
    closest = _tanimoto_to_one(bits, counts, start)  # similarity to the nearest picked row so far
    for _ in range(k - 1):
        closest[picked] = np.inf  # never pick the same row twice
        nxt = int(np.argmin(closest))  # the row whose nearest pick is the least similar
        picked.append(nxt)
        closest = np.minimum(closest, _tanimoto_to_one(bits, counts, nxt))
    return np.sort(rows[np.array(picked)])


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


def cluster_bitbirch(X, bitbirch_threshold=0.65, bitbirch_branching_factor=50,
                     bitbirch_merge="diameter", **_) -> np.ndarray:
    """BitBIRCH: builds a tree in one pass, so it needs no n x n distance matrix and scales to the
    whole file. Needs the `bitbirch` package (`pip install git+https://github.com/mqcomplab/bitbirch`).

    `bitbirch_threshold` is a Tanimoto *similarity*, so a higher value makes tighter, smaller and
    therefore more clusters. `bitbirch_merge` is the package's merge criterion ("diameter", "radius",
    "tolerance" or "tolerance_tough"); it has to be set before fitting, as the package keeps it in a
    module-level function.
    """
    try:
        from bitbirch import bitbirch as bb
    except ImportError as exc:  # pragma: no cover - depends on an optional package
        raise ImportError("The 'bitbirch' algorithm needs the bitbirch package: "
                          "pip install git+https://github.com/mqcomplab/bitbirch") from exc

    bb.set_merge(bitbirch_merge)
    if not hasattr(bb, "merge_accept"):
        raise ValueError(f"bitbirch does not know the merge criterion '{bitbirch_merge}'; "
                         "choose from diameter, radius, tolerance, tolerance_tough")
    # float32, not uint8: bitbirch keeps each cluster's column sums in the input's own dtype and
    # squares them, so a small integer type silently wraps around once a cluster passes ~255
    # molecules and the clustering comes out wrong (checked: uint8 gave ARI 0.12 against float32 on
    # 6,459 PGK2 molecules, with 4,213 overflow warnings). float32 gives cluster for cluster the same
    # answer as int64 at half the memory, which matters because this is the algorithm for big files.
    X = (np.asarray(X) > 0).astype(np.float32)
    model = bb.BitBirch(threshold=bitbirch_threshold, branching_factor=bitbirch_branching_factor)
    model.fit(X)
    labels = np.full(len(X), -1)
    for cluster_id, rows in enumerate(model.get_cluster_mol_ids()):
        labels[np.asarray(rows, dtype=int)] = cluster_id
    if (labels == -1).any():  # pragma: no cover - would mean bitbirch lost rows
        raise RuntimeError(f"bitbirch left {(labels == -1).sum():,} of {len(X):,} molecules unclustered")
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
                            bitbirch_branching_factor=50, bitbirch_merge="diameter",
                            test_pos_per_fold=100, test_neg_fraction=0.25,
                            max_active_share=0.5, test_pos_pick="random", seed=42):
    """Cluster-held-out folds, clustering the actives only.

    1. Cluster only the positives (`algorithm`, by default agglomerative into `n_clusters` groups).
    2. Each fold's test positives come from whole clusters (largest unused cluster first, topped up with the
       smallest ones until there are `test_pos_per_fold` positives). Every positive in those clusters is
       removed from that fold's training set, so each fold is tested on chemistry it has not trained on.
       `test_pos_pick` decides which of them are tested: "random" (the default, as ml-pipeline-aircheck
       did) or "maxmin", the farthest-point pick `cluster_all` uses, which spreads them across the cluster
       instead of letting chance bunch them together. "maxmin" gives different folds from the original.
    3. Test negatives are a random `test_neg_fraction` of all negatives, drawn fresh for each fold (so they
       can repeat across folds); the remaining negatives are used for training.
    4. Up to `n_folds` folds are built, stopping early when unused clusters run out: a fold always takes
       whole clusters, so there can never be more folds than clusters.
    5. A cluster holding more than `max_active_share` of all the actives is never used for a test set, so
       its actives stay in every fold's training set. Without it, the fold taking that cluster -- the
       largest is taken first -- would train on almost no actives. `max_active_share=1.0` turns the rule
       off, which is what `ml-pipeline-aircheck` did.

    Returns (folds, what the rule excluded).

    `fingerprints` holds one row per positive only (in the order of the positives in `labels`).
    Defaults are those of ml-pipeline-aircheck, except n_folds (10 there).
    """
    if test_pos_pick not in ("random", "maxmin"):
        raise ValueError(f"test_pos_pick must be 'random' or 'maxmin', not {test_pos_pick!r}")
    labels = np.asarray(labels).astype(int)
    pos_idx, neg_idx = np.where(labels == 1)[0], np.where(labels == 0)[0]
    if len(pos_idx) < test_pos_per_fold:
        raise ValueError(f"Only {len(pos_idx)} positives; need at least test_pos_per_fold = {test_pos_per_fold}")

    assigned = cluster_labels(fingerprints, algorithm, n_clusters=n_clusters, linkage=linkage, cutoff=cutoff,
                              bitbirch_threshold=bitbirch_threshold,
                              bitbirch_branching_factor=bitbirch_branching_factor,
                              bitbirch_merge=bitbirch_merge)
    if len(assigned) != len(pos_idx):
        raise ValueError(f"Got {len(assigned)} cluster ids for {len(pos_idx)} positives")
    cluster_to_pos = {cid: pos_idx[assigned == cid] for cid in np.unique(assigned)}
    limit = max_active_share * len(pos_idx)
    too_big = sorted(int(cid) for cid, members in cluster_to_pos.items() if len(members) > limit)
    excluded = {"excluded_clusters": too_big,
                "excluded_actives": sum(len(cluster_to_pos[cid]) for cid in too_big)}

    rng = np.random.default_rng(seed)
    unused = set(cluster_to_pos) - set(too_big)  # never a test set, so always in training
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
        if test_pos_pick == "maxmin":  # `fingerprints` has one row per positive, so map rows to positions
            among_positives = np.searchsorted(pos_idx, members)
            test_pos = pos_idx[maxmin_pick(fingerprints, among_positives, test_pos_per_fold)]
        else:
            test_pos = np.sort(rng.choice(members, size=test_pos_per_fold, replace=False))
        groups.append((test_pos, np.sort(members), selected))
        # One at a time, as in ml-pipeline-aircheck: `unused -= set(selected)` leaves the set in another
        # iteration order, which picks a different cluster when two have the same size
        for cid in selected:
            unused.discard(cid)
    if not groups:
        raise ValueError(f"No folds could be built from the clusters; try a smaller test_pos_per_fold"
                         + (f" ({len(too_big)} cluster(s) with over {max_active_share:.0%} of the actives "
                            f"were kept for training only)" if too_big else ""))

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
    return folds, {"method": "cluster_positives", "clusters": len(cluster_to_pos),
                   "test_pos_pick": test_pos_pick, **excluded}


# The settings `cluster_all_auto` tries, in order: (test actives per fold, inactives per active).
# Each rung halves the actives and the multiple, so the inactives asked for drop fourfold.
CLUSTER_ALL_LADDER = ((200, 20), (100, 10), (50, 5), (25, 2.5))


def _secondary_clusters(labels, sums_of, groups, pos_floor, neg_floor):
    """Merge clusters until every one holds `pos_floor` actives and `neg_floor` inactives.

    Takes the initial clusters ({id: row indices}) and a function giving a cluster's fingerprint sums.
    Returns the merged clusters, or None if they cannot all reach the floors (everything ends up as one).
    """
    groups = {cid: rows.copy() for cid, rows in groups.items()}
    sums = {cid: sums_of(rows) for cid, rows in groups.items()}
    n_pos = {cid: int(labels[rows].sum()) for cid, rows in groups.items()}
    n_neg = {cid: len(rows) - n_pos[cid] for cid, rows in groups.items()}

    def short_of(cid):  # below 1.0 means this cluster still fails a floor
        return min(n_pos[cid] / pos_floor, n_neg[cid] / neg_floor)

    while len(groups) > 1:
        failing = [cid for cid in groups if short_of(cid) < 1.0]
        if not failing:
            return groups
        source = min(failing, key=lambda cid: (short_of(cid), cid))  # furthest from passing goes first
        others = [cid for cid in groups if cid != source]
        centre = sums[source] / len(groups[source])
        centres = np.vstack([sums[cid] / len(groups[cid]) for cid in others])
        target = others[int(np.argmax(minmax_tanimoto(centre, centres)))]  # the closest cluster, any size
        groups[target] = np.concatenate([groups[target], groups[source]])
        sums[target] = sums[target] + sums[source]
        n_pos[target] += n_pos[source]
        n_neg[target] += n_neg[source]
        del groups[source], sums[source], n_pos[source], n_neg[source]
    return None  # one cluster left: no fold can have anything to train on


def _folds_from_clusters(labels, fingerprints, initial, groups, pos_floor, max_active_share=0.5) -> list:
    """One fold per cluster that may be held out: its test set, and all the other clusters for training.

    Both floors are only about which clusters are big enough to be folds; neither caps the test set. So a
    fold is tested on **every** inactive of its cluster, and on as many actives as the *smallest* fold can
    supply -- at least `pos_floor`, and the same number for every fold, so that hit@K has the same ceiling
    everywhere. Folds hold the same number of actives and differ in inactives.

    A cluster holding more than `max_active_share` of the file's actives never becomes a test fold, so it
    stays in training for every fold and no fold is left with too few actives to learn from. At most one
    cluster can hold more than half, so at most one is set aside this way.

    Returns (folds, what was decided: the test actives per fold and any cluster kept for training only).
    """
    limit = max_active_share * int(labels.sum())
    actives = {cid: int(labels[rows].sum()) for cid, rows in groups.items()}
    usable = [cid for cid in sorted(groups) if actives[cid] <= limit]
    held = [cid for cid in sorted(groups) if actives[cid] > limit]  # too many actives to ever hold out
    details = {"test_pos_used": 0, "training_only_clusters": [], "training_only_actives": 0}
    if held:  # the initial clusters it was merged from, and how many actives it keeps in every training set
        rows = np.concatenate([groups[cid] for cid in held])
        details["training_only_clusters"] = sorted(set(int(c) for c in initial[rows]))
        details["training_only_actives"] = int(labels[rows].sum())
    if not usable:
        return [], details
    n_test_pos = min(actives[cid] for cid in usable)  # what every fold can afford, never below pos_floor
    details["test_pos_used"] = n_test_pos
    folds = []
    for cid in sorted(usable, key=lambda c: (-actives[c], c)):
        rows = groups[cid]
        pos_rows, neg_rows = rows[labels[rows] == 1], rows[labels[rows] == 0]
        test_pos = maxmin_pick(fingerprints, pos_rows, n_test_pos)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[rows] = False  # the whole cluster is held out, not just the molecules being tested
        folds.append(Fold(np.where(train_mask)[0], np.sort(np.concatenate([test_pos, np.sort(neg_rows)])),
                          info={"clusters": sorted(set(int(c) for c in initial[rows])),
                                "unused_pos": len(pos_rows) - n_test_pos}))
    return folds, details


def _cluster_all_setup(labels, fingerprints, algorithm, n_clusters, linkage, cutoff, bitbirch_threshold,
                       bitbirch_branching_factor, bitbirch_merge):
    """Cluster every molecule once: the initial clusters, their rows, and how to sum fingerprints."""
    initial = cluster_labels(fingerprints, algorithm, n_clusters=n_clusters, linkage=linkage, cutoff=cutoff,
                             bitbirch_threshold=bitbirch_threshold,
                             bitbirch_branching_factor=bitbirch_branching_factor,
                             bitbirch_merge=bitbirch_merge)
    if len(initial) != len(labels):
        raise ValueError(f"Got {len(initial)} cluster ids for {len(labels)} molecules")
    bits = (np.asarray(fingerprints) > 0).astype(np.int32)
    groups = {int(cid): np.where(initial == cid)[0] for cid in np.unique(initial)}
    return initial, groups, (lambda rows: bits[rows].sum(axis=0))


def cluster_all_folds(labels, fingerprints, algorithm="agglomerative", n_clusters=20, linkage="average",
                      cutoff=0.35, bitbirch_threshold=0.65, bitbirch_branching_factor=50,
                      bitbirch_merge="diameter", test_pos_per_fold=100, neg_multiple=10,
                      max_active_share=0.5, seed=42) -> list:
    """Cluster-held-out folds, clustering every molecule and growing the clusters until each can be a fold.

    1. Cluster all the molecules with `algorithm` -> the initial clusters, each summarised by its centre
       (the mean of its binary fingerprints).
    2. While any cluster has fewer than `test_pos_per_fold` actives or fewer than
       `test_pos_per_fold * neg_multiple` inactives, take the cluster furthest from passing both and merge
       it into the closest cluster (`minmax_tanimoto` between centres), then update that centre.
    3. What is left are the secondary clusters, every one big enough to be a fold, and nothing is thrown
       away. Each becomes a fold, except one holding more than `max_active_share` of all the actives, which
       is kept for training only -- so the number of folds comes from the data, not from a setting.
    4. A fold's test set comes from its own cluster: all of its inactives, and as many actives as the
       smallest fold can supply (at least `test_pos_per_fold`, the same number for every fold), picked by
       `maxmin_pick` so they are as varied as possible. Both settings are floors for being a fold, not caps
       on the test set, so no more is left unused than the folds can match.
    5. A fold trains on every molecule of all the *other* secondary clusters, unchanged: the whole held-out
       cluster stays out of training, not only the molecules being tested.

    `fingerprints` holds one row per molecule, in the order of `labels`. `seed` is unused here (every step
    is deterministic) and kept so the setting is accepted. See `cluster_all_auto_folds` for the version that
    picks `test_pos_per_fold` and `neg_multiple` itself.
    """
    labels = np.asarray(labels).astype(int)
    n_test_neg = int(round(test_pos_per_fold * neg_multiple))
    for name, have, floor in (("actives", int(labels.sum()), test_pos_per_fold),
                              ("inactives", int((labels == 0).sum()), n_test_neg)):
        if have < 2 * floor:  # two folds is the least that leaves anything to train on
            raise ValueError(f"Only {have:,} {name}; two folds need {2 * floor:,} ({floor:,} each). "
                             f"Lower test_pos_per_fold or neg_multiple.")

    initial, groups, sums_of = _cluster_all_setup(labels, fingerprints, algorithm, n_clusters, linkage,
                                                  cutoff, bitbirch_threshold, bitbirch_branching_factor,
                                                  bitbirch_merge)
    merged = _secondary_clusters(labels, sums_of, groups, test_pos_per_fold, n_test_neg)
    folds, details = ([], {}) if merged is None else _folds_from_clusters(
        labels, fingerprints, initial, merged, test_pos_per_fold, max_active_share)
    if len(folds) < 2:
        raise ValueError(
            f"Only {len(folds)} fold(s) could be built: the data does not hold {test_pos_per_fold:,} actives "
            f"and {n_test_neg:,} inactives in each of two chemically separate groups (not counting a cluster "
            f"with over {max_active_share:.0%} of the actives, which is kept for training). Lower "
            f"test_pos_per_fold or neg_multiple, or use method 'cluster_all_auto'.")
    return folds, {"method": "cluster_all", "initial_clusters": len(groups),
                   "secondary_clusters": len(merged), "folds": len(folds),
                   "floors": {"test_pos_per_fold": test_pos_per_fold, "neg_multiple": neg_multiple,
                              "neg_floor": n_test_neg}, **details}


def cluster_all_auto_folds(labels, fingerprints, algorithm="agglomerative", n_clusters=20,
                           linkage="average", cutoff=0.35, bitbirch_threshold=0.65,
                           bitbirch_branching_factor=50, bitbirch_merge="diameter",
                           ladder=CLUSTER_ALL_LADDER, min_folds=3,
                           max_active_share=0.5, fallback="stratified", seed=42):
    """`cluster_all`, trying the settings of `ladder` until enough folds come out. Works on any file size.

    Each rung is (test actives per fold, inactives per active), from the most demanding down. A rung is
    taken as soon as it gives `min_folds` folds. The molecules are clustered once and only the merging is
    repeated, since the clustering does not depend on the rung.

    If no rung reaches `min_folds`, `fallback="stratified"` returns stratified folds instead -- a plain
    split with no chemistry held out, so its scores are not comparable with cluster folds; the JSON says so
    under `method_info`. `fallback=None` raises instead.

    Returns (folds, method_info): what was tried, what was chosen, and whether it fell back.
    """
    labels = np.asarray(labels).astype(int)
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    initial, groups, sums_of = _cluster_all_setup(labels, fingerprints, algorithm, n_clusters, linkage,
                                                  cutoff, bitbirch_threshold, bitbirch_branching_factor,
                                                  bitbirch_merge)
    attempts = []
    for test_pos, multiple in ladder:
        test_pos, n_test_neg = int(test_pos), int(round(test_pos * multiple))
        attempt = {"test_pos_per_fold": test_pos, "neg_multiple": multiple, "neg_floor": n_test_neg}
        if n_pos < 2 * test_pos or n_neg < 2 * n_test_neg:
            attempts.append({**attempt, "clusters": 0, "folds": 0, "why": "not enough actives or inactives"})
            continue
        merged = _secondary_clusters(labels, sums_of, groups, test_pos, n_test_neg)
        folds, details = ([], {}) if merged is None else _folds_from_clusters(
            labels, fingerprints, initial, merged, test_pos, max_active_share)
        attempts.append({**attempt, "clusters": 0 if merged is None else len(merged), "folds": len(folds)})
        if len(folds) >= min_folds:
            return folds, {"method": "cluster_all", "chosen": attempt, "attempts": attempts,
                           "initial_clusters": len(groups), "secondary_clusters": len(merged),
                           "fallback": None, **details}
    if fallback != "stratified":
        raise ValueError(f"No rung of the ladder gave {min_folds} folds, and no fallback was asked for. "
                         f"Tried: {attempts}")
    return stratified_folds(labels, n_folds=min_folds, seed=seed), {
        "method": "stratified", "chosen": None, "attempts": attempts, "initial_clusters": len(groups),
        "fallback": "stratified",
        "note": f"No rung gave {min_folds} cluster-held-out folds, so these are stratified folds: no "
                f"chemistry is held out and the scores do not compare with cluster folds."}


METHODS = {
    "random": random_folds,
    "stratified": stratified_folds,
    "cluster_positives": cluster_positives_folds,
    "cluster_all": cluster_all_folds,
    "cluster_all_auto": cluster_all_auto_folds,
}
# Which rows a method needs fingerprints for; a method not listed here needs none
FINGERPRINTS = {"cluster_positives": "positives", "cluster_all": "all", "cluster_all_auto": "all"}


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
    # A method may return the folds alone, or (folds, what it decided) when it has choices to report
    folds, method_info = folds if isinstance(folds, tuple) else (folds, None)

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
        "method_info": method_info,
        "nrows": nrows,
        "n_rows": len(df),
        "n_pos": int(labels.sum()),
        "n_folds": len(folds),
        "folds": [{"fold": i, "train": len(f.train), "test": len(f.test),
                   "train_pos": int(labels[f.train].sum()),
                   "train_neg": len(f.train) - int(labels[f.train].sum()),
                   "test_pos": int(labels[f.test].sum()),
                   "test_neg": len(f.test) - int(labels[f.test].sum()), **f.info}
                  for i, f in enumerate(folds)],
    }
    paths["info"].write_text(json.dumps(info, indent=2) + "\n")
    return paths


def load_folds(npz_path) -> list:
    """Read a folds .npz back as a list of (train indices, test indices)."""
    data = np.load(npz_path)
    n = len([k for k in data.files if k.endswith("_train")])
    return [(data[f"fold{i}_train"], data[f"fold{i}_test"]) for i in range(n)]
