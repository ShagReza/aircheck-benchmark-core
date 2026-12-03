"""How many distinct chemotypes a model's top K holds, not just how many hits.

Fifty hits from one scaffold are worth far less than ten hits from ten scaffolds: the first is one
lead series, the second is ten. `hit@K` cannot tell them apart. This clusters the test file's
**actives** and counts how many of those clusters appear among the hits in the top K.

    python -m aircheck_benchmark_core.cluster_recovery --test test.parquet --out recovery/ \\
        "MMELON fine-tuned=run1/predictions.csv" "MAMMAL=run2/predictions.csv"

Per K it reports `recovered@K` (clusters found, capped by both hit@K and the number of clusters) and
`recovered_frac@K` (of all the clusters there are, which is comparable between test files).

Only the actives are clustered, so this is cheap: a few thousand actives, not the whole file. The
clustering is done **once** and shared by every prediction file, so the models are compared on the
same chemotypes. The algorithms and their settings are `folds.cluster_labels`, the same ones that
make cluster folds, and the ranking is `metrics.hit_curve`, the same one `hit@K` is read off.

For the final test set only. A cross-validation fold is the wrong place for it: `cluster_all` holds
out one cluster by construction and `cluster_positives` holds out whole clusters, so the answer would
be 1 or 2 for every model and would measure the fold maker, not the model.

The number depends on the clustering, so a different `--cutoff` moves every score. It ranks models
against each other on one clustering; it is not a number to quote on its own. Needs matplotlib only
for `--plot` (`pip install aircheck-benchmark-core[plots]`).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .folds import CLUSTERERS, cluster_labels, fingerprint_bits, read_columns
from .metrics import HIT_KS, hit_curve, read_predictions

CLUSTER_SETTINGS = ("n_clusters", "linkage", "cutoff", "bitbirch_threshold", "bitbirch_branching_factor",
                    "bitbirch_merge")


def recovery_curve(labels, scores, clusters):
    """(K, recovered@K) for every K from 1 to rows: distinct active clusters among the top K.

    `clusters` is one cluster id per row, and is only read where the label is 1; give the inactives
    anything (-1 by convention). Recovery is a running count of clusters seen for the first time, so
    it is non-decreasing and can never pass the number of clusters or hit@K.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    clusters = np.asarray(clusters)
    order = np.argsort(-scores, kind="stable")  # the ranking metrics.hit_curve uses

    ranked_labels, ranked_clusters = labels[order], clusters[order]
    seen = set()
    first = np.zeros(len(order), dtype=np.int64)
    for i, (is_hit, cid) in enumerate(zip(ranked_labels, ranked_clusters)):
        if is_hit and cid not in seen:
            seen.add(cid)
            first[i] = 1
    return np.arange(1, len(order) + 1), np.cumsum(first)


def recovery_metrics(labels, scores, clusters, hit_ks=HIT_KS) -> dict:
    """recovered@K and recovered_frac@K per K. NaN where K is more than the split has rows."""
    _, recovered = recovery_curve(labels, scores, clusters)
    total = len({c for c, y in zip(np.asarray(clusters), np.asarray(labels).astype(int)) if y == 1})
    out = {}
    for k in hit_ks:
        got = float(recovered[k - 1]) if k <= len(recovered) else float("nan")
        out[f"recovered@{k}"] = got
        out[f"recovered_frac@{k}"] = got / total if total and k <= len(recovered) else float("nan")
    return out


def read_labels_and_active_bits(path, label_col="LABEL", fingerprint_col="ECFP4", nrows=None,
                                batch_size=512):
    """Labels for every row, but fingerprints for the actives only.

    The whole point of reading it this way: a hit-identification test file is almost all inactives,
    whose fingerprints are never clustered. Reading the fingerprint column for all of them is what
    runs a machine out of memory -- 20,000 rows of the 460,000-row PGK2 file already take 4 GB,
    because each fingerprint is a 4 KB string. Parquet is read batch by batch and every batch's
    inactives are dropped before the next one is read; a CSV is read whole, as it has to be.
    """
    path = Path(path)
    if path.suffix.lower() not in (".parquet", ".pq"):
        df = read_columns(path, [label_col, fingerprint_col], nrows=nrows)
        labels = df[label_col].to_numpy().astype(int)
        return labels, fingerprint_bits(df[fingerprint_col][labels == 1])

    labels, bits, seen = [], [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                                                   columns=[label_col, fingerprint_col]):
        part = batch.to_pandas()
        if nrows is not None:
            part = part.iloc[:max(0, nrows - seen)]
            if part.empty:
                break
        seen += len(part)
        y = part[label_col].to_numpy().astype(int)
        labels.append(y)
        if y.any():
            bits.append(fingerprint_bits(part[fingerprint_col][y == 1]))
        if nrows is not None and seen >= nrows:
            break
    if not bits:
        raise ValueError(f"{path} has no actives in column '{label_col}'")
    return np.concatenate(labels), np.vstack(bits)


def cluster_actives(labels, active_fingerprints, algorithm="butina", **settings):
    """Cluster ids for every row, from clustering the actives alone. Inactives get -1.

    `active_fingerprints` holds one row per active, in file order -- what
    `read_labels_and_active_bits` returns. Returns (cluster ids, what was done), the second for the
    JSON beside the results.
    """
    labels = np.asarray(labels).astype(int)
    pos = np.where(labels == 1)[0]
    if len(pos) < 2:
        raise ValueError(f"Clustering the actives needs at least 2 of them; the file has {len(pos)}")
    if len(active_fingerprints) != len(pos):
        raise ValueError(f"Got {len(active_fingerprints)} fingerprints for {len(pos)} actives")
    assigned = cluster_labels(active_fingerprints, algorithm, **settings)

    clusters = np.full(len(labels), -1, dtype=np.int64)
    clusters[pos] = assigned
    sizes = np.bincount(assigned.astype(int))
    info = {"algorithm": algorithm,
            "settings": {k: v for k, v in settings.items() if k in CLUSTER_SETTINGS},
            "actives_clustered": int(len(pos)),
            "clusters": int(len(sizes)),
            "singletons": int((sizes == 1).sum()),
            "largest_cluster": int(sizes.max())}
    return clusters, info


def score_files(test_path, file_map, label_col="LABEL", score_col="score", fingerprint_col="ECFP4",
                split="test", row_col="row", hit_ks=HIT_KS, nrows=None, algorithm="butina", **settings):
    """Cluster the test file's actives once, then score every prediction file against it.

    Predictions are lined up with the test file by their `row` column when they have one, and by
    position otherwise (which needs the same number of rows, in the same order).
    """
    labels, active_bits = read_labels_and_active_bits(test_path, label_col, fingerprint_col, nrows)
    clusters, info = cluster_actives(labels, active_bits, algorithm, **settings)
    info["test_file"] = str(test_path)
    info["rows"] = int(len(labels))
    info["actives"] = int(labels.sum())

    rows = []
    for name, path in file_map.items():
        df = read_predictions(path)
        for col in (label_col, score_col):
            if col not in df:
                raise ValueError(f"{path} has no '{col}' column; it has {list(df.columns)}")
        if "split" in df:
            df = df[df["split"].astype(str) == split]
            if df.empty:
                raise ValueError(f"{path} has no '{split}' split; it has {sorted(set(df['split']))}")

        if row_col in df:
            where = df[row_col].to_numpy().astype(int)
            if where.min() < 0 or where.max() >= len(labels):
                raise ValueError(f"{path}: '{row_col}' points outside the {len(labels):,}-row test file")
            these_clusters, these_labels = clusters[where], labels[where]
        elif len(df) == len(labels):
            these_clusters, these_labels = clusters, labels
        else:
            raise ValueError(f"{path} has {len(df):,} rows and the test file {len(labels):,}; "
                             f"add a '{row_col}' column to say which test row each prediction is")

        scores = df[score_col].astype(float)
        if scores.isna().any():  # unscored molecules rank last, as score_predictions does
            scores = scores.fillna(min(scores.min(), 0.0) - 1.0 if scores.notna().any() else -1.0)
        _, hits, _ = hit_curve(these_labels, scores)
        row = {"model": name, "n": len(df), "n_pos": int(np.asarray(these_labels).sum())}
        row.update({f"hit@{k}": float(hits[k - 1]) if k <= len(hits) else float("nan") for k in hit_ks})
        row.update(recovery_metrics(these_labels, scores, these_clusters, hit_ks))
        rows.append(row)
    return pd.DataFrame(rows), info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="+", metavar="NAME=PATH", help="one per model")
    p.add_argument("--test", required=True, help="the test file, for the labels and the fingerprints")
    p.add_argument("--out", default="cluster_recovery", help="folder for the CSV and the JSON")
    p.add_argument("--algorithm", default="butina", choices=sorted(CLUSTERERS),
                   help="how to cluster the actives (default butina, whose cluster count follows --cutoff)")
    p.add_argument("--cutoff", type=float, help="butina only: Tanimoto distance, lower = more clusters")
    p.add_argument("--n-clusters", type=int, help="agglomerative only")
    p.add_argument("--linkage", help="agglomerative only")
    p.add_argument("--bitbirch-threshold", type=float)
    p.add_argument("--bitbirch-branching-factor", type=int)
    p.add_argument("--bitbirch-merge", choices=["diameter", "radius", "tolerance", "tolerance_tough"])
    p.add_argument("--label-col", default="LABEL")
    p.add_argument("--score-col", default="score")
    p.add_argument("--fingerprint-col", default="ECFP4")
    p.add_argument("--split", default="test", help="which split of the predictions to use")
    p.add_argument("--hit-ks", type=int, nargs="+", default=list(HIT_KS))
    p.add_argument("--nrows", type=int, help="use only the first N rows of the test file")
    p.add_argument("--plot", action="store_true", help="also draw the recovery curves")
    args = p.parse_args(argv)

    file_map = {}
    for item in args.predictions:
        if "=" not in item:
            p.error(f"Expected NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        file_map[name] = path

    settings = {k: v for k, v in vars(args).items() if k in CLUSTER_SETTINGS and v is not None}
    table, info = score_files(args.test, file_map, args.label_col, args.score_col, args.fingerprint_col,
                              args.split, hit_ks=tuple(sorted(args.hit_ks, reverse=True)),
                              nrows=args.nrows, algorithm=args.algorithm, **settings)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "cluster_recovery.csv", index=False)
    (out / "cluster_recovery.json").write_text(json.dumps(info, indent=2) + "\n")

    print(f"{info['actives']:,} actives of {info['rows']:,} rows -> {info['clusters']:,} clusters "
          f"({info['algorithm']}, {info['settings'] or 'defaults'}); "
          f"{info['singletons']:,} singletons, largest {info['largest_cluster']:,}")
    shown = ["model", *[c for c in table.columns if c.startswith(("hit@", "recovered@"))]]
    print(table[shown].to_string(index=False))

    if args.plot:
        _plot(args, out, info, file_map, table)
    print(f"Saved {out / 'cluster_recovery.csv'} and {out / 'cluster_recovery.json'}")


def _plot(args, out, info, file_map, table):  # pragma: no cover - drawing only
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, active_bits = read_labels_and_active_bits(args.test, args.label_col, args.fingerprint_col,
                                                      args.nrows)
    settings = {k: v for k, v in vars(args).items() if k in CLUSTER_SETTINGS and v is not None}
    clusters, _ = cluster_actives(labels, active_bits, args.algorithm, **settings)
    max_k = max(args.hit_ks)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for name, path in file_map.items():
        df = read_predictions(path)
        if "split" in df:
            df = df[df["split"].astype(str) == args.split]
        where = df["row"].to_numpy().astype(int) if "row" in df else np.arange(len(labels))
        scores = df[args.score_col].astype(float).fillna(-1.0)
        k, recovered = recovery_curve(labels[where], scores, clusters[where])
        ax.plot(k[:max_k], recovered[:max_k], linewidth=2.2, label=name)
    ax.axhline(info["clusters"], color="gray", linestyle="--", linewidth=1,
               label=f"all {info['clusters']:,} clusters")
    ax.set_xlabel("K (molecules screened, best first)")
    ax.set_ylabel("clusters recovered")
    ax.set_title(f"Chemotype recovery — {info['algorithm']}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cluster_recovery.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out / 'cluster_recovery.png'}")


if __name__ == "__main__":
    main()
