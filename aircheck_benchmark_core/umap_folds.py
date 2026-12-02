"""Draw the folds of one or more methods on a single UMAP of the training file, for comparison.

One UMAP is fitted on every molecule of the file, so all the pictures share the same 2D space: a point sits
in the same place in every panel, and the methods can be compared by eye. Then one panel per fold shows
where that fold's training and test molecules are.

    python -m aircheck_benchmark_core.umap_folds --train train.parquet --out umap/

Writes, in `--out`: `folds/` (the fold files themselves, as `aircheck-bench make-folds` writes them),
`<method>_fold<i>.png` per fold, `<method>_overview.png` per method, and `umap.csv` with the coordinates.

Slow on big files -- UMAP is fitted on every molecule -- so this is a separate tool, not part of making
folds. Needs `pip install aircheck-benchmark-core[umap]` (umap-learn and matplotlib).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .folds import FINGERPRINTS, METHODS, fingerprint_bits, load_folds, make_folds, read_columns

# Light for inactives, dark for actives; grey for training, blue for test. Actives are drawn last and
# larger, since they are what the fold is really about.
STYLE = {
    "train_neg": dict(c="#d9d9d9", s=2, label="train, inactive", zorder=1),
    "test_neg": dict(c="#9ecae1", s=3, label="test, inactive", zorder=2),
    "unused": dict(c="#fdd0a2", s=14, label="held out, not tested", zorder=3, edgecolors="none"),
    "train_pos": dict(c="#525252", s=12, label="train, active", zorder=4),
    "test_pos": dict(c="#08519c", s=22, label="test, active", zorder=5),
}
ORDER = ["train_neg", "test_neg", "unused", "train_pos", "test_pos"]


def fit_umap(bits, n_neighbors=15, min_dist=0.1, metric="jaccard", seed=42) -> np.ndarray:
    """2D coordinates for every row, from one UMAP over the whole file."""
    try:
        import umap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Drawing folds needs umap-learn: pip install aircheck-benchmark-core[umap]") from exc
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=seed)
    return reducer.fit_transform(bits)


def fold_roles(n_points, where, train_idx, test_idx) -> np.ndarray:
    """One label per molecule for a single fold: train/test x active/inactive, or unused.

    `where` maps a row of the method's fold data to the row of the UMAP. A molecule can be in neither the
    training nor the test set -- an active held out with its cluster but not tested, or one the actives
    filter dropped -- and those are drawn apart, so the panels add up to every molecule in the file.
    """
    role = np.full(n_points, "unused", dtype=object)
    role[where[train_idx]] = "train"
    role[where[test_idx]] = "test"
    return role


def draw(ax, coords, role, labels, title):
    kinds = {"train_neg": (role == "train") & (labels == 0), "train_pos": (role == "train") & (labels == 1),
             "test_neg": (role == "test") & (labels == 0), "test_pos": (role == "test") & (labels == 1),
             "unused": role == "unused"}
    for kind in ORDER:
        picked = kinds[kind]
        if picked.any():
            ax.scatter(coords[picked, 0], coords[picked, 1], **STYLE[kind])
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="umap_folds", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training data (parquet or CSV)")
    parser.add_argument("--out", required=True, help="folder for the pictures, the fold files and umap.csv")
    parser.add_argument("--methods", default="cluster_positives,cluster_all_auto",
                        help=f"comma separated, from {sorted(m for m in METHODS if m in FINGERPRINTS)}")
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--label-col", default="LABEL")
    parser.add_argument("--fingerprint-col", default="ECFP4")
    parser.add_argument("--nrows", type=int, help="use only the first N rows")
    parser.add_argument("--n-clusters", type=int, help="passed to the fold methods")
    parser.add_argument("--pos-filter-col")
    parser.add_argument("--pos-filter-min", type=float, default=5.0)
    parser.add_argument("--pos-filter-max", type=float)
    parser.add_argument("--n-neighbors", type=int, default=15, help="UMAP: neighbours per point")
    parser.add_argument("--min-dist", type=float, default=0.1, help="UMAP: how tightly points may pack")
    parser.add_argument("--metric", default="jaccard", help="UMAP: distance on the binary fingerprints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown method(s) {unknown}; choose from {sorted(METHODS)}")

    # The same rows make_folds keeps, in the same order, so source_row lines the two up
    base = read_columns(args.train, [args.smiles_col, args.label_col, args.fingerprint_col], args.nrows)
    base["source_row"] = np.arange(len(base))
    base = base.dropna(subset=[args.label_col, args.fingerprint_col]).reset_index(drop=True)
    labels = base[args.label_col].astype(int).to_numpy()
    print(f"{len(base):,} molecules, {labels.sum():,} actives. Fitting UMAP ({args.metric})...")
    coords = fit_umap(fingerprint_bits(base[args.fingerprint_col]), args.n_neighbors, args.min_dist,
                      args.metric, args.seed)
    pd.DataFrame({"source_row": base.source_row, "LABEL": labels,
                  "umap_1": coords[:, 0], "umap_2": coords[:, 1]}).to_csv(out / "umap.csv", index=False)
    row_of = {int(r): i for i, r in enumerate(base.source_row)}

    settings = {k: v for k, v in (("n_clusters", args.n_clusters),) if v is not None}
    panels = []  # (method, fold number, roles) for the combined picture
    for method in methods:
        paths = make_folds(args.train, out / "folds", method=method, smiles_col=args.smiles_col,
                           label_col=args.label_col, fingerprint_col=args.fingerprint_col, nrows=args.nrows,
                           pos_filter_col=args.pos_filter_col, pos_filter_min=args.pos_filter_min,
                           pos_filter_max=args.pos_filter_max, **settings)
        data = pd.read_csv(paths["data"])
        where = np.array([row_of[int(r)] for r in data.source_row])  # fold row -> UMAP row
        folds = load_folds(paths["folds"])
        info = json.loads(paths["info"].read_text())
        print(f"{method}: {len(folds)} fold(s)")
        for i, (train_idx, test_idx) in enumerate(folds):
            role = fold_roles(len(base), where, train_idx, test_idx)
            counts = info["folds"][i]
            title = (f"{method} — fold {i}\ntrain {counts['train_pos']:,}+/{counts['train_neg']:,}−   "
                     f"test {counts['test_pos']:,}+/{counts['test_neg']:,}−")
            fig, ax = plt.subplots(figsize=(5, 5))
            draw(ax, coords, role, labels, title)
            ax.legend(loc="best", fontsize=7, markerscale=2, framealpha=0.9)
            fig.tight_layout()
            fig.savefig(out / f"{method}_fold{i}.png", dpi=150)
            plt.close(fig)
            panels.append((method, i, role, title))

    # One picture per method, and one with everything, so the folds can be compared side by side
    for name, chosen in [("all_methods", panels)] + [(m, [p for p in panels if p[0] == m]) for m in methods]:
        if not chosen:
            continue
        cols = min(4, len(chosen))
        rows = int(np.ceil(len(chosen) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows), squeeze=False)
        for ax, (_, _, role, title) in zip(axes.ravel(), chosen):
            draw(ax, coords, role, labels, title)
        for ax in axes.ravel()[len(chosen):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=STYLE[k]["c"], label=STYLE[k]["label"])
                   for k in ORDER]
        fig.legend(handles=handles, loc="lower center", ncol=len(ORDER), fontsize=9, frameon=False)
        fig.suptitle(f"Folds on one UMAP of {Path(args.train).name}", fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(out / f"{name}_overview.png", dpi=150)
        plt.close(fig)
    print(f"Saved {len(panels)} fold picture(s) and the overviews to {out}")


if __name__ == "__main__":
    main()
