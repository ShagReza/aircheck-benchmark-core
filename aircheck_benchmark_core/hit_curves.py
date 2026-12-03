"""Draw hit@K curves from prediction files, for the final test set or for cross-validation folds.

A hit@K curve is the running count of actives down a ranking: at K on the x axis, how many of the K
highest-scored molecules were hits. Where `hit@500` is one point, the curve is every point, so two
models that find the same number of hits but at different depths look different here.

    python -m aircheck_benchmark_core.hit_curves --out curves/ \\
        "MMELON fine-tuned=run1/predictions.csv" "MAMMAL=run2/predictions.csv"

Predictions are the same files `aircheck-bench score` reads (LABEL and score, optionally split), so
nothing is computed twice: the curve comes from `metrics.hit_curve`, the very function `hit@K` is read
off, on the same stable ranking. A file with no `split` column is one curve; a file with fold splits
gives one curve per fold, and `--split` picks which.

Writes `<out>/hit_curve.png` (one picture per split found) and `<out>/hit_curve.csv` with the numbers.

Each picture carries two baselines: the straight "random expected" line K * (actives / rows), and a
cloud of shuffled runs showing how much of a lead over that line is luck -- wide when actives are few.
Needs matplotlib (`pip install aircheck-benchmark-core[plots]`).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import _split_order, hit_curve, read_predictions

RANDOM_RUNS = 200  # shuffled rankings behind each picture; 0 leaves the cloud out


def curves_from_predictions(file_map, label_col="LABEL", score_col="score", split_col="split") -> dict:
    """{split: {name: (K, hit@K, random expected)}} for every prediction file in `file_map`.

    A molecule the model could not score is ranked last, exactly as `score_predictions` does, so the
    curve and the metrics table describe the same ranking.
    """
    out = {}
    for name, path in file_map.items():
        df = read_predictions(path)
        missing = [c for c in (label_col, score_col) if c not in df]
        if missing:
            raise ValueError(f"{path} has no column(s) {missing}; it has {list(df.columns)}")
        if split_col not in df:
            df = df.assign(**{split_col: "test"})
        for split, group in df.groupby(df[split_col].astype(str)):
            scores = group[score_col].astype(float)
            if scores.isna().any():
                scores = scores.fillna(min(scores.min(), 0.0) - 1.0 if scores.notna().any() else -1.0)
            out.setdefault(split, {})[name] = hit_curve(group[label_col], scores)
    return out


def random_cloud(labels, n_runs=RANDOM_RUNS, seed=42, max_k=None) -> np.ndarray:
    """`n_runs` hit@K curves from shuffling the labels, cut at `max_k`.

    Pass max_k on a big file: 200 runs over 460,000 rows is 736 MB without it.
    """
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)
    cut = len(labels) if max_k is None else min(max_k, len(labels))
    return np.array([np.cumsum(rng.permutation(labels))[:cut] for _ in range(n_runs)])


def draw(ax, curves, max_k=None, n_random_runs=RANDOM_RUNS, seed=42, show_hits=True):
    """One axes: a curve per name in `curves` ({name: (K, hits, random)}), over the two baselines."""
    cut = slice(None) if max_k is None else slice(0, max_k)
    k_ref, hits_ref, random_ref = next(iter(curves.values()))

    if n_random_runs:  # the cloud first, so the model curves sit on top of it
        labels = np.diff(np.concatenate([[0], hits_ref]))  # the ranked 0/1 labels back again
        for i, sim in enumerate(random_cloud(labels, n_random_runs, seed, max_k)):
            ax.plot(k_ref[:len(sim)], sim, color="lightgray", linewidth=0.8, alpha=0.25, zorder=1,
                    label=f"random, shuffled ({n_random_runs} runs)" if i == 0 else None)
    ax.plot(k_ref[cut], random_ref[cut], "--", color="#4292c6", linewidth=2, zorder=2,
            label="random, expected")

    for name, (k, hits, _) in curves.items():
        k, hits = k[cut], hits[cut]
        legend = f"{name} ({int(hits[-1])} of {int(hits_ref[-1])} @{len(hits):,})" if show_hits else name
        ax.plot(k, hits, linewidth=2.2, zorder=3, label=legend)

    ax.set_xlabel("K (molecules screened, best first)")
    ax.set_ylabel("hit@K (actives found)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def write_csv(curves_by_split, path, max_k=None):
    """Long-format numbers behind the pictures: split, model, K, hit@K, random expected."""
    rows = []
    for split, curves in curves_by_split.items():
        for name, (k, hits, rnd) in curves.items():
            cut = slice(None) if max_k is None else slice(0, max_k)
            rows.append(pd.DataFrame({"split": split, "model": name, "K": k[cut],
                                      "hit@K": hits[cut], "random": rnd[cut]}))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(path, index=False)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="+", metavar="NAME=PATH",
                   help="one per model, e.g. 'MMELON fine-tuned=run1/predictions.csv'")
    p.add_argument("--out", default="hit_curves", help="folder for the picture and the CSV")
    p.add_argument("--split", nargs="+", help="only these splits (e.g. test, or fold0 fold1)")
    p.add_argument("--max-k", type=int, help="cut the x axis at this K (default: the whole file)")
    p.add_argument("--label-col", default="LABEL")
    p.add_argument("--score-col", default="score")
    p.add_argument("--random-runs", type=int, default=RANDOM_RUNS, help="0 leaves the shuffled cloud out")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-hits-in-legend", action="store_true")
    p.add_argument("--title", default="hit@K")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    file_map = {}
    for item in args.predictions:
        if "=" not in item:
            p.error(f"Expected NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        file_map[name] = path

    by_split = curves_from_predictions(file_map, args.label_col, args.score_col)
    if args.split:
        unknown = [s for s in args.split if s not in by_split]
        if unknown:
            p.error(f"No split(s) {unknown} in the predictions; found {sorted(by_split)}")
        by_split = {s: by_split[s] for s in args.split}
    splits = sorted(by_split, key=_split_order)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cols = min(3, len(splits))
    rows = int(np.ceil(len(splits) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 4.6 * rows), squeeze=False)
    for ax, split in zip(axes.ravel(), splits):
        draw(ax, by_split[split], args.max_k, args.random_runs, args.seed, not args.no_hits_in_legend)
        ax.set_title(split)
    for ax in axes.ravel()[len(splits):]:
        ax.axis("off")
    fig.suptitle(args.title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "hit_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    table = write_csv({s: by_split[s] for s in splits}, out / "hit_curve.csv", args.max_k)
    print(f"{len(splits)} split(s): {', '.join(splits)}")
    print(f"Saved {out / 'hit_curve.png'} and {out / 'hit_curve.csv'} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
