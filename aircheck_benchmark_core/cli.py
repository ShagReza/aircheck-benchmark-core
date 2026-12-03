"""Command line: `aircheck-bench make-folds | score | report ...` (add --help for the options)."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import __version__
from .folds import CLUSTERERS, METHODS, make_folds
from .metrics import HIT_KS, THRESHOLD, read_predictions, score_predictions
from .report import make_report

# Settings passed on to the fold method; left out on the command line -> the method's own default
FOLD_SETTINGS = ("n_folds", "seed", "algorithm", "n_clusters", "linkage", "cutoff", "bitbirch_threshold",
                 "bitbirch_branching_factor", "bitbirch_merge", "test_pos_per_fold", "test_neg_fraction",
                 "neg_multiple",
                 "min_folds", "max_active_share", "fallback", "test_pos_pick")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aircheck-bench", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-folds", help="build cross-validation folds for a training file")
    p.add_argument("--train", required=True, help="training data (parquet or CSV)")
    p.add_argument("--out", required=True, help="folder for the CSV, .npz and .json")
    p.add_argument("--method", default="cluster_positives", choices=sorted(METHODS))
    p.add_argument("--smiles-col", default="SMILES")
    p.add_argument("--label-col", default="LABEL")
    p.add_argument("--fingerprint-col", default="ECFP4", help="used by the cluster methods only")
    p.add_argument("--nrows", type=int, help="use only the first N rows")
    # Keeping only the strong actives: off unless a column is named
    p.add_argument("--pos-filter-col", help="a numeric column; actives outside the range below are dropped")
    p.add_argument("--pos-filter-min", type=float, default=5.0, help="lowest value an active may have (>=)")
    p.add_argument("--pos-filter-max", type=float, help="highest value an active may have (<=); no limit by default")
    # Method settings: left out -> the method's own default
    p.add_argument("--n-folds", type=int, help="not used by cluster_all, which gets its count from the data")
    p.add_argument("--seed", type=int, help="not used by cluster_all, which is deterministic")
    p.add_argument("--algorithm", choices=sorted(CLUSTERERS), help="cluster methods only: how to cluster")
    p.add_argument("--n-clusters", type=int, help="cluster methods, agglomerative only")
    p.add_argument("--linkage", help="cluster methods, agglomerative only")
    p.add_argument("--cutoff", type=float, help="cluster methods, butina only: Tanimoto distance cutoff")
    p.add_argument("--bitbirch-threshold", type=float, help="cluster methods, bitbirch only")
    p.add_argument("--bitbirch-branching-factor", type=int, help="cluster methods, bitbirch only")
    p.add_argument("--bitbirch-merge", choices=["diameter", "radius", "tolerance", "tolerance_tough"],
                   help="cluster methods, bitbirch only: its merge criterion (default diameter)")
    p.add_argument("--test-pos-per-fold", type=int, help="cluster methods: test actives per fold")
    p.add_argument("--test-neg-fraction", type=float, help="cluster_positives only: share of all inactives")
    p.add_argument("--test-pos-pick", choices=["random", "maxmin"],
                   help="cluster_positives only: how the test actives are chosen from the fold's clusters "
                        "(default random, as ml-pipeline-aircheck did; maxmin spreads them and gives "
                        "different folds)")
    p.add_argument("--neg-multiple", type=int,
                   help="cluster_all only: inactives per active a cluster needs to be a fold (default 10); "
                        "the test set then takes all of that cluster's inactives")
    p.add_argument("--max-active-share", type=float,
                   help="cluster_all methods: a cluster with more than this share of the actives is kept for "
                        "training only, never held out (default 0.5)")
    p.add_argument("--min-folds", type=int, help="cluster_all_auto only: folds a rung must give (default 3)")
    p.add_argument("--fallback", choices=["stratified", "none"],
                   help="cluster_all_auto only: what to do when no rung works (default stratified)")

    p = sub.add_parser("score", help="compute the metrics from a predictions file")
    p.add_argument("--predictions", required=True, help="predictions (CSV or parquet); see metrics.py for the columns")
    p.add_argument("--out", help="save the metrics table here (CSV)")
    p.add_argument("--folds", help="folds .npz: check that each fold's predictions are exactly its test rows")
    p.add_argument("--split-col", default="split")
    p.add_argument("--label-col", default="LABEL")
    p.add_argument("--score-col", default="score")
    p.add_argument("--row-col", default="row")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--hit-ks", type=int, nargs="+", default=list(HIT_KS))

    p = sub.add_parser("report", help="score every run under a results folder and write report.md + summary CSV")
    p.add_argument("--results", required=True, help="folder searched for run.json files (one model or all models)")
    p.add_argument("--out", help="report path (default: <results>/report.md); the CSV goes next to it")
    p.add_argument("--train", help="train file, for the Data section")
    p.add_argument("--test", help="test file, for the Data section")
    p.add_argument("--folds", help="folds .npz: check every run's fold predictions and describe the folds")
    p.add_argument("--title", help="report title (default: the results folder name)")
    p.add_argument("--smiles-col", default="SMILES")
    p.add_argument("--label-col", default="LABEL")

    args = parser.parse_args(argv)
    if args.command == "report":
        paths = make_report(args.results, out=args.out, train_path=args.train, test_path=args.test,
                            folds_npz=args.folds, title=args.title, smiles_col=args.smiles_col,
                            label_col=args.label_col)
        for path in paths.values():
            print(f"Saved {path}")
    elif args.command == "score":
        table = score_predictions(read_predictions(args.predictions), split_col=args.split_col,
                                  label_col=args.label_col, score_col=args.score_col, hit_ks=args.hit_ks,
                                  threshold=args.threshold, folds_npz=args.folds, row_col=args.row_col)
        with pd.option_context("display.width", 200, "display.max_columns", None):
            # Whole numbers (counts, hit@K) without decimals, the rest with 4
            print(table.to_string(index=False, float_format=lambda v: f"{v:.0f}" if float(v).is_integer() else f"{v:.4f}"))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.out, index=False)
            print(f"Saved {args.out}")
    elif args.command == "make-folds":
        params = {k: getattr(args, k) for k in FOLD_SETTINGS if getattr(args, k) is not None}
        paths = make_folds(args.train, args.out, method=args.method, smiles_col=args.smiles_col,
                           label_col=args.label_col, fingerprint_col=args.fingerprint_col, nrows=args.nrows,
                           pos_filter_col=args.pos_filter_col, pos_filter_min=args.pos_filter_min,
                           pos_filter_max=args.pos_filter_max, **params)
        info = json.loads(paths["info"].read_text())
        mi = info.get("method_info") or {}
        for a in mi.get("attempts", []):
            print(f"  tried {a['test_pos_per_fold']} actives and at least {a['neg_floor']} inactives "
                  f"per cluster -> {a['clusters']} cluster(s), {a['folds']} fold(s)")
        if "attempts" in mi:
            print(f"  -> {mi['note'] if mi['fallback'] else 'using ' + str(mi['chosen'])}")
        if mi.get("excluded_clusters"):
            print(f"  kept for training only: cluster(s) {mi['excluded_clusters']} with "
                  f"{mi['excluded_actives']:,} actives (over {info['settings']['max_active_share']:.0%})")
        if info["positive_filter"]:
            pf = info["positive_filter"]
            print(f"Actives filter on {pf['column']} (min={pf['min']}, max={pf['max']}): "
                  f"kept {pf['positives_kept']:,} of {pf['positives_before']:,}")
        print(f"{info['method']}: {info['n_folds']} fold(s) from {info['n_rows']:,} rows "
              f"({info['n_pos']:,} actives)")
        for f in info["folds"]:
            print(f"fold {f['fold']}: train={f['train']:,} ({f['train_pos']} pos)  test={f['test']:,} ({f['test_pos']} pos)")
        for path in paths.values():
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
