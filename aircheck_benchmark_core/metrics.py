"""Benchmark metrics: the same numbers for every model.

`compute_metrics` moved from the AIRCHECK notebooks of the MMELON and MAMMAL forks, where it had been copied
into 14 notebooks in 3 slightly different versions. Add a metric by writing a function that takes
(labels, scores, settings) and returns {name: value}, then adding it to `METRIC_GROUPS`.

Predictions file read by `score_predictions` / `aircheck-bench score` (CSV or parquet, one row per molecule):
  split   fold0, fold1, ... (CV fold test sets) or test (final test set); optional, missing = all "test"
  LABEL   0/1
  score   higher = more likely a hit; empty = the model could not score it (ranked last, counted in n_unscored)
  row     optional: row in the folds CSV (CV) or test file; needed to check the folds with `folds_npz`
Other columns (SMILES, pred, rank, ...) are ignored.
"""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

HIT_KS = (500, 200, 100, 50, 25)  # hit@K = number of label-1 molecules among the K highest-scored
THRESHOLD = 0.5  # score above this -> predicted 1 (only for precision, recall, specificity, accuracy, mcc)
BEDROC_ALPHA = 20.0  # BEDROC weight: 80% of the score comes from the first 100/alpha % of the ranking


def hit_curve(labels, scores):
    """The whole hit@K curve: (K, hit@K, hit@K of a random ranking), one entry per K from 1 to rows.

    hit@K is the running count of actives down the ranking, so the curve holds every K at once and
    `hit_metrics` just reads its values at HIT_KS off it -- the curve and the table can never disagree.
    The random line is the straight K * (actives / rows), what you would get by shuffling.
    """
    labels, scores = np.asarray(labels).astype(int), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")  # stable: ties keep file order, so runs are reproducible
    k = np.arange(1, len(labels) + 1)
    rate = labels.sum() / len(labels) if len(labels) else 0.0
    return k, np.cumsum(labels[order]), k * rate


def hit_metrics(labels, scores, hit_ks=HIT_KS, **_) -> dict:
    """hit@K (actives among the K highest-scored) and ef@K, the enrichment factor.

    ef@K = (hit@K / K) / (actives / rows): how many times more actives the top K holds than the split
    does overall. 1.0 is random, higher is better. hit@K cannot be compared between splits with
    different active rates -- cluster folds routinely differ two- or threefold -- and ef@K can.

    Both are NaN where K is more than the split has rows: the top K of fewer than K molecules is every
    molecule, so the number would say nothing about the ranking. ef@K is also NaN without actives.
    """
    _, hits, _ = hit_curve(labels, scores)
    rate = labels.sum() / len(labels) if len(labels) else 0.0
    out = {}
    for k in hit_ks:
        out[f"hit@{k}"] = float(hits[k - 1]) if k <= len(hits) else float("nan")
        out[f"ef@{k}"] = out[f"hit@{k}"] / k / rate if k <= len(hits) and rate else float("nan")
    return out


def bedroc(labels, scores, alpha=BEDROC_ALPHA, **_) -> float:
    """BEDROC (Truchon & Bayly 2007) over the whole ranking, in 0-1: one number for how far forward
    the actives are, with alpha deciding how much the front counts. 1.0 is a perfect ranking and 0.0
    the worst one, but random is NOT 0.5 -- its expected value falls with the active rate (about 0.06
    at 1% actives with alpha=20), so compare models on one split rather than the number to a half.

    This is the published form, over every row and every active. It is NOT the top-K form in
    ml-pipeline-aircheck, which takes the actives inside the top K as its own ideal and so returns a
    perfect 1.0 for a model that ranks one active first and misses the other nineteen.
    """
    n, n_pos = len(labels), int(labels.sum())
    if n_pos == 0 or n_pos == n:
        return float("nan")
    ranks = np.argsort(np.argsort(-scores, kind="stable"), kind="stable")[labels == 1] + 1
    ra = n_pos / n
    rie_sum = np.exp(-alpha * ranks / n).sum()
    random_sum = ra * (1 - np.exp(-alpha)) / (np.exp(alpha / n) - 1)
    rie = rie_sum / random_sum
    scale = ra * np.sinh(alpha / 2) / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra))
    return float(rie * scale + 1 / (1 - np.exp(alpha * (1 - ra))))


def ranking_metrics(labels, scores, alpha=BEDROC_ALPHA, **_) -> dict:
    both_classes = len(set(labels.tolist())) == 2
    return {
        "rocauc": float(roc_auc_score(labels, scores)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(labels, scores)) if both_classes else float("nan"),
        f"bedroc_a{alpha:g}": bedroc(labels, scores, alpha),
    }


def threshold_metrics(labels, scores, threshold=THRESHOLD, **_) -> dict:
    pred = scores > threshold
    tp, fp = int((pred & (labels == 1)).sum()), int((pred & (labels == 0)).sum())
    tn, fn = int((~pred & (labels == 0)).sum()), int((~pred & (labels == 1)).sum())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "accuracy": (tp + tn) / len(labels) if len(labels) else float("nan"),
        # The only one of these worth reading on an imbalanced split: a model that calls everything 0
        # scores 0.0 here while its accuracy sits near 1.0
        "mcc": float(matthews_corrcoef(labels, pred.astype(int))),
    }


METRIC_GROUPS = [hit_metrics, ranking_metrics, threshold_metrics]  # output order = this order


def compute_metrics(labels, scores, hit_ks=HIT_KS, threshold=THRESHOLD, alpha=BEDROC_ALPHA) -> dict:
    """All metrics for one set of 0/1 labels and scores."""
    labels, scores = np.asarray(labels).astype(int), np.asarray(scores, dtype=float)
    metrics = {}
    for group in METRIC_GROUPS:
        metrics.update(group(labels, scores, hit_ks=hit_ks, threshold=threshold, alpha=alpha))
    return metrics


def _split_order(split):
    m = re.fullmatch(r"fold(\d+)", str(split))
    return (0, int(m.group(1)), "") if m else (1, 0, str(split))


def check_folds(df, folds_npz, split_col="split", row_col="row"):
    """Raise if the fold predictions do not cover exactly each fold's test rows of the folds .npz."""
    from .folds import load_folds

    if row_col not in df:
        raise ValueError(f"Checking against folds needs a '{row_col}' column")
    folds = load_folds(folds_npz)
    found = sorted({s for s in df[split_col] if str(s).startswith("fold")}, key=_split_order)
    expected = [f"fold{i}" for i in range(len(folds))]
    if found != expected:
        raise ValueError(f"Fold splits {found} do not match the {len(folds)} folds in {folds_npz}")
    for i, (_, test_idx) in enumerate(folds):
        rows = df.loc[df[split_col] == f"fold{i}", row_col].to_numpy()
        if len(rows) != len(test_idx) or not np.array_equal(np.sort(rows), np.sort(test_idx)):
            raise ValueError(f"fold{i}: the predicted rows are not that fold's test rows in {folds_npz}")


def score_predictions(df, split_col="split", label_col="LABEL", score_col="score", hit_ks=HIT_KS,
                      threshold=THRESHOLD, folds_npz=None, row_col="row") -> pd.DataFrame:
    """Metrics per split, plus cv_mean and cv_std over the fold splits (if there are any)."""
    missing = [c for c in (label_col, score_col) if c not in df]
    if missing:
        raise ValueError(f"Predictions have no column(s) {missing}; available: {list(df.columns)}")
    if split_col not in df:
        df = df.assign(**{split_col: "test"})
    df = df.assign(**{split_col: df[split_col].astype(str)})
    if folds_npz is not None and df[split_col].str.fullmatch(r"fold\d+").any():
        check_folds(df, folds_npz, split_col, row_col)

    rows = []
    for split in sorted(df[split_col].unique(), key=_split_order):
        g = df[df[split_col] == split]
        scores = g[score_col].astype(float)
        # A molecule the model could not score (e.g. invalid SMILES) is ranked last and predicted 0
        n_unscored = int(scores.isna().sum())
        if n_unscored:
            scores = scores.fillna(min(scores.min(), 0.0) - 1.0 if scores.notna().any() else -1.0)
        rows.append({"split": split, "n": len(g), "n_pos": int(g[label_col].astype(int).sum()),
                     "n_unscored": n_unscored, **compute_metrics(g[label_col], scores, hit_ks, threshold)})
    table = pd.DataFrame(rows)

    fold_rows = table[table["split"].str.fullmatch(r"fold\d+")].drop(columns="split")
    if len(fold_rows):
        summary = pd.DataFrame([{"split": "cv_mean", **fold_rows.mean()},
                                {"split": "cv_std", **fold_rows.std()}])  # std over folds, ddof=1 as in the forks
        table = pd.concat([table, summary], ignore_index=True)
    return table


def read_predictions(path) -> pd.DataFrame:
    path = str(path)
    return pd.read_parquet(path) if path.lower().endswith((".parquet", ".pq")) else pd.read_csv(path)
