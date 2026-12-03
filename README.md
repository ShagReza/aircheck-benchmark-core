# aircheck-benchmark-core

Shared code for the AIRCHECK model benchmark, installed into every model's environment so all models use
the same cross-validation folds and the same metrics.

| Module | What it holds |
|---|---|
| `folds.py` | fold methods (`random`, `stratified`, `cluster_positives`, `cluster_all`), clustering algorithms, `make_folds` (build + save), `load_folds` |
| `metrics.py` | `compute_metrics` (hit@K and ef@K for K = 500/200/100/50/25, BEDROC, AUROC, PR AUC, MCC, precision, recall, specificity, accuracy), `score_predictions` |
| `report.py` | `make_report`: one report for any number of runs (methods and models) |
| `lgbm.py` | `train_and_score`: LightGBM on any model's embeddings (needs `lightgbm`) |
| `cli.py` | the `aircheck-bench` command: `make-folds`, `score`, `report` |
| `umap_folds.py` | draw the folds of several methods on one UMAP, to compare them (needs `[umap]`) |
| `hit_curves.py` | draw hit@K curves from prediction files, for the test set or per fold (needs `[plots]`) |
| `cluster_recovery.py` | how many distinct chemotypes a model's top K holds, for the test set |

## Install

While developing (edits to this repo take effect without reinstalling):
```bash
pip install -e ~/repos/aircheck-benchmark-core
```
For benchmark runs, pin a tag (e.g. in a fork's `aircheck/requirements-aircheck.txt`):
```
aircheck-benchmark-core @ git+ssh://git@github.com/ShagReza/aircheck-benchmark-core.git@v0.1.0
```

## Make folds

```bash
aircheck-bench make-folds --train train.parquet --out folds/ --method cluster_positives
aircheck-bench make-folds --help   # all options
```
Writes, in `--out`:
```
<train name>_<method>_cv_data.csv    SMILES, LABEL, source_row: the rows the fold indices refer to
<train name>_<method>_cv_folds.npz   fold0_train, fold0_test, fold1_train, ... (0-based rows of the CSV)
<train name>_<method>_cv_folds.json  method, settings, input file checksum, core version, per-fold counts
```

| `--method` | What a fold holds out |
|---|---|
| `random` | a random slice of the rows |
| `stratified` | a random slice that keeps the active rate |
| `cluster_positives` | whole clusters of **actives**, plus a random share of the inactives |
| `cluster_all` | one whole cluster of **all** molecules per fold, at a fold size you choose |
| `cluster_all_auto` | `cluster_all`, choosing the fold size itself; falls back to `stratified` |

`cluster_positives` reproduces `cv_method: 'cluster'` in `ml-pipeline-aircheck` (`_build_cluster_folds`) and
the forks' `cluster_cv_folds.ipynb`; it was called `cluster` until core 0.2.0, and its defaults are the
pipeline's except `--n-folds` (5 here, 10 there). A fold takes whole clusters, so there can never be more
folds than clusters: asking for more gives fewer. `--test-pos-pick maxmin` spreads a fold's test actives
across its clusters instead of drawing them at random, as the `cluster_all` methods do; it gives different
folds from the original, so `random` stays the default. Full description:
[cluster_positives.md](aircheck_benchmark_core/cluster_positives.md), and
[cluster_all.md](aircheck_benchmark_core/cluster_all.md) for the other two.

**`cluster_all`** clusters every molecule, then merges the cluster furthest from usable into its closest
neighbour until each holds `--test-pos-per-fold` actives and `--neg-multiple` times that many inactives.
Each surviving cluster is one fold: it is tested on that many actives (picked by MaxMin, so they are as
varied as possible) plus **all** of its own inactives, and trains on all the other clusters. The inactives
setting is only a floor for being a fold, not a cap on the test set, so folds hold the same number of actives
but differ in inactives. The fold count comes from the data, not `--n-folds`.

Merging concentrates, and holding out an active-rich cluster can leave its fold with almost no actives to
train on (103 of 2,153, on PGK2). So a cluster with more than `--max-active-share` (0.5) of the actives is
training-only, never held out — at most one cluster can be, and every fold then keeps at least half the
actives.

**`cluster_all_auto`** picks the fold size: it tries 200 actives ×20 inactives, then 100 ×10, 50 ×5, 25 ×2.5,
and takes the first rung giving `--min-folds` (3) folds. Each rung asks a quarter of the inactives of the one
before, so a small or lopsided file still yields folds. Clustering runs once; only the merging repeats.

If no rung works it returns **`stratified`** folds (`--fallback none` raises). Those hold out no chemistry, so
they are an easier test and must not be compared with cluster folds. `method_info` in the JSON records the
rung chosen, every rung tried, and any fallback — worth checking, since a low rung means small test sets and
`hit@200` needs far more than 200 rows.

**Clustering**, for all three cluster methods, on the `--fingerprint-col` (default `ECFP4`) read as binary:

| `--algorithm` | Number of clusters | Its settings, with defaults |
|---|---|---|
| `agglomerative` (default) | exactly `--n-clusters` | `--n-clusters` 20, `--linkage` average |
| `butina` | decided by the data | `--cutoff` 0.35 (Tanimoto distance: lower = tighter, more clusters) |
| `bitbirch` | decided by the data | `--bitbirch-threshold` 0.65 (higher = tighter, more clusters), `--bitbirch-branching-factor` 50, `--bitbirch-merge` `diameter` |

`--n-clusters` 20 comes from `cluster_positives`, which clusters only the actives. The `cluster_all` methods
cluster everything, so they usually want more — 60 or above on the files tested here.

The first two build an all-pairs distance matrix and raise a `MemoryError` naming the size past
`folds.MAX_PAIRWISE_GB` (8 GB), so use `bitbirch` above that. `bitbirch` needs
`pip install git+https://github.com/mqcomplab/bitbirch` (or `pip install -e '.[bitbirch]'`). `bitbirch` needs no distance matrix but does need a float32 copy of the fingerprints
(about 4 bytes per bit per molecule, so ~3.8 GB for 460,000 x 2,048 bits).

**Keeping only the strong actives**, for any method. Off unless you name a column:
```bash
--pos-filter-col target_count                           # at least 5 (the default minimum)
--pos-filter-col target_count --pos-filter-min 10        # stricter
--pos-filter-col target_zscore --pos-filter-min 0.56     # any numeric column, any threshold
```
Useful when there are more actives than the clustering can hold, or to train only on the actives you trust.
Those rows are dropped, not relabelled 0, and an active with no value (NaN) does not pass; inactives are
never touched. `--pos-filter-max` adds an upper limit. The JSON records what went as `positive_filter`.
Fewer actives can mean fewer folds, and the file names do not change, so give each condition its own `--out`.

### Seeing the folds

One UMAP is fitted on the whole training file, then each fold is drawn in that same 2D space, so the panels
compare directly:

```bash
pip install -e '.[umap]'
python -m aircheck_benchmark_core.umap_folds --train train.parquet --out umap/ \
    --methods cluster_positives,cluster_all_auto
```
Training molecules are grey and test molecules blue, dark for actives and light for inactives, with the
actives a cluster held out but did not test in orange. It writes one picture per fold, one per method and
one with everything, plus `umap.csv` and the fold files themselves. UMAP is fitted on every molecule, so
this is slow on a big file and deliberately separate from making folds.

`aircheck_benchmark_core/sample_umap_all_methods_overview.png` is an example of that last picture, and
`sample_cluster_all_auto_cv_folds.json` beside it an example fold file.

### Seeing the ranking

`hit@K` at a handful of K is a few points on a curve; this draws the whole thing, for the final test
set or one panel per fold:

```bash
pip install -e '.[plots]'
python -m aircheck_benchmark_core.hit_curves --out curves/ --max-k 500 \
    "MMELON fine-tuned=run1/predictions.csv" "MAMMAL=run2/predictions.csv"
```
It reads the same prediction files as `aircheck-bench score` and calls the same `metrics.hit_curve`
that `hit@K` is read off, so a curve and a table can never disagree. Each panel carries the straight
random line and a cloud of shuffled runs, which shows how much of a lead over random is luck. Writes
`hit_curve.png` and `hit_curve.csv` (split, model, K, hit@K, random).

| Option | What it does | Default |
|---|---|---|
| `NAME=PATH` | one per model, repeated; the name is the legend entry | required |
| `--out` | folder for the picture and the CSV | `hit_curves` |
| `--split` | only these splits, e.g. `--split test` or `--split fold0 fold1` | every split in the files |
| `--max-k` | cut the x axis at this K | the whole file |
| `--label-col` / `--score-col` | column names, matched exactly (case-sensitive) | `LABEL` / `score` |
| `--random-runs` | shuffled runs behind each panel; `0` leaves the cloud out (faster on a big file) | 200 |
| `--seed` | seed for those shuffles | 42 |
| `--no-hits-in-legend` | drop the "12 of 95 @500" counts from the legend | off |
| `--title` | figure title | `hit@K` |

A file with no `split` column is drawn as one panel named `test`; one with fold splits gives a panel
per fold. The split column itself must be called `split`.

### Chemotype recovery

Fifty hits from one scaffold are one lead series; ten hits from ten scaffolds are ten. `hit@K` cannot
tell them apart, so this clusters the test file's **actives** and counts how many of those clusters
appear among the hits in the top K:

```bash
python -m aircheck_benchmark_core.cluster_recovery --test test.parquet --out recovery/ \
    "MMELON fine-tuned=run1/predictions.csv" "MAMMAL=run2/predictions.csv"
```
```
 model  hit@200  recovered@200
 broad    200.0           77.0     <- 77 chemotypes
narrow    200.0            1.0     <- the same 200 hits, all one chemotype
```
Only the actives are clustered, so it is cheap, and the clustering is done once and shared by every
prediction file, so the models are compared on the same chemotypes. Writes `cluster_recovery.csv`
(hit@K, recovered@K, recovered_frac@K per model), `cluster_recovery.json` (the clustering, for the
record) and, with `--plot`, `cluster_recovery.png`.

| Option | What it does | Default |
|---|---|---|
| `NAME=PATH` | one per model, repeated | required |
| `--test` | the test file, for the labels and the fingerprints | required |
| `--algorithm` | `butina`, `agglomerative` or `bitbirch`, with the same settings as cluster folds (`--cutoff`, `--n-clusters`, `--linkage`, `--bitbirch-*`) | `butina` |
| `--split` | which split of the predictions to score | `test` |
| `--hit-ks` | the K values | 500 200 100 50 25 |
| `--label-col` / `--score-col` / `--fingerprint-col` | column names | `LABEL` / `score` / `ECFP4` |
| `--nrows` | use only the first N rows of the test file | all |
| `--plot` | also draw the recovery curves (needs `[plots]`) | off |

Predictions are lined up with the test file by their `row` column, or by position when there is none.
**For the final test set only:** a cluster fold holds out whole clusters by construction, so every
model would score 1 or 2 and the number would describe the fold maker, not the model. And since the
score depends on the clustering, use it to rank models on one clustering, not as a number on its own.

## Score predictions

Models write predictions only; the metrics are computed here, the same way for every model.
```bash
aircheck-bench score --predictions predictions.csv --out metrics.csv
aircheck-bench score --predictions predictions.csv --folds folds/train_cluster_cv_folds.npz   # also check the folds
```
Predictions file (CSV or parquet, one row per molecule):

| Column | |
|---|---|
| `split` | `fold0`, `fold1`, ... (CV fold test sets) or `test` (final test set). Optional: missing = all `test` |
| `LABEL` | 0/1 |
| `score` | higher = more likely a hit. Empty = the model could not score it (e.g. invalid SMILES): ranked last, counted in `n_unscored` |
| `row` | optional: row in the folds CSV (CV) or the test file. Needed for `--folds` |

`ef@K` is the enrichment factor, `(hit@K / K) / (actives / rows)`: 1.0 is random, higher is better.
Prefer it to `hit@K` when comparing folds, because cluster folds differ a lot in active rate and
`hit@K` does not account for that. `bedroc_a20` weighs the whole ranking with the front counting most
(1.0 perfect, 0.0 worst, random well below 0.5 and lower the rarer the actives). `mcc` is the one
threshold metric that stays honest on an imbalanced split: an all-zeros model scores 0.0 there and
0.997 on accuracy. The report shows hit@K, BEDROC, AUROC and PR AUC; every metric is in the
`_summary.csv` beside it.

`hit@K` is NaN (shown as `—`) where the split has fewer than K rows, since the top K of fewer than K
molecules is all of them and the count would say nothing; `--hit-ks` chooses the K values.

Other columns (SMILES, pred, rank, ...) are ignored, so the forks' current `predictions.csv` files can be
scored as they are. The output has one row per split, plus `cv_mean` and `cv_std` over the folds. With
`--folds`, it stops with an error unless each fold's predictions are exactly that fold's test rows.

## Report

Each run (one method of one model on one dataset) writes a folder with `predictions.csv` (format above) and a
`run.json`:
```json
{"model": "mammal", "method": "finetune", "name": "MAMMAL fine-tuned",
 "settings": {"epochs": 10, "lr": 2e-05}, "report_extras": {"selected epoch": 3},
 "hardware": "Tesla T4", "fork_commit": "abc1234", "core_version": "0.1.0"}
```
Only `model` and `method` are required. `report_extras` become extra columns in the CV table.

```bash
# All methods of one model
aircheck-bench report --results results/wdr91/mammal/
# Every model on the dataset, with the Data section and the fold check
aircheck-bench report --results results/wdr91/ \
    --train train.parquet --test test.parquet --folds folds/train_cluster_cv_folds.npz
```
It finds every `run.json` under `--results`, scores each run's predictions, and writes `report.md` (Data,
Setup, cross-validation mean ± std, test results for every non-fold split such as `test` and
`test_ensemble`) and `report_summary.csv` (every split and metric of every run). With `--folds`, every run's
fold predictions must be exactly that file's fold test rows.

## Use from Python

```python
from aircheck_benchmark_core.folds import load_folds
from aircheck_benchmark_core.metrics import compute_metrics

for train_idx, test_idx in load_folds("folds/train_cluster_cv_folds.npz"):
    ...
metrics = compute_metrics(labels, scores)
```

## Add a metric

Write a function in `metrics.py` that takes `(labels, scores, **settings)` and returns `{name: value}`, then
add it to `METRIC_GROUPS`. It appears in every `compute_metrics` result and in `aircheck-bench score`.

## Add a fold method

Write a function in `folds.py` that takes `labels` (plus its settings, with defaults) and returns a list of
`Fold(train, test)` — or `(folds, dict)` when it makes choices worth reporting, which land in the JSON as
`method_info` — then add it to `METHODS`. It becomes available as `--method <name>`. A method that needs
fingerprints takes them as its second argument and is listed in `FINGERPRINTS` as needing them for the
`"positives"` or for `"all"` rows.

Settings are read from the function's signature, so each one needs a default, every default is written down
in exactly one place, and the JSON records them all. Passing a setting a method does not take is an error.

## Add a clustering algorithm

Write a function in `folds.py` that takes the binary fingerprint matrix plus `**_` (so it can ignore the
other algorithms' settings) and returns one cluster id per row, then add it to `CLUSTERERS`. Add it to
`PAIRWISE` as well if it builds an n x n matrix, so the memory guard covers it. For its settings to be
reachable from the command line, add them to the cluster methods' signatures and to `cli.py`.
