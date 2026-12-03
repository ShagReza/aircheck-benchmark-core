# `cluster_positives`

A fold method in [folds.py](folds.py). It clusters the **actives only** and gives each fold whole clusters
of them to be tested on, so a fold is tested on chemistry it never trained on. It reproduces
`cv_method: 'cluster'` in `ml-pipeline-aircheck` (`_build_cluster_folds` in `model_utils.py`) and the forks'
`cluster_cv_folds.ipynb`, and was itself called `cluster` until core 0.2.0.

Its inactives are handled quite differently from [cluster_all](cluster_all.md), which clusters every
molecule: here each fold's test inactives are a random share of **all** the inactives, not the ones nearest
the held-out actives.

## Steps

1. Cluster the **actives** with `--algorithm` (default `agglomerative` into `--n-clusters` groups).
2. Set aside any cluster holding more than `--max-active-share` (0.5) of all the actives: it is never used
   for a test set, so its actives stay in every fold's training set. See below.
3. For each fold, up to `--n-folds`:
   - take the **largest unused** cluster, then add the **smallest** others until the chosen clusters hold
     at least `--test-pos-per-fold` (100) actives
   - pick exactly that many of them as the fold's **test actives**, by `--test-pos-pick`
   - mark those clusters used, so no other fold draws from them
4. Stop early when the unused clusters no longer hold `--test-pos-per-fold` actives between them. A fold
   takes whole clusters, so **there can never be more folds than clusters**: asking for more gives fewer.
5. **Each fold's test inactives** are a random `--test-neg-fraction` (0.25) of *all* the inactives, drawn
   fresh for each fold — so the same inactive can appear in several folds' test sets.
6. **Each fold's training set** is everything else: every inactive not drawn for its test set, and every
   active except those in the clusters that fold drew from. All the actives of those clusters are removed,
   not only the ones being tested — that is what makes it a held-out-chemistry test.

Defaults match `ml-pipeline-aircheck` except `--n-folds`, 5 here and 10 there.

### `--test-pos-pick`

A fold's clusters usually hold more actives than it tests on — 695 in one PGK2 cluster against 100 tested —
so something has to choose. `random` (the default) draws them with `--seed`, as `ml-pipeline-aircheck` did.
`maxmin` uses the farthest-point pick that [cluster_all](cluster_all.md) uses, which spreads the chosen
actives across the cluster instead of letting chance bunch them into one corner of it.

`maxmin` is the better test set, but it produces **different folds** from the original, so it is not the
default. The JSON records which was used.

### The `--max-active-share` rule

A fold takes the largest unused cluster first, so if one cluster holds most of the actives, the first fold
removes most of the actives from its own training set. On the PGK2 mock set clustered into 3 groups, that
left one fold training on **72 actives out of 2,000**, which can teach a model nothing.

Setting such a cluster aside instead keeps its actives in every training set. If no fold can then be built,
the method stops with an error naming the cause, rather than returning a fold that cannot learn.

`ml-pipeline-aircheck` had no such rule, so `--max-active-share 1.0` turns it off and reproduces the
original exactly. With the default 0.5 the folds are identical whenever no cluster holds half the actives,
which is the case for the AIRCHECK sets tested so far — and the JSON records `excluded_clusters`, so any
difference is visible.

## Settings

| Setting | What it does | Default |
|---|---|---|
| `--n-folds` | the most folds to build; fewer come out when the clusters run short | 5 |
| `--test-pos-per-fold` | test actives per fold | 100 |
| `--test-neg-fraction` | share of **all** the inactives in each fold's test set, drawn fresh per fold | 0.25 |
| `--test-pos-pick` | `random` (as ml-pipeline-aircheck) or `maxmin` (spread across the cluster) | `random` |
| `--max-active-share` | a cluster with more than this share of the actives is never tested on; 1.0 turns the rule off | 0.5 |

Only the actives are clustered, so the memory guard applies to the actives count, not the file size.

### Shared with the other methods

| Setting | What it does | Default |
|---|---|---|
| `--algorithm` | `agglomerative` (exactly `--n-clusters`, `--linkage`), `butina` (`--cutoff`) or `bitbirch` (`--bitbirch-threshold`, `--bitbirch-branching-factor`); the last two decide the cluster count themselves | `agglomerative` |
| `--n-clusters` / `--linkage` | agglomerative only | 20 / `average` |
| `--cutoff` | butina only: Tanimoto distance; lower = tighter, more clusters | 0.35 |
| `--bitbirch-threshold` / `--bitbirch-branching-factor` | bitbirch only; higher threshold = more clusters | 0.65 / 50 |
| `--bitbirch-merge` | bitbirch only: its merge criterion (`diameter`, `radius`, `tolerance`, `tolerance_tough`) | `diameter` |
| `--fingerprint-col` | the column clustered, read as binary (anything above 0 is a 1) | `ECFP4` |
| `--smiles-col` / `--label-col` | the other columns read | `SMILES` / `LABEL` |
| `--pos-filter-col` | a numeric column; actives outside `--pos-filter-min` / `--pos-filter-max` are **dropped** before clustering, so they are neither clustered, tested nor trained on. Off unless named. Useful when there are more actives than the clustering can hold, or to keep only the ones you trust | none / 5 / none |
| `--nrows` | use only the first N rows of the file | all |
| `--seed` | the random seed | 42 |

`agglomerative` and `butina` build an all-pairs distance matrix and raise a `MemoryError` naming the size
past `folds.MAX_PAIRWISE_GB` (8 GB); above that use `bitbirch`, which needs
`pip install git+https://github.com/mqcomplab/bitbirch`. `bitbirch` needs no distance matrix but does need a float32 copy of the fingerprints
(about 4 bytes per bit per molecule, so ~3.8 GB for 460,000 x 2,048 bits).

## What the JSON records

`<train name>_cluster_positives_cv_folds.json`, beside the `_cv_data.csv` (SMILES, LABEL, source_row) and
the `_cv_folds.npz` (the indices):

| | |
|---|---|
| Provenance | `core_version`, `created`, `method`, every setting, `train_file` and `train_sha256`, the columns used |
| Actives filter | `positive_filter`: the column, its thresholds and how many actives were dropped (`null` when unused) |
| `method_info` | how many `clusters` were found, and `excluded_clusters` / `excluded_actives` for the `--max-active-share` rule |
| Per fold | `train` / `test` totals, `train_pos`, `train_neg`, `test_pos`, `test_neg`, the `clusters` the fold drew from, and `held_out_pos`: actives removed from training but not tested |

`held_out_pos` is the number to watch. It is the actives that a fold neither trains on nor is tested on,
because they share a cluster with its test actives.
