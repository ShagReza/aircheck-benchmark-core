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

## Clustering and filtering

`--algorithm agglomerative` (default, exactly `--n-clusters` groups), `butina` (`--cutoff`) or `bitbirch`
(`--bitbirch-threshold`); the last two decide the number of clusters themselves. Only the actives are
clustered, so the all-pairs memory guard applies to the actives count, not the file size.

`--pos-filter-col` keeps only the actives a numeric column says are strong enough, e.g.
`--pos-filter-col target_count --pos-filter-min 10`. It applies before clustering, so weak actives are not
clustered, not tested and not trained on.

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
