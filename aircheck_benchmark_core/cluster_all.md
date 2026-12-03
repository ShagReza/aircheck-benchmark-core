# `cluster_all` and `cluster_all_auto`

Two fold methods in [folds.py](folds.py). Both hold out whole clusters of molecules, so a fold is tested on
chemistry it never trained on. `cluster_all` uses the fold size you give it; `cluster_all_auto` picks one.

They differ from `cluster_positives`, which clusters only the actives and gives every fold a random share of
all the inactives. Here everything is clustered, and a fold's inactives come from its own cluster.

## Steps

1. Cluster **all** molecules (actives and inactives) with `--algorithm` → the **initial clusters**.
2. Each cluster's centre is the mean of its binary fingerprints.
3. **Merge loop.** While any cluster fails either floor — fewer than `test_pos_per_fold` actives, or fewer
   than `test_pos_per_fold × neg_multiple` inactives:
   - pick the cluster furthest from passing, the smallest `min(actives / pos_floor, inactives / neg_floor)`
   - merge it into the **closest** cluster, by MinMax Tanimoto between centres, whatever that cluster's size
   - update that cluster's centre
4. Stop once every cluster passes both floors → the **secondary clusters**. Nothing is discarded.
5. A cluster holding more than `--max-active-share` (0.5) of all the actives is **kept for training only**
   and never held out. At most one cluster can hold more than half, so at most one is set aside.
6. **Every other secondary cluster becomes a fold**, so the number of folds comes from the data, not from
   `--n-folds`.
7. **A fold's test set** comes from its own cluster only:
   - *actives*: as many as the **smallest fold** can supply — at least `test_pos_per_fold`, and the same
     number in every fold — chosen by MaxMin (greedy farthest point) so they are as varied as possible
   - *inactives*: **all** of that cluster's inactives
8. **A fold's training set** is every molecule of all the other secondary clusters, the training-only one
   included, untouched — no rebalancing, no removal.

Both settings are **floors for qualifying as a fold, never caps on the test set**. Folds therefore hold the
same number of test actives and differ in test inactives.

### Why the two rules in steps 5 and 7

- **Step 5.** Merging concentrates: an active-rich cluster keeps absorbing neighbours in search of
  inactives, and holding such a cluster out leaves its fold almost nothing to learn from. On the PGK2 set
  one fold was left with 103 of 2,153 actives. Setting that cluster aside guarantees every fold at least
  half the actives.
- **Step 7.** `hit@K` cannot exceed the number of actives present, so folds with different active counts
  would have different ceilings and could not be compared. Taking what the smallest fold can match keeps
  the ceiling equal, while wasting as few actives as possible.

## `cluster_all_auto`

The same method, choosing the floors itself. It tries, in order:

| actives | × inactives | = inactives floor |
|---|---|---|
| 200 | 20 | 4,000 |
| 100 | 10 | 1,000 |
| 50 | 5 | 250 |
| 25 | 2.5 | 62 |

and takes the first rung that yields `--min-folds` (3) folds. Each rung asks for a quarter of the inactives
of the one before, so a small or lopsided file still produces folds. The molecules are clustered **once**;
only the merge loop repeats, since the clustering does not depend on the rung.

If no rung reaches `--min-folds`, it returns **`stratified`** folds instead (`--fallback none` raises).
Those hold out no chemistry, so they are an easier test and their scores must not be compared with cluster
folds — the JSON says so. Always check what it chose: a low rung means small test sets, and `hit@200` needs
a test set far bigger than 200.

## Settings

| Setting | What it does | Default |
|---|---|---|
| `--test-pos-per-fold` | actives a cluster needs to be a fold, and the least a fold is tested on | 100 |
| `--neg-multiple` | inactives per active a cluster needs to be a fold. A **floor**, not a cap: a fold is tested on all of its cluster's inactives | 10 |
| `--max-active-share` | a cluster with more than this share of the actives is kept for training only | 0.5 |
| `--min-folds` | `cluster_all_auto` only: folds a rung must give before it is taken | 3 |
| `--fallback` | `cluster_all_auto` only: `stratified`, or `none` to raise when no rung works | `stratified` |
| `ladder` | `cluster_all_auto` only, from Python: the (actives, inactives per active) rungs to try | 200×20, 100×10, 50×5, 25×2.5 |

`--n-folds` is not accepted: the fold count comes from the data. Every molecule is clustered, so the memory
guard applies to the whole file -- which is why a big file needs `bitbirch`.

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

`<train name>_<method>_cv_folds.json`, beside the `_cv_data.csv` (SMILES, LABEL, source_row) and the
`_cv_folds.npz` (the indices):

| | |
|---|---|
| Provenance | `core_version`, `created`, `method`, every setting, `train_file` and `train_sha256`, the columns used |
| Actives filter | `positive_filter`: the column, its thresholds and how many actives were dropped (`null` when unused) |
| `method_info` | every ladder rung tried and what it gave, the rung `chosen`, `test_pos_used`, `initial_clusters` → `secondary_clusters`, `training_only_clusters` with their `training_only_actives`, and `fallback` |
| Per fold | `train` / `test` totals, `train_pos`, `train_neg`, `test_pos`, `test_neg`, the initial `clusters` the held-out cluster holds, and `unused_pos` |

`sample_cluster_all_auto_cv_folds.json`, beside this file, is a real `cluster_all_auto` JSON (file name
and checksum blanked).

Every initial cluster id appears exactly once across the folds and `training_only_clusters`, and
`train_pos + test_pos + unused_pos` equals the file's actives for each fold, so both reconcile.
