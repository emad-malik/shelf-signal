# Controlled DEC autoencoder pretraining experiment

## Question and scope

For the existing 115,051 Electronics train-window users and fixed 20-PC representation, which changes in the autoencoder pretraining procedure are associated with changes in the resulting AEKM and DEC partitions? The earlier fixed-embedding control found K-Means itself was stable for the three tested seeds, while AEKM partitions varied across saved encoders. Those saved encoders changed several random factors at once. This experiment separates those factors within a small, explicitly bounded design; it is a diagnostic of the existing DEC recipe, not a search for a high-scoring seed.

Review-history categories reflect observed review engagement, including negative reviews. They are not purchases or proven preferences. The retrospectively selected returning reviewers are not all Amazon customers. Shrunk ratings are not raw ratings.

## Design

| Run | 10% pretraining holdout seed | Network initialisation seed | Minibatch order seed |
|---|---:|---:|---:|
| A | 0 | 0 | 0 |
| B | 0 | 1 | 0 |
| C | 0 | 0 | 1 |
| D | 0 | 1 | 1 |
| E | 1 | 0 | 0 |
| F | 2 | 0 | 0 |

Runs A–D form a 2×2 design with the same holdout: A–B and C–D vary initialisation; A–C and B–D vary order. Comparing both paired effects exposes dependence on the other factor; ARI is a partition similarity, not a linear response for a conventional factorial effect estimate. A/E/F are a separate exploratory holdout-split comparison at fixed seeds. The changed holdout also changes the training subset and row order, so it estimates the combined effect of the split on training and model selection, not a pure validation-selection effect. Only two levels for each factor and one baseline split are used; interactions with other seeds and general population uncertainty remain unresolved.

Keep the saved reference recipe: 20→64→32→10 mirrored autoencoder; Adam MSE, learning rate 0.001, batches of 256, 100-epoch cap, 10% holdout, 0.1% relative improvement and patience 10. This script independently seeds the three sources of variation instead of coupling them. Data, scaling and PCA remain fixed; PCA was fitted across the train-window users, including the pretraining holdout. Thus the holdout is for reconstruction monitoring, not an independent dataset evaluation.

For each of the six pretrained encoders, apply the unchanged reference K-Means initialisation (`n_init=20`, seed 0), then DEC refinement (seed 0, fixed order and same 100-update cap) at K=5 and K=10. The separate AEKM and DEC outputs allow the effect of each pretraining variation to be compared before and after refinement. Fixing the downstream seed limits one source of variation; the experiment does not demonstrate that all possible downstream seeds are stable. The earlier control already checked three K-Means seeds on each saved encoder.

## Interpretation and outcomes

The script writes `one_factor_pairs.csv`: ARIs on the same users for each pair differing in exactly one factor, separately for AEKM and DEC and for each K. Examine every pair, not only averages. `runs.csv` reports best epochs and held-out MSE, AEKM-vs-DEC ARI, refinement stopping and sizes. Model checkpoints, per-epoch histories, per-user label parquet files and DEC change histories are also retained for further review. A low ARI after changing one factor is evidence of sensitivity under the matched conditions; similar ARIs do not establish reproducibility across all possible seeds. Pretraining holdout losses for E/F use different users and are not strictly paired.

Check whether a factor's differences persist after DEC refinement. A locally converged run is not necessarily seed-stable. Treat any capped run as non-converged and report it separately. Empty clusters or non-finite values stop the job. Labels use `user_idx`; cluster IDs are arbitrary. Soft maximum assignment is a model score, not a calibrated probability. No category profile or recommendation metric is computed in this experiment; use the saved labels for a separately designed, paired evaluation, after reviewing stability. Stronger stability alone does not demonstrate recommendation improvement.

## Run instructions

The following is prepared for **user execution**, not yet executed or tested. Use the existing Python 3.12 environment containing PyTorch, NumPy, Polars, scikit-learn and threadpoolctl. The script uses CPU, and the full run includes six autoencoder trainings plus twelve K-Means/DEC fits; runtime depends on the machine. It reads only train-window features and registries, not held-out recommendation targets. It does not alter shared labels, model checkpoints or comparison results.

First run the reduced wiring check (2,000 sampled users, two pretraining epochs and two DEC updates; never use its values as results):

```powershell
py -3.12 scripts/dec_pretraining_experiment.py --run-id smoke_01 --smoke --threads 2
```

If it finishes with `Complete:` and its manifest says `complete`, run the full design under a different, new ID:

```powershell
py -3.12 scripts/dec_pretraining_experiment.py --run-id full_01 --threads 2
```

Both create a new directory under `results/clustering/train/dec_pretraining_experiment/`. Existing run IDs are refused, including incomplete ones; use a fresh ID after inspecting a failure. The manifest starts as `running` and becomes `complete` only after all runs and summary CSVs are written. A failed or interrupted job can leave partial files; do not interpret them as a complete experiment. Each run records versions, input hashes, settings, seeds, epoch histories, timing and convergence. Expected full outputs: six autoencoder checkpoints, six training histories, twelve DEC diagnostic JSONs, six label parquet files, two summary CSVs and a complete manifest. Full runs may differ numerically between environments and thread configurations.

The reference model code is imported to keep architecture and DEC refinement aligned with the existing implementation. The pretraining loop is reproduced to disentangle seeds; compare the A condition with the existing seed-0 results as a useful cross-check, allowing numerical differences. Unexpected large differences should be diagnosed before drawing conclusions. Do not run existing `27_dec_clusters.py` or the shared recommendation script to save these results: their normal output paths overlap with existing work.

## Subsequent decision

Review the full output before choosing further changes. If one factor dominates, investigate that factor with additional seeds or a controlled change, explicitly predeclared. If all show sensitivity, report the limitation and consider whether a stable use case is possible. Any downstream recommendation test should use the same eligible users and frozen unrestricted CF baseline as existing validation, paired by user and reported across all planned runs; the historical test-set use remains disclosed. Never select the best run by test performance or call a prettier learned-space silhouette a recommendation gain.
