# DEC longer pretraining: results

The [200-cap manifest](../dec_pretraining_experiment/longer_200_01/manifest.json) reports completion for all 115,051 users. The six checkpoints and label files, twelve DEC diagnostics, histories and three summary CSVs are present. The run records matching data, recipe and package checks against `full_01`. The pretraining histories through epoch 100 have not been independently checked during this review; matching configuration and seeds alone do not prove identical computations. No project code was executed during this review.

All six autoencoders stopped early, after 117–186 epochs, with best epochs 107–176. Held-out MSE improved in every matched condition: from 0.00351–0.00426 to 0.00333–0.00408. These are per-condition comparisons on the same holdout; absolute losses from different split conditions are not paired. Improved reconstruction is not evidence of improved cluster reproducibility. [Runs and matched-budget results](../dec_pretraining_experiment/longer_200_01/budget_comparison.csv)

## Stability across pretraining conditions

ARI compares partitions of the same users (1 is identical; 0 is approximately chance agreement). Each cell lists all matched comparisons that change only the named factor. [100-cap pairs](../dec_pretraining_experiment/full_01/one_factor_pairs.csv); [200-cap pairs](../dec_pretraining_experiment/longer_200_01/one_factor_pairs.csv).

| Factor | K | DEC ARIs, 100 cap | DEC ARIs, 200 cap |
|---|---:|---|---|
| Initialisation | 5 | 0.108, 0.254 | 0.120, 0.215 |
| Initialisation | 10 | 0.168, 0.216 | 0.158, 0.196 |
| Minibatch order | 5 | 0.266, 0.195 | 0.264, 0.192 |
| Minibatch order | 10 | 0.375, 0.154 | 0.356, 0.156 |
| Split | 5 | 0.569, 0.266, 0.232 | 0.513, 0.312, 0.283 |
| Split | 10 | 0.546, 0.214, 0.324 | 0.333, 0.287, 0.212 |

Longer pretraining did **not consistently improve** agreement. The initialisation and order comparisons remain low. Split comparisons vary; changing the split also changes the training subset and row order, so it is not a pure holdout-selection test. The six conditions are a bounded diagnostic, not a random sample of all possible training runs.

All six K=5 refinements converged at each budget. K=10 convergence improved from four of six to five of six; `split0_init1_order0` still hit the 100-update cap. K=10 comparisons involving a non-converged run at either budget are provisional. Convergence is an assignment-change stopping rule, not cross-run stability. [200-cap run metrics](../dec_pretraining_experiment/longer_200_01/runs.csv)

The same condition's DEC partition can also change across budgets: 100-vs-200 ARI spans 0.521–0.969 at K=5 and 0.438–0.931 at K=10. This answers a different question from stability across conditions. Do not interpret ARI as the fraction of users whose label changed.

## Business and recommendation implications

Longer training is not justified as a stability fix by these results. Whether enriched category patterns persist despite membership changes remains to be measured on the new controlled labels. Review histories show engagement rather than purchases or proven preference; ratings are shrunk, and these retrospectively selected returning reviewers do not represent all Amazon customers.

The new partitions have not yet been evaluated for recommendation usefulness. Earlier saved DEC results had all-target NDCG@10 below unrestricted CF, with high fallback; these results cannot be transferred to the new partitions. The [downstream audit plan](downstream_audit_plan.md) describes the separate profiling and paired recommendation checks.
