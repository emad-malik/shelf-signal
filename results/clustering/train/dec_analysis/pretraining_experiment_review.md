# DEC pretraining experiment: results

The full run's [manifest](../dec_pretraining_experiment/full_01/manifest.json) reports completion for 115,051 users. Expected artifacts are present: six checkpoints, six label files, six training histories, twelve refinement diagnostics and two summary tables. The three script hashes match the manifest. The baseline reproduces the original seed-0 best reconstruction MSE (0.00351169) and stopping update counts (40 and 63); its AEKM-to-DEC ARI differs slightly at K=5 (0.3325 versus 0.3311), so this is a consistency check rather than proof of identical labels. No project code was executed during this review.

## Matched comparisons

Each number below is ARI on the same 115,051 users between partitions. ARI is invariant to cluster labels; 1 means identical partitions and 0 is approximately chance agreement, not a percentage of users retained. AEKM is the K-Means initialisation before refinement. Full individual pairs are in [one_factor_pairs.csv](../dec_pretraining_experiment/full_01/one_factor_pairs.csv).

| Factor varied | K | AEKM ARIs | DEC ARIs |
|---|---:|---|---|
| Network initialisation, same split and order | 5 | 0.097, 0.315 | 0.108, 0.254 |
| Network initialisation, same split and order | 10 | 0.198, 0.256 | 0.168, 0.216 |
| Minibatch order, same split and initialisation | 5 | 0.212, 0.203 | 0.266, 0.195 |
| Minibatch order, same split and initialisation | 10 | 0.285, 0.231 | 0.375, 0.154 |
| Holdout split, fixed initialisation and order | 5 | 0.423, 0.326, 0.230 | 0.569, 0.266, 0.232 |
| Holdout split, fixed initialisation and order | 10 | 0.433, 0.256, 0.337 | 0.546, 0.214, 0.324 |

Changing either initialisation or minibatch order alone results in low agreement before and after refinement, even on the same holdout split. Split changes also vary the training population and its ordering as well as the checkpoint-selection holdout, so that comparison does not isolate holdout selection. One split comparison has moderate DEC agreement, but the other two do not. With only two initialisation and order seeds, three split choices and a single downstream K-Means/DEC seed, the results do not establish the general effect size of a factor or which factor dominates.

This follows the earlier [fixed-embedding control](completed_control_review.md), where K-Means seed changes gave ARI 0.975–1.000. Taken together, these bounded checks locate major sensitivity upstream in autoencoder pretraining for the tested recipe. They do not show that GPU hardware would fix it, nor do they identify the underlying source of the sensitivity.

## Convergence and reconstruction

All six K=5 refinements met the <0.1% assignment-change stopping criterion. Four of six K=10 refinements did; `split0_init0_order1` and `split0_init1_order0` reached 100 updates without it, with last checked changes 0.169% and 0.216%, respectively. The final labels for capped runs follow a final training epoch whose change has not been checked. Any pair involving these runs is provisional, including every K=10 initialisation/order pair in the table. Low agreement also occurs for K=5, where all runs met the stopping rule: local stopping does not establish stability across runs. [Runs](../dec_pretraining_experiment/full_01/runs.csv)

All autoencoders ran the full 100 epochs; best epochs were 97–100, with held-out MSE 0.00351–0.00426. Split-specific losses use different holdout users and are not paired. Full-budget training and similar reconstruction loss do not prove reconstruction plateau or stable clustering. The PCA representation was already fitted on the full train-window user population, including the reconstruction holdouts.

## Meaning and next step

The current DEC recipe produces materially different user groupings from small changes in pretraining, and refinement does not consistently remove those differences. It remains possible for category-level descriptions or recommendation performance to be more stable than individual membership; neither was evaluated in this experiment. Existing recommendation validation for the earlier DEC fits showed no gain over unrestricted CF with substantial fallback. Do not select the best-looking run or make a recommendation-gain claim from this diagnostic.

The defensible next investigation is a predeclared, limited change aimed at preserving input structure during refinement, assessed against the exact AEKM and DEC controls across matched conditions, plus the existing recommendation protocol if viable. Such a change is a new method variant and must be labelled separately, with isolated outputs. Alternatively, a small prespecified longer pretraining-budget check can test whether the 100-epoch cap matters; its outcome cannot be inferred from the present full-budget histories alone. Reviews indicate engagement rather than purchases or proven preference, and this sample consists of retrospectively selected returning reviewers, not all Amazon customers.
