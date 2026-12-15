# DEC: learned review-history groups, with unstable membership

> **Update, 13 December 2026:** The fixed-embedding control has now completed. Its results supersede the interrupted-control and unfinished category-review statements below. See [completed control review](completed_control_review.md) for the findings and limits; the earlier report is retained as the record of the initial review.

Scope: the existing 115,051 sampled Electronics users, train window only. DEC is assessed alongside its own autoencoder + K-Means (AEKM) initialisation control. This is a clustering interpretation, not a recommendation evaluation.

## Decision and business meaning

The saved DEC partitions support exploratory descriptions of observed review engagement. They do not establish dependable customer segments. Mean agreement between random seeds is only **0.107 at K=5** and **0.189 at K=10**. AEKM is also unstable, at **0.157** and **0.192**, respectively. Thus the problem already exists before DEC refinement; refinement does not resolve it in these runs. These figures measure agreement between partitions, not the percentage of users classified correctly. There is no ground-truth segment label. [E1, E2]

The most useful business conclusion is a limit on how these results should be used: attractive category descriptions from one seed are insufficient evidence for maintaining segment-based customer lists. Category patterns can still motivate later hypotheses about content or discovery, but their membership, persistence and usefulness need separate validation. No purchases, commercial response, customer value or recommendation improvement are measured here.

## What population and behaviour are measured?

The sample contains users with train history **and a later review**, selected retrospectively and stratified by train activity. The collection script distributes an interaction budget across strata and uses total sampled history when filling it. This is a selected population of returning reviewers, not a representative sample of all Amazon customers or all Electronics customers. Clustering uses train-window features; retrospective cohort eligibility remains a limitation even when later review contents are not used for fitting. [E3]

The frozen input is the plain user representation, category variance share 50%, rating shrinkage strength 5 and 20 unwhitened principal components. Those 20 components retain about **89.94% of the unreduced user-matrix variance**. The percentage concerns the user feature matrix, not information about true preferences. [E4]

Category profiles average the one-hot categories of reviewed items; **every review contributes, whatever its rating**. A category share therefore measures observed review engagement, including negative experiences. Group shares are averages of user-level review proportions, giving each user equal weight; they are not shares of purchases or pooled review volume. Level-2 and level-3 blocks each sum to one. Labels such as `main:Amazon Devices` are retained taxonomy fallbacks and should not silently be treated as equivalent to a consistently observed taxonomy level. [E5, E6]

`rating_mean_shrunk = (rating_sum + 5 × global_train_mean) / (n_reviews + 5)`. The train review-weighted global mean is approximately 4.19259. A cluster's mean shrunk rating averages these user estimates. It is neither the raw mean rating nor a direct measure of satisfaction, and sparse histories are deliberately pulled toward the global mean. [E4, E5]

## How this implementation works

This is the repository's small adaptation of DEC, rather than a reproduction of the original architecture. The method jointly learns a representation and a clustering objective, following the DEC approach described by Xie, Girshick and Farhadi (2016). Implementation details below come from the actual training script. [E7, R1]

1. **Pretrain a reconstruction model.** The encoder is 20 → 64 → 32 → 10; the mirrored decoder reconstructs the 20 input PCs. Hidden layers use ReLU, with linear embedding and reconstruction outputs. Inputs are the PCs without further whitening. Adam uses learning rate 0.001 and batches of 256. A seeded 10% user holdout monitors mean squared reconstruction error. Training runs for at most 100 epochs, requires at least 0.1% relative validation-loss improvement to update the best checkpoint, and stops after ten checks without that improvement. The best recorded state is restored.
2. **Initialise in the learned space.** K-Means with `n_init=20` and the run's seed fits all users' pretrained ten-dimensional embeddings. These labels are saved as AEKM. The same pretrained checkpoint is reused for K=5 and K=10 within each seed. The decoder supplies pretraining only.
3. **Compute Student-t soft assignments.** For embedding `z_i` and centre `mu_j`, with alpha=1, `q_ij` is proportional to `1 / (1 + ||z_i - mu_j||²)` and is normalised across centres for each user. Nearer centres receive greater weight, with a heavy-tailed distance kernel.
4. **Construct a self-training target.** Let `f_j = sum_i q_ij`. Set `p_ij` proportional to `q_ij² / f_j`, then normalise across centres. Squaring emphasises relatively strong assignments; dividing by soft cluster mass tempers the influence of large clusters. It does not impose exactly equal sizes.
5. **Refine encoder and centres.** Minimise `KL(P || Q)` with SGD, learning rate 0.01 and momentum 0.9, in batches of 256. Targets are recomputed on all users before each training epoch and held fixed within that epoch. There is **no reconstruction term during refinement**. Final hard labels are `argmax(q)`.
6. **Stop on label change.** After the initial check, stop when fewer than 0.1% of labels change between target updates, or after 100 updates. This is a local assignment-stability rule, not proof of a global optimum, reproducibility or meaningful categories. At the update cap, the final labels follow a training epoch whose effect has not received another stopping check.

Its strengths are nonlinear representation learning, an explicit reconstruction starting point, soft distance-based assignments and a paired AEKM control using the exact initial representation. Its assumptions are that distances in the learned embedding are useful, that a fixed K is appropriate, and that strengthening the model's own confident assignments reveals useful structure. Every user is assigned; there is no rejection or noise class. The target is generated from the model itself, so it can reinforce an unstable initial organisation. `max_q` is an internal assignment weight, not a calibrated probability of belonging to a real customer segment. [E7]

## Does refinement improve the saved clustering evidence?

### Seed agreement

Each mean and minimum below summarises the three seed pairs among seeds 0, 1 and 2. ARI is invariant to arbitrary cluster-ID permutations. [E1, E2]

| K | AEKM mean ARI | AEKM minimum | DEC mean ARI | DEC minimum |
|---|---:|---:|---:|---:|
| 5 | 0.157 | 0.043 | 0.107 | 0.031 |
| 10 | 0.192 | 0.130 | 0.189 | 0.133 |

Refinement lowers mean agreement at K=5; K=10 remains at a similarly low level. Three seeds are too few to estimate a precise general distribution, but these runs do not support reproducible membership. K=10's higher agreement than K=5 is not sufficient reason to call it reliable or to select it for business use.

### Shared-space geometry and within-seed change

The silhouettes below are all from the **fixed common 20-PC space**, scored on the comparison report's same 10,000-user sample. Davies–Bouldin and Calinski–Harabasz use all users in that space. [E1, E2]

| K | Seed | AEKM silhouette | DEC silhouette | AEKM–DEC ARI | DEC stopping result |
|---|---:|---:|---:|---:|---|
| 5 | 0 | 0.082 | 0.032 | 0.331 | stopped at update 40 |
| 5 | 1 | 0.026 | 0.043 | 0.504 | stopped at update 50 |
| 5 | 2 | 0.029 | 0.025 | 0.636 | stopped at update 54 |
| 10 | 0 | 0.046 | 0.007 | 0.394 | stopped at update 63 |
| 10 | 1 | 0.037 | 0.019 | 0.516 | **cap reached at 100; not converged** |
| 10 | 2 | 0.059 | 0.029 | 0.463 | stopped at update 51 |

Refinement materially reorganises the initial partition. ARI does not translate directly into a percentage of users moved. Common-space silhouette decreases in five of six paired runs. Common-space Davies–Bouldin increases and Calinski–Harabasz decreases in those same five runs; K=5 seed 1 is the exception. This is evidence that refinement usually moves the partition away from compact separation under the frozen input geometry. It does not by itself prove poor recommendation utility, which this artifact does not measure. [E1, E2]

### Learned-space geometry is a separate result

Saved DEC native-embedding silhouettes are approximately **0.90–0.92 at K=5** and **0.86–0.89 at K=10**. These are high separation scores in each run's own refined embedding. They coexist with low seed ARI and weak common-space separation. [E8]

That is coherent: DEC changes the encoder to emphasise its own sharpened assignment targets. Different runs can create well-separated but different partitions. Native silhouette therefore describes the geometry DEC has learned; it does not independently establish stable customer segments. Moreover, AEKM native scores use the pretrained embedding, whereas DEC native scores use the refined embedding. They are different distance spaces. The native helper and shared comparison also use different sampling implementations despite both reporting 10,000 users and seed 0. Native and common-space silhouettes must remain explicitly labelled and separate. [E6, E7]

### Pretraining and attribution limits

All three pretraining runs use the full 100-epoch budget; best epochs are 100, 99 and 100. For seed 0, best held-out reconstruction MSE is approximately **0.003512**. Reaching the budget is not evidence that learning has plateaued. Reconstruction MSE is averaged over 20 coordinates, whereas the recorded `input_variance` sums coordinate variances; they should not be divided directly without adjusting the units. [E7, E8]

The AEKM control establishes that instability is already present in the combined **pretraining plus K-Means initialisation** stage. It does not fully identify the responsible component: changing the saved seed changes network initialisation, the holdout split, minibatch order and K-Means initialisation together. A fixed-embedding K-Means check was started during this review and interrupted at the user's instruction. It did not finish and is not used to claim that representation learning alone causes the instability. No full DEC retraining was performed.

Reconstruction quality also does not uniquely constrain latent distances: transformations of the embedding can be compensated by the decoder. Here the linear embedding and the decoder's first linear layer permit this ambiguity. An encoder can reconstruct well without making Euclidean clustering uniquely determined. This is an explanation of a plausible mechanism, not a measured attribution for the saved seeds. [E7]

## What do the plausible category profiles actually say?

The following are **individual-seed examples**, all from DEC K=5 seed 0. Group IDs are local to this run. They must not be used to match groups across seeds by number. Shares describe equally weighted user review proportions. [E1, E6]

| Group | Users' population share | Observed engagement | Interpretation and boundary |
|---|---:|---|---|
| 0 | 21.2% | Computers 58% (1.4× lift), Camera & Photo 15% (1.7×); median four reviews | A computer/camera-leaning review-history mix, not proof of a photography persona. |
| 1 | 16.6% | Headphones 16% (1.8×), Television & Video 13% (1.6×); median three reviews; 36% have at most two | A mixed, relatively sparse profile. Its negative common-space mean silhouette further limits a claim of a distinct segment. |
| 2 | 15.5% | Computers 60% (1.5×); median five reviews | Another computer-leaning group. Similar top-category shares in groups 0 and 2 show why category-only names can conceal different partitions. |
| 3 | 24.1% | `main:Amazon Devices` 31% (4.1×), Computers 29%; mean 3.7 distinct L2 categories | Amazon-device engagement is enriched, but this is a mixed group: the group’s top category matches only 18% of members' individual top categories. |
| 4 | 22.6% | Television & Video 15% (1.8×), Camera & Photo 14% (1.6×); median six reviews; mean 4.4 L2 categories | Broader observed engagement, without evidence of higher expenditure or customer value. |

All five groups' mean shrunk ratings lie between about **4.16 and 4.22**. That narrow range does not justify contrasting satisfied and dissatisfied customer personas. Breadth and review activity offer more visibly differentiated descriptions in this seed. [E1]

The saved profile heatmap shows those activity/breadth contrasts; the category heatmap shows enrichment alongside substantial mixing. Their existing titles use the word “preferences”; the measured quantity is engagement in reviewed categories. The PC1/PC2 plot shows overlap in that projection, but two dimensions cannot establish overlap everywhere in the 20-dimensional input or learned space. [E9]

### Do these category patterns survive seeds?

Low overall ARI establishes unstable partitions; it does **not** establish that every category enrichment disappears. Conversely, finding similar category averages would not establish that the same users recur. Two checks are needed: semantic recurrence of a profile and overlap of the users supporting it.

The supplementary audit reaggregated saved profiles from source matrices and produced descriptive category-anchor and matched-overlap tables before interruption. Those tables have **not been fully reviewed for this report**. Accordingly, this report does not claim that the Amazon-device, camera or computer examples above survive all seeds. This is a specific unresolved validation question, not evidence that every pattern fails.

For later review, the generated category-anchor tables choose each category's highest-share group independently in each seed and record its membership Jaccard overlap across pairs. A post-hoc descriptive screen requires category share ≥15%, lift ≥1.5 and group population share ≥2%. These thresholds are an exploration aid, not pre-registered evidence or a significance test. Selecting a maximum makes a category look as strong as possible in each run; it cannot establish that DEC discovered a unique segment. Maximum-overlap one-to-one matching is separately recorded for whole partitions. Neither matching procedure resolves low ARI or supplies ground truth.

## Defensible use and next questions

**Supported now:** this DEC recipe creates clear separation in its own learned geometry, but its user partitions vary substantially across seeds; instability is already evident in AEKM. Refinement changes memberships considerably and usually weakens separation in the common input geometry. One K=10 run does not meet the stopping criterion. Seed-0 category mixtures can be described transparently as exploratory review-history profiles. [E1, E2, E8]

**Business hypotheses only:** category-oriented discovery content or different treatments for broad versus narrow review histories could be studied later. Their value would need an appropriate prospective or held-out evaluation. Review activity does not establish purchase propensity, spending, loyalty, response to marketing or causal benefit from a personalised experience.

Further useful questions stay within what this algorithm can answer: whether comparable category enrichment recurs with meaningful member overlap; how much K-Means variability remains when the pretrained encoder is fixed; and whether any robust descriptive result remains when the non-converged run is explicitly separated. Temporal persistence has not been evaluated in the saved comparison. This review does not select the most attractive seed, tune against test outcomes or use a profile description as a proxy for recommendation performance.

## Audit status and evidence map

The executable audit is [analyze_dec_track.py](../../../../scripts/analyze_dec_track.py). It writes only this DEC-specific directory and reads saved train inputs. The run was interrupted after the user requested no code execution. **No further scripts were run after cancellation.** The optional fixed-embedding control, its reconstruction/distance summaries and the final hash manifest were not completed. The generated `geometry.png` is a draft with an upper-axis limit that clips native DEC scores; it is deliberately excluded from this report and must not be used as a final figure. Existing supplementary CSVs are partial-review outputs, not additional validated conclusions.

Completed during the interrupted run: source-row alignment checks; reaggregation of all 12 DEC/AEKM profile sets against saved values for population share, median review count, shrunk rating, breadth and low-history share; reproduction of saved seed-pair and initialisation-versus-refinement ARIs. These assertions passed before the optional control began. Saved shared-space and native silhouettes are cited as existing results, not independently recomputed metrics in this review.

| ID | Evidence | What it supports |
|---|---|---|
| E1 | [Saved comparison summary](../comparison/summary.md), [profiles](../comparison/profiles.csv), [category shares](../comparison/category_shares_l2.csv) | Common-space scores, seed-0 examples, ratings, breadth and profile caveats |
| E2 | [Comparison JSON](../comparison/comparison.json), [robustness](../comparison/robustness.csv), [quality](../comparison/quality.csv) | All saved run metrics, pairwise seed agreement, convergence and absence of temporal comparison |
| E3 | [Collection script: sample_users](../../../../scripts/01_collect_data.py) | Retrospective eligibility and activity-stratified sample construction |
| E4 | [Frozen train features/settings](../../../preprocessing/Electronics_17_final_features_train.json), [comparison plan](../../../../clustering_comparison_plan.md), [PCA implementation](../../../../scripts/14_user_reduce.py) | Representation, global rating mean, variance retained and unwhitened PCA |
| E5 | [User feature construction](../../../../scripts/12_user_features.py) | Rating shrinkage, engagement shares, equal review contributions and activity definitions |
| E6 | [Comparison/profile implementation](../../../../scripts/29_cluster_comparison.py) | User alignment, user-weighted category averages, category lift, matching of top category and common-space sample |
| E7 | [DEC implementation](../../../../scripts/27_dec_clusters.py), [shared helpers](../../../../scripts/clustercommon.py) | Architecture, losses, target updates, stopping rule, native silhouette sampling and saved control |
| E8 | [K5 s0](../dec_k5__s0.json), [K5 s1](../dec_k5__s1.json), [K5 s2](../dec_k5__s2.json), [K10 s0](../dec_k10__s0.json), [K10 s1](../dec_k10__s1.json), [K10 s2](../dec_k10__s2.json) | Native silhouettes, pretraining histories and refinement diagnostics |
| E9 | [Profile figure](../comparison/figures/dec_k5__s0_profile.png), [category figure](../comparison/figures/dec_k5__s0_categories.png), [projection](../comparison/figures/dec_k5__s0_projection.png) | Visually inspected seed-0 illustrations; exploratory only |

R1: Xie, J., Girshick, R. and Farhadi, A. (2016) ‘Unsupervised Deep Embedding for Clustering Analysis’, *Proceedings of the 33rd International Conference on Machine Learning*, 48, pp. 478–487. Available at: https://proceedings.mlr.press/v48/xieb16.html (Accessed: 5 December 2026). The paper's general method description was verified on the publication page; claims about this project's implementation are grounded in E7.
