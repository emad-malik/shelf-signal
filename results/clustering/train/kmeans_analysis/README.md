# K-Means: five repeatable summaries of observed review behaviour

Evidence review updated 11 December 2026. Scope: Electronics train-window K-Means results and targeted checks.

## Decision and scope

Use **K=5 as the current descriptive starting point**, not as evidence of five natural customer types. Its five groups distinguish lower-rating reviewers, computer-concentrated engagement, short and category-mixed histories, broader positive engagement, and high review activity. These descriptions are useful for organising analysis because they connect measured behaviour to clear business questions. Their boundaries remain approximate: seed agreement is very high (mean ARI **0.998**), but shared-space silhouette is only **0.170**, and one group has a negative mean silhouette. Repeatability and separation answer different questions. [E1–E3]

This analysis covers the existing **115,051 sampled users and 676,272 train reviews** in Electronics. Users were selected retrospectively for having train history and a later review, with activity strata receiving equal interaction budgets. This is neither a random sample of all Amazon customers nor a prospective sample of all returning customers. Group shares describe this sample. Reviews establish observed engagement with reviewed items; they do not establish purchases, expenditure, loyalty, exposure, or proven preference. All features and clustering results discussed below use the train window. [E4–E6]

**Execution boundary:** the targeted checks in section 5 were run by the user using `31_kmeans_checks.py`. They include a new sampled silhouette calculation and one alternative 70% category-weight fit. Other proposed checks remain unperformed. Derived arithmetic is distinguished from measured results.

## 1. Questions this algorithm can answer

K-Means can summarise which users are close under the chosen feature representation and show which measured behaviours distinguish the resulting groups. The useful questions here are:

1. Which groups differ mainly in review activity and rating behaviour?
2. Where is category engagement concentrated enough to justify a descriptive category label?
3. Does increasing K produce a more repeatable and useful description?
4. Which interpretations are particularly vulnerable to short histories and overlapping groups?

These are descriptive questions. Recovering nonlinear communities, identifying uneven-density populations, inferring unobserved interests, and proving recommendation gains are outside what this fitted K-Means analysis establishes.

### How the fitted procedure works

The implementation minimises within-cluster squared Euclidean distance:

`inertia = sum over users i of ||x_i - centroid[label_i]||²`.

It alternates assignment to the nearest centroid with updating each centroid to its assigned users' mean. Script 26 uses scikit-learn KMeans with `n_init=10` and a specified random seed; unspecified settings use library defaults. The saved library version is 1.9.1, whose defaults include K-Means++ initialisation, Lloyd updates, `max_iter=300`, and `tol=1e-4`. Each saved seed therefore represents the best result from ten starts. This reduces sensitivity to initialisation without proving a global optimum. [E2, E7; scikit-learn API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)

Centroids need not correspond to actual users. Nearest-centroid boundaries are hyperplanes, producing convex regions in the fitted space. Squared distances emphasise large deviations. Roughly compact, similarly dispersed groups suit this geometry; unequal variance, elongated structure, or differing density can produce misleading splits or merges. K-Means does not require equal group sizes and assigns every user even when membership is ambiguous. These are reasons to inspect the profiles and overlap, rather than treat a complete partition as proof of distinct populations. [scikit-learn assumptions](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_assumptions.html)

## 2. Scaling explains much of the interpretation

The input is a **20-component, centred, unwhitened PCA representation** of 130 scaled columns. Before PCA, three numeric features—`log1p(n_reviews)`, shrunk mean rating, and L2 category entropy—each have unit population variance. The plain L2 and L3 review-share columns are not individually standardised. A common category weight of **2.2639** makes their combined variance equal to the numeric block: 50% category and 50% numeric variance before PCA. This is a modelling choice, not a measured statement that categories account for half of customer behaviour. Positive-review share and distinct L2 count are profile diagnostics, not separate numeric inputs. [E5–E8]

| Saved PCA evidence | Geometric implication |
|---|---|
| PC1 explains 27.26%; loadings: entropy +0.718, log reviews +0.668 | The largest direction combines observed breadth and activity. |
| PC2 explains 16.75%; shrunk-rating loading +0.994 | Rating behaviour provides an almost separate major direction. |
| PC3 explains 12.52%; computer share +0.681, log reviews +0.512, entropy −0.268 | Computer concentration interacts with activity and breadth. |
| First two PCs retain 44.01%; first 20 retain 89.94% | The saved two-dimensional figure omits 55.99% of original variance; fitted clustering omits 10.06%. |
| Correlation of log reviews and entropy: 0.596 | Activity and observed breadth partly overlap, so they are not independent behavioural dimensions. |

Source: saved preprocessing reports [E8–E9]. Loading signs describe these saved axes; reversing a PCA axis would not change distances.

Unwhitened PCA preserves the unequal variances of retained components. Consequently, the leading activity/breadth and rating directions matter substantially to Euclidean distances. The 50% category share is not guaranteed to remain exactly 50% after truncation. Category proportions are also compositional: increasing one share reduces others. L2 and L3 encode related taxonomy information, and entropy is itself calculated from category shares. The representation therefore gives related evidence more than one route into distance calculations.

A cluster mean in original features is an interpretable profile, but it is **not a recovered centroid in the fitted 20-PC geometry**. The saved projection suggests rating separation for group 0 and activity separation for group 4, consistent with the loadings and profiles. Exact inter-centroid distances, within-group radii, distance margins, and feature contributions to centroid separation have not been measured here. Visual separation in two PCs cannot substitute for those measurements.

## 3. Five profiles and their business meaning

All group numbers refer to **K=5, seed 0**; IDs are arbitrary and should not be compared numerically across seeds. Means give each user equal weight unless stated otherwise. Positive share means the average user's fraction of reviews rated 4 or 5. The rating column is the average **shrunk user rating**, not a raw review average. [E2–E3]

| Group: descriptive label | Users (% of sample) | Median reviews | Mean shrunk rating | Mean positive share | Mean distinct L2 | Users with ≤2 reviews |
|---|---:|---:|---:|---:|---:|---:|
| 0: lower-rating, moderately broad | 19,348 (16.8%) | 5 | 3.53 | 38.8% | 3.39 | ≈3% |
| 1: computer-concentrated engagement | 23,806 (20.7%) | 4 | 4.26 | 82.6% | 1.65 | ≈25% |
| 2: short, category-mixed histories | 14,933 (13.0%) | 2 | 4.25 | 82.0% | 1.62 | ≈57% |
| 3: broader, positive engagement | 46,021 (40.0%) | 5 | 4.37 | 88.9% | 3.54 | ≈0% |
| 4: high-activity, broad engagement | 10,943 (9.5%) | 15 | 4.32 | 83.5% | 6.37 | ≈0% |

Counts and unrounded means come from [E2]; low-history percentages are rounded saved summaries [E1]. A displayed ≈0% must not be read as an exact zero count.

### Lower ratings are a useful feedback-analysis distinction

Groups 0 and 3 both have median five reviews and similar observed breadth (3.39 versus 3.54 distinct L2 categories), but differ by **0.84 shrunk-rating points** and **50.1 percentage points** in mean positive share. This supports examining rating behaviour separately from activity: lower ratings are not simply synonymous with a sparse history in these profiles. Group 0's ≈3% low-history share further limits that particular explanation. [E1–E3]

For business analysis, group 0 is a substantial **19,348-user feedback-review population** whose recorded ratings merit further inspection. It is not established as a dissatisfied customer class: rating expectations, item mix, experiences, and review-selection behaviour are not separated here. Rating is a clustering input, so the rating gap describes how the algorithm partitioned its inputs; it is not independent validation of a newly discovered trait. Product-level or text analysis could later test explanations, but no cause or intervention effect is measured.

### Computer engagement supports a more specific category description

Group 1 allocates a mean **81%** of each user's reviews to Computers & Accessories, approximately **2.0×** the all-user mean share of 41%. Its saved top-category agreement is **97%**. By comparison, the same category accounts for 37% in group 0, 32% in group 3, and 42% in group 4: being the largest category alone does not make those groups computer specialists. [E1, E3]

Group 1's concentration cannot be attributed entirely to its shortest histories. As a conservative arithmetic check using the rounded saved percentages, suppose every ≤2-review member had 100% computer share. The remaining ≈75% of members would still need an average computer share of at least **(0.81 − 0.25) / 0.75 ≈75%** to produce the group's overall mean. This is an approximate bound, not a measured subgroup estimate or a test of persistent preference. It supports a descriptive engagement label while leaving temporal consistency unresolved.

The useful business question is whether category-specific browsing or recommendation hypotheses work for this observed engagement group. Similar categories do not establish shared-item overlap or useful CF neighbours, so the profile alone cannot justify restricting recommendations to it.

### The short-history group is not one category segment

Group 2 contains **14,933 users**, with ≈57% having at most two reviews—approximately 8,500 users, inferred from the rounded percentage. Its leading mean category shares are Camera & Photo **17% (1.9× lift)**, main:Amazon Devices **16% (2.1×)**, and Headphones, Earbuds & Accessories **15% (1.7×)**. Only **21%** share the group's top L2 category under the saved agreement definition. It also has a negative mean silhouette in the fixed diagnostic sample. [E1, E3]

The defensible interpretation is a heterogeneous collection of short, relatively narrow histories, rather than a camera or device customer type. Low within-user breadth and low between-user category agreement can coexist: different users can each review only one category. This group is useful for identifying where evidence is thin and a single category narrative would be misleading.

### Broad positive engagement is a large, overlapping reference group

Group 3 covers **46,021 users (40.0%)**, with mean positive share **88.9%** and 3.54 observed L2 categories. Its leading computer share is only **32%**, below the population's 41%, and top-category agreement is **51%**. This is a broad behavioural summary rather than a distinctive product niche. Its size makes it an important reference when checking whether aggregate findings are driven by a large moderate-activity population. It does not establish higher value, loyalty, or recommendation responsiveness. [E1–E3]

### A small share of reviewers supplies a large share of observed reviews

Group 4 has **10,943 users (9.5%)**, a median of 15 reviews, mean **19.25 reviews**, and mean breadth **6.37 L2 categories**. Multiplying its saved user count by mean review count gives approximately **210,700 train reviews**, or **31.2%** of the sample's 676,272 train reviews. This is derived arithmetic from [E2, E4], not an additional model run.

This distinction matters when interpreting feedback: a review-weighted summary gives this group substantially more influence than a user-weighted summary. Its leading computer share, **42%**, is close to the population's 41%; its standout characteristic is activity and breadth, not a uniquely strong computer concentration. Higher review volume does not establish higher spending or customer value, and observed breadth partly grows with the number of opportunities to review.

![Saved K=5 behavioural profiles: values are descriptive group summaries.](../comparison/figures/kmeans_k5__s0_profile.png)

## 4. Why five groups are easier to defend than ten

| Diagnostic | K=5 | K=10 | Interpretation |
|---|---:|---:|---|
| Mean pairwise seed ARI; minimum | 0.998; 0.997 | 0.668; 0.527 | K=5 is much more repeatable across these three seeds. |
| Shared-space silhouette across seeds | ≈0.170 | 0.143–0.152 | Extra groups do not improve this separation summary. |
| Davies–Bouldin across seeds | 1.770–1.771 | 1.738–1.767 | K=10 has a modest advantage on this different compactness/separation index. |
| Calinski–Harabasz across seeds | ≈19,794 | 13,615–13,749 | This diagnostic also favours K=5 in the limited comparison. |
| Seed-0 inertia | 367,779 | 299,137 | K=10 reduces squared error by ≈18.7%; more centroids provide greater fitting capacity. |
| Iterations reported for best starts | 10–17 | 28–51 | Neither saved configuration reached the 300-iteration limit. |

Sources: [E1–E2, E7]. Inertia is not penalised for model complexity, so its decline alone cannot establish a better segmentation. ARI is adjusted pairwise partition agreement, not the fraction of users whose label stayed unchanged. Three seeds assess a narrow source of variability; they do not measure sampling, feature, or temporal robustness.

K=10 does add potentially useful category detail. For seed 0, its group 0 contains **5,174 users**, with **64.3%** mean main:Amazon Devices share (**8.52× lift**) and **69.1%** top-category agreement. Its group 2 contains **4,074 users**, with **67.3%** headphone-category share (**7.84×**) and **74.8%** agreement. Yet their ≤2-review shares are **34.1%** and **46.8%**, respectively. [E3]

Thus K=10 is not uninterpretable; it trades a coarser, repeatable summary for finer descriptions with substantially less stable overall membership. The evidence is consistent with competing finer partitions of overlapping activity, rating, and category structure. It does **not** identify exactly which groups split or exchange members between seeds. That explanation requires matched cross-seed contingency tables and centroid comparisons, which were not executed. K=10's instability is not explained by exhausting the iteration cap, and increasing that cap alone has no supporting evidence here.

K=5 is therefore easier to defend for the current descriptive purpose. Only K=5 and K=10 were examined in this saved budget: there is no elbow analysis, proof of an optimal K, or ground-truth set of customer types.

## 5. Overlap and fragile concentration

### What the existing outputs establish

The positive but modest overall silhouette and group 2's negative mean silhouette caution against treating every assignment as equally distinct. Silhouette compares a user's average distance to its own group with its average distance to the nearest alternative group; K-Means assigns by distance to a centroid. A negative silhouette therefore does not imply an implementation error or necessarily a closer alternative centroid. The saved score is based on one fixed **10,000-user sample**, not an all-user silhouette calculation. [E1, E3, E10]

The projection is useful context but only displays PC1 and PC2. Group 1 and group 2 can overlap in that plot while differing in other components. Conversely, an apparent gap in two dimensions cannot certify full-space separation.

![Saved projection of a 20,000-user plotting sample; clustering uses 20 PCs.](../comparison/figures/kmeans_k5__s0_projection.png)

### Why short histories make category labels fragile

Every review contributes to category shares regardless of rating. One observed review necessarily yields a 100% share in its encoded L2 category. With two reviews, shares can be 100% in one category or 50% in each of two categories. Those values describe the observed sample but provide little evidence about the user's unobserved or future engagement. Shrinking the **rating** does not shrink category shares. [E5–E6]

The rating formula is `(rating_sum + 5 × train_global_mean) / (n_reviews + 5)`. A one-review user's own rating receives weight 1/6; a two-review history receives 2/7. The same histories can still have maximally concentrated category profiles. Ratings and categories therefore have different uncertainty treatment. The closeness of groups 1 and 2 in shrunk rating (4.26 versus 4.25) must not be interpreted as equally precise raw sentiment estimates.

The saved top-category agreement selects `argmax` for each user. A 50/50 tie is resolved by column order, rather than recorded as ambiguous. Agreement is consequently not a tie-aware confidence measure, clustering accuracy, or evidence of preference. The category encoding also includes fallback labels such as `main:Amazon Devices`; these should retain their prefix rather than be presented as uniformly comparable taxonomy nodes. [E3, E5, E10]

The saved low-history shares identify where to be cautious, but **do not quantify how frequently concentration or cluster assignment changes under perturbation**. Group 1's conservative bound provides some protection against attributing its overall concentration solely to ≤2-review members; group 2's thin histories and mixed category composition warrant much weaker labels.

### Targeted checks: history, overlap and category weighting

The user ran [the K-Means checks](../../../../scripts/31_kmeans_checks.py) on the existing train cohort. The history-band results are user-weighted mean shares; all-user comparators include cluster 1. Category engagement was an input to clustering, so these are within-sample descriptions, not independent confirmation of future interests. [E12]

| Train reviews | Cluster 1 users | Cluster 1 computer share | All users in band | All-user computer share |
|---|---:|---:|---:|---:|
| 1 | 2,322 | 100.0% | 5,885 | 39.5% |
| 2 | 3,544 | 75.4% | 9,063 | 39.5% |
| 3–5 | 14,747 | 79.1% | 62,546 | 40.1% |
| 6+ | 3,193 | 83.5% | 37,557 | 42.2% |

The computer-concentrated description holds across observed history bands, including 3,193 cluster-1 users with six or more reviews. The 100% result for one-review users follows from having a single observed category and is particularly fragile. The bands do not establish future behaviour or isolate category from the clustering process.

![Computer-category review share by train history length.](../comparison/figures/kmeans_check_history.png)

The distribution chart shows median reviews of 5, 4, 2, 5 and 15 in groups 0–4; the middle half of group 4 has 11–21 reviews, compared with 4–6 in group 3. Groups 0 and 3 have the same median activity but median shrunk ratings of 3.60 and 4.41. These are distributions of input-derived features, not independent evidence of latent customer types. Whiskers show approximately the 5th–95th percentiles; review counts use a log axis. [E13]

![Review-count and shrunk-rating distributions by cluster.](../comparison/figures/kmeans_check_distributions.png)

The second silhouette check uses a fixed random **5,000-user** sample, distinct from the 10,000-user diagnostic above. Among sampled members, negative silhouettes occur for 75/832 in group 0 (9.0%), 91/1,011 in group 1 (9.0%), 400/649 in group 2 (61.6%), 0/2,006 in group 3, and 19/502 in group 4 (3.8%). Group 2's mean is −0.006. This makes a cohesive interpretation of group 2 particularly weak; a negative value compares average distances, not nearest-centroid assignment. These percentages are sample estimates. [E14]

![Silhouette distributions across the five groups.](../comparison/figures/kmeans_check_silhouette.png)

The sensitivity check increases the category block from 50% to 70% of variance **before PCA**, refits 20-component PCA and K-Means with seed 0, and uses one-to-one maximum-overlap matching. The partitions have **ARI 0.560** and **74.3% matched agreement**. The 70% fit retains **85.9%** of its weighted input variance in 20 components, compared with 89.9% for the 50% representation. [E15]

| Original group | Retained in one-to-one matched group | Interpretation |
|---|---:|---|
| 0 | 16,733 / 19,348 (86.5%) | The lower-rating group largely persists. |
| 1 | 23,666 / 23,806 (99.4%) | Original computer-engagement members largely remain together. This is retention, not purity. |
| 2 | 11,270 / 14,933 (75.5%) | Approximately 22.7% move to another alternative group. |
| 3 | 33,818 / 46,021 (73.5%) | Most remain in its matched group. |
| 4 | 26 / 10,943 (0.2%) | One-to-one matching is misleading in isolation: 9,592 (87.7%) move to the alternative group matched to original group 3. |

Thus much of group 4 moves together into a group that also contains many group-3 users. Activity-based separation is sensitive to the relative category weight. This single alternative seed does not establish 70% seed stability or identify a superior representation. The two inertia values are in differently weighted spaces and should not be compared as a model-quality contest.

![Membership transitions under a higher category weight; rows are original groups.](../comparison/figures/kmeans_check_sensitivity.png)

The combined [20,000-user cluster view](../comparison/figures/kmeans_k5_cluster_view.png) shows all five groups on the first two PCs, with projected full-group means. It helps explain rating and activity contrasts and visible overlap, but the plot does not show the other 18 components used to assign users. Its legend covers some points and the centres of groups 1 and 2 overlap in this projection.

**Approach:** retain K=5 at 50% as the current descriptive reference; report the weak group-2 separation and representation sensitivity alongside the profiles. Do not treat the high-activity group as a representation-independent type or select a category weight on visual appearance alone. Cluster-level comparisons remain useful for questions about observed feedback and review activity. Downstream usefulness needs its own validation.

### Checks still unperformed

| Check | What it would resolve | Required interpretation |
|---|---|---|
| Reconstruct centroids from saved labels; compare pairwise distances with empirical within-group radii | Quantify the separation suggested by the profiles and plot | Distances depend on this exact scaling and PCA representation. |
| Hungarian-match seed labels; inspect group retention and K=5/K=10 cross-tabs | Identify the actual membership exchanges behind K=10's lower ARI | Label numbers alone cannot establish a split or a match. |
| Profile other category shares and tie-aware top categories across history bands | Assess whether group 2 contains coherent subgroups | The completed history check covers computer share in group 1, not every category or tie. |
| Remove one observed review for users with ≥2 reviews; rebuild their features using frozen scaling/PCA and assign to frozen centroids | Measure assignment sensitivity to losing one observation | This is an information-loss diagnostic, not a prospective or temporal validation; one-review users need separate treatment. |
| Compare ratings within matched history bands | Assess how much the observed rating contrast coexists with history-length differences | Conditioning on a clustering input remains descriptive and does not create causal evidence. |

These checks are proposed validation work, not results. Bootstrap intervals on a retrospectively selected sample would not remedy its population-selection bias. A train_valid refit would address a different question from seed stability; the shared summary reports no such saved label sets.

## 6. Business use and limits

The strongest current uses are **feedback analysis by rating behaviour**, **describing computer-concentrated review engagement**, and **separating reviewer volume from reviewer counts**. The 19,348 lower-rating users, 23,806 computer-concentrated users, and 10,943 high-activity users each support a different analytical question. Group 2 makes the limits of thin histories visible; group 3 provides a large moderate-activity reference. These are organising views of recorded reviews, rather than customer personas with established motives.

## 7. Downstream recommendation validation

The user ran [the K-Means CF validation script](../../../../scripts/32_kmeans_cf_validation.py) on train history and positive validation reviews. The primary comparison includes **65,148 users** with at least one positive validation target; the catalog-only view includes **51,506** users with at least one positive target in the train catalog. All-target scores include targets the model cannot recommend because they are outside that catalog. The frozen recipe uses 50 neighbours, at least two shared items, similarity shrinkage 5, and a minimum of two usable within-cluster neighbours. The restriction is applied before selecting neighbours; otherwise the system falls back to unrestricted CF and fills unused recommendation slots with global popularity. [E16]

| System | All-target NDCG@10 | Recall@10 | Precision@10 | Catalog-only NDCG@10 |
|---|---:|---:|---:|---:|
| Global popularity | 0.004606 | 0.008555 | 0.001524 | 0.006287 |
| Unrestricted user-CF | 0.003968 | 0.007129 | 0.001302 | 0.005469 |
| K-Means K=5, seed 0 | 0.003902 | 0.007053 | 0.001280 | 0.005358 |
| K-Means K=5, seed 1 | 0.003902 | 0.007053 | 0.001280 | 0.005358 |
| K-Means K=5, seed 2 | 0.003896 | 0.007045 | 0.001279 | 0.005346 |

**The evaluation does not demonstrate an improvement from K-Means restriction.** Seed 0's all-target NDCG difference from unrestricted CF is −0.000066, with a paired 95% user-bootstrap interval of [−0.000167, +0.000034]. The three seed-specific intervals all cross zero; these are not an interval for the mean over seeds. The negative point estimates are not proof of a detrimental effect. The full-run unrestricted score matches the previously saved baseline exactly, a useful but limited consistency check. [E16]

For seed 0, **85.9%** of evaluation users fall back to unrestricted CF, **14.1%** use same-cluster neighbours, and **12.3%** have a changed recommendation list. Fallback is **99.0%** among 10,280 users with 1–2 reviews, **92.5%** among 33,800 with 3–5, and **69.0%** among 21,068 with 6+. Thus the treatment rarely changes the system for users with short histories; these counts and rates refer to validation-eligible users, not the entire clustering cohort. Seed-0 popularity fills 71.6% of all recommendation slots versus 70.9% for unrestricted CF. Changed-list and subgroup effects in the report are descriptive, selected after assignment, and have no reported subgroup intervals. [E16]

Global popularity has an observed NDCG advantage of +0.000638 over unrestricted CF, with paired 95% interval [+0.000422, +0.000857]. This interval is not a direct popularity-versus-K-Means comparison. Popularity's catalog coverage is approximately 0.009%, versus 20.2% for unrestricted CF and 19.9% for seed-0 K-Means; coverage describes breadth of recommended catalog items, not quality or customer value. [E16]

These results evaluate positive held-out **reviews**, not purchases or business outcomes, for a retrospectively selected sample. They do not show that all cluster-based recommenders fail; they evaluate this K=5 representation and the fixed CF recipe. Validation has been used repeatedly and the test set was previously used; the current result is exploratory and no untouched final-test claim is warranted. Do not select a new clustering configuration solely from these results. [E11, E16]

## Evidence index and review notes

All local paths below are relative to this document. The checks have dedicated K-Means outputs; shared comparison files also exist in the checkout.

| ID | Source | What it supports |
|---|---|---|
| E1 | [Saved comparison summary](../comparison/summary.md) | Quality ranges, seed ARI, convergence, rounded low-history shares, temporal-data availability |
| E2 | [K=5 seed-0 diagnostics](../kmeans_k5__s0.json) | Exact group sizes and means, inertia, representation settings, saved version |
| E3 | [Saved profile table](../comparison/profiles.csv) and [L2 category shares](../comparison/category_shares_l2.csv) | Category shares/lifts, top-category agreement, K=10 niche profiles, group silhouette flags |
| E4 | [Collection record](../../../../data_collection_record.md) | Sample construction, cohort sizes, train review denominator |
| E5 | [User feature construction](../../../../scripts/12_user_features.py) | Review-share semantics, positive threshold, entropy, shrinkage formula |
| E6 | [Collection code](../../../../scripts/01_collect_data.py) | Retrospective returning-reviewer eligibility and stratification procedure |
| E7 | [K=10 seed-0 diagnostics](../kmeans_k10__s0.json), [fitting script](../../../../scripts/26_user_clusters.py), [shared helpers](../../../../scripts/clustercommon.py) | Fit objective/settings, registry alignment, seed-0 inertia, frozen representation checks |
| E8 | [Saved scaling report](../../../preprocessing/Electronics_13_user_scaling_train.json) and [scaling code](../../../../scripts/13_user_scale.py) | Numeric columns, block weight, feature correlation, category variance target |
| E9 | [Saved PCA report](../../../preprocessing/Electronics_14_user_pca_train.json) and [PCA code](../../../../scripts/14_user_reduce.py) | Loadings, retained variance, centring without whitening |
| E10 | [Comparison script](../../../../scripts/29_cluster_comparison.py) | Fixed silhouette sample, plotting sample, user weighting, argmax tie handling |
| E11 | [Comparison plan](../../../../clustering_comparison_plan.md) | Recommendation-validation requirements and prior test-use disclosure |
| E12 | [History-band data](../kmeans_check_history.csv) | User counts and computer-category review shares by history length |
| E13 | [Distribution data](../kmeans_check_distributions.csv) | Cluster feature percentiles and counts |
| E14 | [Silhouette data](../kmeans_check_silhouette.csv) | Sampled cluster silhouette means and negative shares |
| E15 | [Sensitivity data](../kmeans_check_sensitivity.csv) and [run metadata](../kmeans_check_sensitivity.json) | Matched group retention, ARI, retained PCA variance and settings |
| E16 | [Full K-Means CF validation](../../../recommendation/kmeans_cf_validation_full.json) and [validation script](../../../../scripts/32_kmeans_cf_validation.py) | Validation metrics, per-seed paired intervals, fallback, coverage and evaluation settings |

Review covers the saved clustering results, source code, K=5 figures, user-run diagnostic checks and CF validation report. The review-volume estimate uses the train denominator; the earlier computer-concentration bound uses rounded inputs. The clustering checks do not establish preference; the CF results support only the qualified validation conclusions above.
