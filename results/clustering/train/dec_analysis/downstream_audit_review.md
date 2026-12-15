# DEC controlled runs: business profiles and recommendation validation

Both [profile](../dec_downstream_audit/profiles_01/manifest.json) and [recommendation](../dec_downstream_audit/rec_full_01/manifest.json) manifests report completion. The recommendation JSON reports 65,148 validation users, 2,000 bootstrap resamples and 50 systems; 50 per-user result files are present. The current audit script hash matches the saved manifest. The manifest hashes labels and training manifests but does not record hashes for recommendation targets, history, candidate catalogue, CF implementation or library versions; those dependencies have not been independently verified against a frozen validation snapshot. The original unrestricted and popularity NDCG values match the previously saved validation table. No project code was executed during this review.

## Business interpretation of the controlled DEC profiles

In the six 200-cap K=10 fits, the highest-share Television & Video group has mean user-level category share 31.1%–41.6%, compared with 8.5% across all sampled users (lift 3.66–4.89). Its size ranges from 7.8% to 17.5% of users; members with at most two train reviews range from about 8% to 21%. For the same fits, the highest-share `main:Amazon Devices` group has 23.2%–48.2% category share versus 7.5% overall (lift 3.08–6.39); its size ranges from 5.9% to 14.9%, and the low-history fraction ranges from about 9% to 51%. One of these six K=10 refinements did not converge. [Category anchors](../dec_downstream_audit/profiles_01/category_anchors.csv)

These repeated descriptions suggest that review histories contain both TV/video- and Amazon-device-enriched mixtures worth further descriptive study. They are not confirmed customer personas. Anchors were chosen separately as the highest-share group for each category in every fit, a post-hoc maximum; the category information also entered the clustering representation. Category shares average each user's fraction of reviewed items, giving users equal weight, and include all ratings. The `main:` label denotes a taxonomy fallback.

The strongest category description does not consistently identify the same people. For the 200-cap K=10 one-factor pairs, TV/video anchor Jaccard ranges from 0.223 to 0.541, and Amazon-device anchor Jaccard from 0.136 to 0.682. Jaccard is intersection divided by union; the groups can split or merge and an anchor match is not a one-to-one partition alignment. The wide ranges and low overall ARIs support using these descriptions as exploratory review-history summaries, not as dependable persistent customer lists. [Anchor overlaps](../dec_downstream_audit/profiles_01/anchor_overlap.csv), [matched groups](../dec_downstream_audit/profiles_01/matched_groups.csv)

For a concrete example, under 200-cap K=10 `split0_init0_order0`, the TV/video anchor contains 15.1% of users and its mean user-level TV/video review share is 34.1% versus 8.5% overall; its median is four train reviews. This is a candidate for investigating content discovery, not evidence of product purchases, preference, marketing response or higher customer value. Category-specific interventions would need prospective or held-out validation.

## Recommendation performance

All-target validation includes 65,148 users with at least one positive validation review; catalog-only includes 51,506 users. Unrestricted CF all-target NDCG@10 is 0.00396788 and global positive-review popularity is 0.00460557. Each of 24 DEC fits is below unrestricted CF on the point estimate:

| Pretraining cap | K | Six DEC all-target NDCG@10 values: range | Fallback to unrestricted CF |
|---|---:|---:|---:|
| 100 | 5 | 0.00385902–0.00396194 | 82.7%–86.3% |
| 100 | 10 | 0.00385067–0.00395502 | 85.2%–89.3% |
| 200 | 5 | 0.00387483–0.00395755 | 82.8%–87.0% |
| 200 | 10 | 0.00384645–0.00395807 | 85.7%–89.4% |

None of the 24 per-condition paired 95% user-bootstrap intervals for DEC minus unrestricted CF lies entirely above zero. Four lie entirely below zero, all K=10; the remaining 20 include zero. These are exploratory per-condition intervals, not an interval for the mean over training conditions, and the 2×2 conditions are not six independent seeds. Multiple comparisons also discourage singling out one interval. Overall, the results do not demonstrate that DEC restriction improves the frozen unrestricted CF baseline. [Recommendation report](../dec_downstream_audit/rec_full_01/recommendation.json)

There is limited evidence of refinement helping against its own AEKM control in individual comparisons: 3 of 24 paired DEC-minus-AEKM intervals are entirely above zero and none entirely below. All three DEC point estimates are still below unrestricted CF, and these are exploratory comparisons. None of the twelve DEC 200-cap-minus-100-cap paired intervals is entirely above or below zero. These results do not support a consistent benefit of longer pretraining or DEC refinement.

Fallback means the restricted system uses unrestricted CF when fewer than two usable within-cluster neighbours exist. The system makes full recommendations after this fallback and popularity filling; around 71%–72% of recommendation slots in DEC runs are filled by popularity. Across DEC conditions, 4,025–8,341 of 65,148 users have a different list from unrestricted CF. Thus full-system performance reflects a mixture of restricted CF, unrestricted fallback and popularity filling. An analysis restricted to users whose lists changed is selected and descriptive, not a causal estimate; the all-user result remains primary.

Among users with at least one positive validation review, unrestricted all-target NDCG is 0.005815 for 1–2 history reviews (10,280 users), 0.004218 for 3–5 (33,800) and 0.002665 for 6+ (21,068). These groups have different populations and target characteristics; the differences do not imply that more history causes worse recommendations. Band-specific metrics are in the report.

## Limits and next steps

Reviews measure observed engagement, including negative reviews in profiles; they are not purchases or proven preference. Shrunk ratings are not raw averages. Users are retrospectively selected returning reviewers, not a representative sample of Amazon customers. Positive held-out reviews are an offline proxy, not observed revenue or response to recommendations. The test set has been used previously; model decisions remain validation-based and that history must be disclosed.

The practical outcome for this recipe is exploratory category-enriched review-history patterns without stable segment membership or a demonstrated full-system recommendation gain. Before considering a new modelling variant, examine whether the high fallback is appropriate for the application and whether a changed neighbour policy can be evaluated as a separately predeclared hypothesis. Do not silently alter the frozen recipe or select the luckiest run. Further recommendation analysis should compare condition-averaged per-user differences with a paired user bootstrap, report variation across conditions separately, and verify data/code provenance; this review did not calculate such an interval.
