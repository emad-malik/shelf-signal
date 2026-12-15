# DEC fixed-embedding control: review

The fixed-embedding control produced all four expected final files, including the hash manifest. The completion message and exit status were not available for inspection; the completed output files indicate that the script reached its final output stage. No code was run during this review.

## Finding: instability arises upstream of K-Means initialisation in these runs

Holding each saved encoder fixed, K-Means with `n_init=20` and seeds 0–2 produced pairwise ARI ranges of 0.991–1.000 for K=5 and 0.975–0.999 for K=10. In contrast, saved AEKM fits across the three encoder seeds have pairwise ARIs of 0.043–0.291 for K=5 and 0.130–0.267 for K=10. See [fixed-embedding results](fixed_embedding_control.csv) and [saved seed pairs](seed_pairs.csv).

The refitted labels also agree closely with their saved AEKM counterparts (ARI 0.977–1.000). Thus, in this bounded test, changing K-Means seeds on a fixed encoder has much less effect than changing the saved encoder runs. The saved encoder seed simultaneously changes initial weights, the pretraining holdout and minibatch order. This experiment cannot attribute the difference to one of those causes or establish whether the underlying data has natural clusters.

Pairwise distance-rank Spearman correlations across the three pretrained embeddings are 0.453–0.594, on 20,000 sampled user pairs. Correlations with the shared 20-PC space are 0.526–0.629. These are supplementary geometry diagnostics: random pair-distance rank agreement does not directly measure nearest-neighbour preservation, and the sample is not a confidence interval. [Distance results](pretrained_distance_agreement.csv)

Held-out reconstruction MSE is 0.00351–0.00394 per input coordinate. The same holdout scores 0.02732–0.02882 when reconstructing from the first ten existing PCs and zeroing the remaining ten; a training-mean predictor scores 0.268–0.270. This is a useful reconstruction comparison, not a clustering benchmark: the retained PCs are a fixed rank-10 linear baseline from PCA fitted on the full train-window population, whereas the nonlinear autoencoder was pretrained on the other users. Excellent reconstruction does not guarantee stable latent distances or business usefulness. All best epochs are 99–100 out of the 100-epoch cap. [Reconstruction results](pretraining_reconstruction.csv)

## Category patterns: recurring enrichment, variable membership

Each anchor is chosen independently as the group with the highest average per-user review share for that category. Anchor selection is post hoc, and the categories were part of the input. The anchor Jaccard is intersection divided by union of the two selected user sets; it does not account for split or merged groups. [Anchors](category_anchors.csv), [overlaps](category_anchor_overlap.csv)

| DEC K | Category | Highest-group share across seeds | Lift across seeds | Pairwise anchor Jaccard |
|---|---|---|---|---|
| 5 | `main:Amazon Devices` | 19.2%–35.5% | 2.54–4.71 | 0.205–0.668 |
| 5 | Camera & Photo | 12.6%–17.5% | 1.42–1.97 | 0.075–0.200 |
| 10 | `main:Amazon Devices` | 37.6%–50.5% | 4.98–6.70 | 0.255–0.412 |
| 10 | Camera & Photo | 21.3%–23.7% | 2.40–2.68 | 0.120–0.608 |

An enriched Amazon-device review-history mix appears in every run, but membership overlap varies considerably; seed 1 at K=10 did not converge. Camera-enriched descriptions also recur, more strongly at K=10, while the seed-1 anchor overlaps poorly with the others. In K=10 camera anchors, 31%–48% of users have at most two train reviews, limiting interpretation. The `main:Amazon Devices` label is a taxonomy fallback. These are patterns in observed reviews among the selected returning-reviewer sample, not purchases or established preferences.

The corrected [geometry figure](geometry.png) was visually inspected: native silhouettes are no longer clipped, and spaces are labelled separately. DEC's high native silhouette cannot be compared as an independent common-space improvement because DEC changes the embedding.

## Implications and next step

The control supports investigating autoencoder pretraining conditions rather than spending the next diagnostic budget on more K-Means seeds. A small factorial study holding the validation split and data fixed while varying network initialisation and minibatch order would separate those factors; a separate split sensitivity check can follow. The design and isolated outputs need implementation before a command can be offered. Do not overwrite the existing shared fits.

The saved recommendation validation still shows all six DEC runs below unrestricted CF in all-target NDCG@10, with substantial fallback. The fixed-embedding control did not measure recommendation performance and does not alter that result. Further business claims require the paired AEKM-versus-DEC and fallback analysis described in the [runbook](experiment_runbook.md).
