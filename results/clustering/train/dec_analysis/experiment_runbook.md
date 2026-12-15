# DEC experiment runbook

## Purpose and current evidence

For the existing 115,051 Electronics train-window users, determine whether observed review-history patterns recur, identify which part of the pretrained-autoencoder/K-Means pipeline contributes to seed variation, and assess whether DEC-restricted collaborative filtering helps on validation. Reviews measure engagement, not purchases or proven preference. The retrospectively selected returning reviewers are not representative of all Amazon customers. Shrunk user ratings are not raw ratings.

Saved mean pairwise seed ARI is 0.107 and 0.189 for DEC K=5 and K=10, versus 0.157 and 0.192 for its AEKM control. K=10 seed 1 did not meet the stopping criterion. Existing all-target validation NDCG@10 is 0.003968 for unrestricted CF; the six DEC values range from 0.003830 to 0.003962. See [DEC review](DEC_review.md) and [validation results](../../../recommendation/Electronics_28_cluster_cf_validation_train.json). These are observations, not reasons to pick a seed.

## Step 1: review already generated profiles — no code required

Read [category anchors](category_anchors.csv), [anchor overlaps](category_anchor_overlap.csv), [matched groups](matched_groups.csv), and [profiles](profiles.csv). These tables were generated before the interrupted audit; checks of profile aggregation and ARIs passed, but the category findings have not yet been reviewed. For K=5 and K=10 separately, inspect Computers & Accessories, Camera & Photo, Headphones, Television & Video and the `main:Amazon Devices` fallback. Report each seed's group size, average per-user review share, population share, lift, median history, low-history fraction, breadth and each pair's membership Jaccard. Choose anchor groups independently by highest category share, and separately inspect maximum-overlap matched groups; do not equate the two matches. Note that maximum selection is exploratory, category features are model inputs, and group descriptions cannot independently validate a discovered segment.

Existing seed-pair results show that after maximum-overlap one-to-one matching, DEC K=5 matches 29.5%–44.0% of users and K=10 matches 29.1%–43.1%, depending on the seed pair. This matching metric and ARI answer different questions. Labels themselves have no cross-seed meaning.

## Step 2: isolate K-Means seed effects — ready for user execution

From the project root in PowerShell, with the project's Python 3.12 environment and saved data/checkpoints present:

```powershell
py -3.12 scripts/analyze_dec_track.py --fixed-embedding-control
```

It loads each saved encoder (seeds 0, 1, 2), embeds all users and fits K-Means with `n_init=20` for seeds 0, 1, 2 at K=5 and K=10: **18 K-Means fits**, plus reconstruction and distance checks. It does not fit DEC, read recommendation targets or change saved model checkpoints or shared comparison files. CPU time may be substantial. It writes only under this directory and **overwrites** its previous audit CSVs, `geometry.png`, and `input_sha256.json`; it does not overwrite this runbook or DEC review. Earlier interrupted outputs are exploratory; preserve a copy before running if needed. The corrected plot code has not been executed or visually verified.

Completion requires the final `Written DEC-only audit` message and the files `fixed_embedding_control.csv`, `pretraining_reconstruction.csv`, `pretrained_distance_agreement.csv` and `input_sha256.json`. The script writes these only near the end; interruption leaves no complete control. Check that same-encoder refits approximately reproduce saved AEKM labels and investigate substantial discrepancies before interpretation; small numerical differences can arise across environments. For each encoder and K, compare the three within-embedding pairwise ARIs with saved across-seed AEKM ARIs. High within-embedding agreement with low across-encoder agreement implicates changes upstream of K-Means; it does not distinguish network initialisation, split or training order. Low within-embedding agreement implicates K-Means sensitivity as well. This is diagnostic evidence, not a causal decomposition of all variation.

## Step 3: review recommendation validation — no rerun required

Use the existing [full validation JSON](../../../recommendation/Electronics_28_cluster_cf_validation_train.json) and [main table](../../../recommendation/Electronics_28_main_table_train.csv), plus per-user evaluation files if present. Baseline is unrestricted CF with 50 neighbours, at least two shared items, similarity shrinkage 5 and at least two restricted neighbours before fallback. All six DEC and six AEKM label sets already have results. Summarise both K values and every seed, all-target and catalog-only NDCG/recall/precision, 1–2 / 3–5 / 6+ history bands, fallback reasons, changed-list share, popularity-fill slots and catalog coverage. Confirm denominators in [usercf.py](../../../../scripts/usercf.py). Unrestricted-CF fallback lists are checked for equality in [validation script](../../../../scripts/28_cluster_cf_validation.py).

For the existing result, report per-seed paired bootstrap intervals as such, rather than presenting them as an interval for the mean over seeds. A future paired user bootstrap for the three-seed mean should average each user's scores across the three seeds first, then resample users; bootstrap users consistently across methods. Seed variation remains separately reported, because three seeds do not give a precise distribution. Compare AEKM versus DEC within the same K and seed using per-user scores where available. A conditional analysis on users using restricted neighbours or changed lists is descriptive, has a selected denominator and is not a causal effect.

**Do not rerun script 28 with `--configs` in the shared checkout:** it overwrites shared validation JSON, table and per-user output with only selected configurations. A safe new evaluation requires isolated output paths and a reviewed implementation first. The test window was used previously; make choices on validation and disclose that history.

## Step 4: decide whether further experiments are warranted

After steps 1–3, revisit the following in order:

1. If fixed-embedding sensitivity is low but across-encoder sensitivity is high, isolate AE initialisation, split and minibatch order in a small controlled design. If both are high, report both rather than assigning a single cause.
2. If refinement is worth diagnosing, compare K=10 seed 1 at a prespecified larger update cap with its saved 100-update fit. A new script or isolated output path is necessary: the existing `27_dec_clusters.py` hard-codes the cap and overwrites saved labels and JSON for the same K and seed. The script does not save refined encoder checkpoints, so continuing the existing run or measuring its final reconstruction cannot be assumed; a longer run would be a reproducible **refit**, not a continuation. Report the changed cap and reproducibility limits.
3. Only if the input-weight question remains material, compare 50% and 70% category weighting with matched seeds and independent feature/model output paths. The existing pipeline uses fixed feature paths, so this requires implementation and verification before issuing a command. Do not overwrite the frozen 50% representation.

An IDEC-style reconstruction term would be a different method and is outside this DEC-focused runbook. A decision to add it requires a separate scope and protocol.

## Interpretation and stopping rule

Before any new validation-based model selection, predeclare candidate configurations and report all seeds. Retain the existing rule of mean all-target validation NDCG@10, with catalog-only NDCG as tie-break, while reporting intervals and the exploratory nature of selection. Do not pick the best seed or use cluster silhouette as a recommendation metric. Stop if the diagnostic questions are answered and the existing DEC variants show no practically useful, reproducible recommendation gain. A no-gain conclusion is a valid result. Any content or recommendation action suggested by review patterns remains a hypothesis for later evaluation.

## Reproducibility and status

Record runtime, Python and library versions, machine, input hashes, any errors and the exact invocation. The only ready command above has **not** been rerun since the user requested no code execution. The figure fix and the runbook have been reviewed statically only. Do not infer success until the command completes and outputs are inspected. If files or dependencies are missing, report the error rather than changing the population or implementation silently.
