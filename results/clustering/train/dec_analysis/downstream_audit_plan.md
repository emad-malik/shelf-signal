# Controlled DEC: business profiles and recommendation evaluation

## Question

Do category-enriched review-history descriptions recur across the controlled pretraining conditions and budgets, and does restricting CF neighbours with those groups improve held-out recommendation ranking? These are separate outcomes: descriptive profile recurrence does not establish stable membership, and clustering metrics do not establish recommendation performance.

The [audit script](../../../../scripts/dec_downstream_audit.py) reads all six conditions, both 100- and 200-epoch caps, K=5 and K=10, and both AEKM and DEC. It checks full-population user index alignment and saves to a new run directory under `results/clustering/train/dec_downstream_audit/`. Existing IDs are refused. It does not change saved labels, checkpoints or shared comparison files. It is **prepared but untested**, because project code execution is reserved for the user.

## 1. Business meaning

```powershell
py -3.12 scripts/dec_downstream_audit.py --run-id profiles_01 --mode profiles
```

Outputs include per-group review-history profiles, per-category highest-share anchors, overlap of those anchors between conditions differing in one factor, and maximum-overlap matched groups with category-profile distances. Use category share and lift over all sampled users, group size, median review count, fraction with at most two reviews, breadth and shrunk ratings. Category profiles average each user's fraction of reviews and include all ratings. Anchors are selected post hoc and may split or merge; category was part of the input. Jaccard is intersection over union; compare it alongside group size and category descriptions. Do not compare cluster IDs directly across fits.

Recurrence of an enriched description is not proof of a stable customer segment or independent validation. `main:` entries are taxonomy fallbacks. Reviewers are retrospectively selected returning reviewers; reviews show observed engagement, not purchases or proven preference, and shrunk ratings are not raw means.

## 2. Recommendation usefulness

Run a small wiring check first:

```powershell
py -3.12 scripts/dec_downstream_audit.py --run-id rec_smoke_01 --mode recommend --sample 3000 --n-boot 100
```

If its manifest reports `complete`, run the full evaluation:

```powershell
py -3.12 scripts/dec_downstream_audit.py --run-id rec_full_01 --mode recommend --n-boot 2000
```

The full evaluation scores unrestricted user-CF, global positive-review popularity, and all 48 restricted systems (two budgets × six conditions × two K × two methods) on the same positive-validation-target users and candidate catalogue. It uses the frozen recipe in the existing baseline. It may take substantial time and memory: it stores recommendations for every system and saves per-user metric parquet files in its own directory. The sample is a wiring check and cannot establish performance. The full evaluation reads the validation target split, not test; the test set was used previously and that history must be disclosed.

`recommendation.json` reports overall and history-band metrics, catalogue coverage, fallback by reason, popularity-fill share, and paired user-bootstrap NDCG differences against unrestricted CF. It also reports matched DEC versus AEKM and 200 versus 100 differences for each condition and view. Per-user files support further paired condition-averaged analysis. Report all conditions; the 2×2 design is not six independent random seeds, and per-condition intervals do not constitute a seed-averaged interval. Many comparisons are exploratory and should not be cherry-picked. When studying changed-list users, disclose the denominator and treat the conditional effect as descriptive, not causal. Inspect non-converged K=10 runs separately.

All-target and catalog-only views use different eligible-user populations; report their user counts. NDCG on held-out positive reviews is an offline proxy, not a measured purchasing or business outcome. A no-gain result is valid.

## Completion

Each command creates a fresh run directory with a manifest marked `running`, then `complete` only after writing outputs. Check for `Complete:` and the manifest status. Failed runs may leave partial output; use a new run ID. Smoke outputs should never be reported as full results. Share completion or error details for review. The script records label and manifest hashes, but full provenance of validation data and dependencies should be checked before treating results as final.
