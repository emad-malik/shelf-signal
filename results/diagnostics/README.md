# Phase 1 · Why do so few top-ten recommendations match later reviews?

**Sampling removed useful evidence. Ranking remains the larger problem.** Restoring all earlier reviews made 12,772 additional positive test reviews possible to predict. It nearly doubled the share of a fixed shopper panel with a usable neighbor. Neither existing ranking rule showed a consistent benefit across both time windows.

## What counts as a successful recommendation?

For each returning shopper, hide their later reviews. Recommend ten products they have never reviewed using only earlier reviews. Count a match when a product receives four or five stars from that shopper in the hidden period. These labels measure recovery of recorded reviews. Unreviewed products may still be relevant, and the data do not measure impressions, purchases or satisfaction with a recommendation.

Validation uses training history and 65,148 shoppers with positive validation reviews. Test uses training plus validation history and 53,508 shoppers with positive test reviews. Within each window the same shoppers and targets are used across history pools. There are no zero-history shoppers in this sample.

## Where the test misses come from

Of **121,548** positive shopper-product pairs, the recent popularity baseline recovered **1,811** after removing previously reviewed items. The rest break down as follows.

| Outcome | Pairs | What it means |
|---|---:|---|
| Absent from all earlier benchmark reviews | 32,578 | An earlier-review catalog cannot serve these products. Their actual launch dates are unknown. |
| Present in full history but lost to sampling | 12,772 | More history restores eligibility for recommendation. |
| Present in sample history but outside the shopper's ten picks | 74,387 | Most misses occur here. The ranking needs a better way to select among available products. |
| In the ten picks | 1,811 | 1,719 shoppers received at least one match. |

The first two rows explain 45,350 missing pairs (37.3%). Sampling accounts for 28.2% of those missing pairs. Even with perfect ordering of the sampled catalog, 9,103 shoppers have no reachable target. Among the 44,405 with a reachable target, scoring only reachable positives raises recent popularity Recall@10 from 1.85% overall to 2.42%. This changes the question and the denominator. Keep the original score as the headline.

## How much does the sample matter?

[The original sampler](../../scripts/01_collect_data.py) required a training review and a later review. It split the 753,604 eligible people into thirds by training activity, shuffled within each third and allocated each a third of the one-million-review budget. It retained complete histories for 115,051 people. Longer histories cost more of that budget. Just 10.4% of sampled people had ten or more training reviews, versus 22.5% of eligible people. Mean training history fell from 7.98 to 5.88 reviews.

Eligibility and budget both use later activity. This selects for returning shoppers and excludes 851,214 training-only reviewers and 36,208 people with no training history. The ranking scores use earlier reviews only. The source itself is already a 5-core benchmark, so even the full comparison cannot establish performance on all Amazon shoppers.

### Keep the shoppers fixed and restore history

| Test history | Earlier reviews | Reachable pairs | Recent popularity hits (shoppers) | Panel with neighbor | Panel CF NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Original sample | 834,972 | 76,198 | 1,719 | 37.76% | 0.00236 |
| All eligible returners | 7,092,250 | 88,628 | 1,715 | 64.96% | 0.00274 |
| All earlier reviewers | 14,258,071 | 88,970 | 1,715 | 69.52% | 0.00254 |

Reach and recent popularity use the entire evaluation cohort. Collaborative filtering (CF) comparisons use a fixed random panel of 5,000 per window (seed 42) for computational cost. A usable neighbor shares at least two products and positively reviewed something the shopper has yet to review. The full-history change in panel CF NDCG@10 was +0.00018 on test (95% paired bootstrap interval −0.00081 to +0.00122) and −0.00078 on validation (−0.00178 to +0.00020). Both include zero. Recent popularity rose from 2,407 to 2,577 hit shoppers on validation and fell by four on test. More coverage alone gives no reliable improvement here.

### Change the sampling rule at comparable budgets

Keep the panel in every draw, add whole histories uniformly from the indicated pool, then average three draws (seeds 7, 42, 91). Match either 115,051 people or approximately 676,272 **training** reviews. The latter stops before the next whole history would exceed the budget. Validation reviews are added for test, so the final history sizes differ.

| Test panel | Reachable pairs (%) | With neighbor | CF NDCG@10 |
|---|---:|---:|---:|
| Original | 64.10% | 37.76% | 0.00236 |
| Returners, matched people | 64.68% | 43.52% | 0.00226 |
| Returners, matched training reviews | 62.23% | 39.94% | 0.00205 |
| Any training reviewer, matched people | 60.07% | 40.63% | 0.00174 |
| Any training reviewer, matched training reviews | 57.30% | 37.15% | 0.00167 |

Matching people allows more reviews. Matching reviews gives smaller changes in neighbor availability and can lose product coverage. These are sensitivity checks on the original shoppers. They cannot tell us how a new population would score. Panel rankings use consistent compact ID tie breaks across draws, which can differ from the original sample registry.

## Why the two existing rankings struggle

Hit rate is the share of shoppers with a match. Recall averages each shopper's fraction of positive products recovered. NDCG rewards earlier matches and normalizes by that shopper's best possible ordering of the targets. All three use ten slots. A score of 0.01117 does **not** mean 1.117% of shoppers received a match.

| Original sample | Validation NDCG | Test NDCG | Test hit rate | Test recall |
|---|---:|---:|---:|---:|
| Uniform unseen products, exact expectation | 0.000022 | 0.000020 | 0.0073% | 0.0038% |
| User CF with popularity fill | 0.00397 | 0.00248 | 0.87% | 0.47% |
| CF first pick when available, remaining slots recent | 0.01223 | 0.01022 | 3.18% | 1.83% |
| Recent popularity | 0.01298 | 0.01117 | 3.21% | 1.85% |

**CF often runs out of evidence.** The existing rule weights up to 50 neighbors using cosine similarity discounted for low overlap. It fills 65.0% of test slots with all-time popularity. The share without a usable neighbor is 100% for one prior review, 93.4% for two, 73.7% for three to five and 39.8% for six or more.

**Even a usable neighbor can give poor advice.** Among the 20,630 shoppers with neighbors, only 35 matched the first CF pick. CF scored 0.00393 versus 0.01539 for recent popularity in that group. Giving CF the first slot when possible reduced overall NDCG by 0.00096 (95% paired interval −0.00115 to −0.00076, 2,000 shopper resamples). This isolates the cost of promoting that pick while keeping recent popularity for the other slots.

**One shared list misses individual interests.** Recent popularity halves the weight of a positive review every 60 days. Only 33 of its top 100 products also make the all-time top 100. It shares 64 with the subsequent top 100 among already observed products. Yet just 19,033 positive test pairs (15.7%) fall within even the first 1,000 recent products before shopper exclusions. Another sign of sparse history is that 28,343 pairs have just one to five prior reviews.

## Decision for the next phase

Keep recent popularity as the benchmark. Sample the **evaluation shoppers** for speed while retaining the full earlier history for evidence. Define future cohorts from information available at the cutoff and report unseen-product and zero-history cases separately. Measure how often a target enters the candidate list before measuring the order of the final ten.

One promising hypothesis is product category continuity. Of 111,810 test pairs with known level-three categories, 33.3% repeat a category in that shopper's earlier reviews versus 22.9% after shuffling products across events. Validation shows 32.1% versus 21.1%. This is descriptive evidence, not a measured recommendation gain. Use validation for future decisions and reserve a fresh time period for confirmation because this test has already been inspected.

## Reproduce and inspect

The [source manifest](source.json) records SHA-256 digests for the downloaded [Electronics benchmark](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/benchmark/5core/timestamp). All 990,029 saved sample rows matched both ways by split, user, parent product, rating and timestamp, including multiplicities. The 15,473,536 source rows also matched saved split counts, user counts, total product count and rating frequencies. Original file hashes were unavailable for the unsampled population.

Use Python 3.12 with project dependencies and DuckDB 1.5.5. Keep the original processed files for comparison. On a fresh checkout rebuild via step 01 with `--target-interactions 1000000 --seed 42`, step 02, then the feature pipeline (08–17) and step 19 for both `train` and `train_valid`. Step 39 reads `Electronics.{train,valid,test}.csv` in `data/raw/` or its `benchmark/5core/timestamp/` subdirectory. Run from the repository root with assertions enabled.

```powershell
py -3.12 -m pip install duckdb==1.5.5
py -3.12 scripts/38_recommendation_diagnostics.py
py -3.12 scripts/39_verify_source.py
py -3.12 scripts/40_support_audit.py
py -3.12 -m unittest test_diagnostics
```

See [validation](train.json) and [test](train_valid.json) for all metrics and subgroup counts. Support bins count earlier reviews in groups of 0, 1, 2–5, 6–20 and 21+. See the [validation draws](support_train.json) and [test draws](support_train_valid.json) for every history comparison. Only aggregate results are published.
