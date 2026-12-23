# Full-history experiment guide

Run from the repository root with Python 3.12 and the project requirements. The storefront already includes its scoring bundle. These steps are for rebuilding the research results. Leave the original test period aside.

## Prepare the benchmark

```bash
python -m pip install -r requirements.txt
python phase2/prepare.py --raw data/raw
python phase2/check.py
python phase2/check_efg.py
python phase2/check_h.py
```

Preparation checks the original benchmark hashes and builds `data/processed/phase2/validation.npz`. For the experiments below supply the full [Electronics metadata](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/meta_categories) in JSON Lines format. Step 01 stores it under `data/raw/raw/meta_categories/`. The first semantic run downloads MiniLM. The complete experiments can take substantial time and memory.

```bash
meta=data/raw/raw/meta_categories/meta_Electronics.jsonl
out=data/processed/phase2/runs
python phase2/run.py --device cpu --models cosine bm25 jaccard --out "$out/items"
python phase2/run.py --device cpu --suite --learn --meta "$meta" --out "$out/abcd"
python phase2/summary.py "$out/abcd"
python phase2/efg.py --device cpu --meta "$meta" --out "$out/efg"
python phase2/report_efg.py "$out/efg"
python phase2/experiment_h.py --device cpu --meta "$meta" --out "$out/h"
```

## A–D · Candidate generation and ranking

### Reading the results

* **A. Temporal ALS** compares plain ALS with 30, 60, 90, 180 and 365-day confidence half-lives. Each positive retains preference 1. Extra confidence is 20 times the decay weight measured at the training cutoff. Compare each paired NDCG change with plain ALS as well as recent popularity.
* **B. Personalized popularity** multiplies 60-day trend by one plus strength times the shopper's share of positive evidence for that product's category or brand. Compare full level-two and level-three paths and brand, uniform versus 90-day history weights, and strengths 1 and 4. Only known attributes enter each share. Unknown attributes keep the trend score. Brand comes from brand or details.Brand, never the store name. Check coverage before interpreting results. If coverage is zero the corresponding rows simply repeat the trend signal.
* **C. Text** compares TF-IDF, normalized MiniLM embeddings and recent popularity multiplied by one plus four times positive cosine similarity to the shopper's 90-day profile. Input text includes title, available brand, category path and up to 300 description characters. Catalog metadata may postdate training. Treat these results as exploratory.
* **D. Complementarity** measures all additional target matches outside recent's top 500. The union can have up to 1,000 items per pair. The fixed-budget comparison replaces up to 50 tail items from recent with the first unseen-in-list alternatives. It reports pairs gained and lost, and a paired change in mean shopper recall. An expanded union on its own does not establish a better 500-item list.
* **D. Ranking** combines recent, ALS, 90-day ALS, LightGCN, level-three temporal popularity at strength 4, TF-IDF and MiniLM. The source set is fixed in advance. Each source contributes at most 500 items before backfill. Reciprocal rank fusion sums 1/(60 + rank). Weighted fusion assigns half the weight to recent and divides the rest equally, after per-list min–max normalization. A constant native list receives 1. Missing entries receive 0. The pool summary counts positive pairs found by only one source.
* **D. LambdaRank** reorders weighted fusion's 500 items. It uses source rank contributions, normalized scores and log history size. Two alternating folds of the shuffled panel train on other shoppers' validation labels, using groups with both positive and unlabeled items. No shopper trains their own ranker. These are cross-fitted development estimates. Other methods use no validation labels for fitting. Preserve a fresh time window for final assessment. Paired intervals are descriptive, with no correction for multiple trials or refitting.

Shoppers with no positive history receive the exact recent fallback. Every list is checked for duplicates and prior reviews. Use `python phase2/check.py --suite` for the CPU integration test, including actual MiniLM and LightGBM. Local checks used synthetic brand examples and a limited real-data slice with titles and categories. The slice is for code verification only.

## E–G · Time windows and ranking

### E · Isolate the value of personalization

The first 5,000 validation shoppers are the original seed-42 A–D panel. Screen by mean NDCG@10 over six popularity half-lives (7, 14, 30, 60, 90, 180 days). Each is tested alone and with five preference half-lives (30, 60, 90, 180, 365 days), five strengths (0.5, 1, 2, 4, 8) and two cosine thresholds (0, 0.4). The 306 results go to `screen.json`.

The score is trend times (1 + strength × cosine), with similarity set to zero below the threshold. Trends use positive reviews. Preference vectors are normalized time-weighted sums of positive product embeddings. An item outside the search prefix cannot make the top ten even with the maximum boost. The fast search retains ties at the bound. The next 20,000 shoppers compare the best five personalized configurations, the original semantic configuration and all six controls in `select.json`. The best personalized and best unpersonalized configurations are selected independently and saved in `locked.json` before confirmation.

### F · Rank the entire candidate union

Split the original training reviews at the 90th percentile timestamp with equal timestamps kept together. An earlier catalog and all seven generators are built using only the earlier history. Features include 60-day and lifetime positive popularity, growth between successive 30-day periods, age of last positive review, raw model scores, category and brand affinity, history length, source count and reciprocal ranks. The seven sources are recent, ALS, 90-day ALS, LightGCN, time-weighted level-three category popularity, TF-IDF and MiniLM.

Sample up to 10,000 shoppers with later positive reviews inside training. A group contributes to fitting when it contains both a positive and an unlabeled candidate and the shopper has positive history. LambdaRank sees every candidate in each such group. Training counts and cutoff are in `fit.json`. The model is saved in `ranker.txt`. No validation labels train the trees. The retrieval models are then rebuilt on all training reviews. Each shopper's deduplicated union of up to 3,500 candidates is scored before selecting 500. Shoppers without positive history get recent popularity. The unlabeled items are proxies for negatives. Snapshot metadata may postdate interactions.

### G · Confirm on disjoint shoppers

The next 50,000 shoppers supply `confirm.json`. Optional `remaining.json` covers the other 371,746 for the original dataset and default sizes. Neither group includes screening or selection shoppers. These are within-validation comparisons, not a fresh future time period. The earlier ranker window can include prior activity by the same shoppers.

Compare **tuned_semantic** and **full_rank** with **tuned_pop** using the paired NDCG@10 differences. **matched_pop** uses the same popularity half-life as the selected semantic model, isolating the personalization effect. **recent** and **original** retain the A–D reference settings. Confidence intervals resample shoppers 2,000 times with the fitted models fixed. They do not capture retraining or multiple-comparison uncertainty. Union recall measures the larger pool's potential and should be interpreted separately from Recall@500.

### Verification

`python phase2/check_efg.py` checks disjoint panels, temporal catalog eligibility, exact ranking against a brute-force reference, fallback, and whether a candidate outside the first 500 can win. The CPU integration check used 49,849 reviews, 3,000 products and 128 confirmation shoppers with reduced model sizes. It exercises the workflow only. Use the server for full-size estimates.

## H · Does personalization improve the 14-day trend?

The grid has 288 personalized settings plus four popularity controls. Trend half-lives are 7, 10, 14 and 21 days. Profile half-lives are 180, 365 and 730 days. Strengths run from 0.5 through 3 in steps of 0.5. Cosine thresholds are 0.3, 0.4, 0.5 and 0.6. The scorer boosts trend by a factor of one plus strength times cosine similarity when that similarity reaches the threshold. It excludes previously reviewed products. Shoppers without positive history receive the matching popularity list.

Using the seed-42 validation order, reuse the first 5,000 shoppers for screening and the next 20,000 for selection. Keep five personalized finalists per trend window, plus the previous seven-day semantic setting if needed. Select one per window by mean NDCG@10 and save the choices before comparison. Skip the earlier 50,000-shopper G panel. Compare on just the next 5,000 shoppers (positions 75,001–80,000). The earlier optional E–G remaining-population run would overlap these shoppers if executed.

**Primary comparison** is semantic_14 versus pop_14. The other windows are exploratory. The first interval for each personalized row compares with its own trend window. The second compares with pop_14. Both are paired 95% percentile intervals over 2,000 shopper resamples. An interval spanning zero leaves the direction uncertain. These comparisons use a common validation period and fixed settings. They do not establish performance in a new time period.

The output folder contains screen.json, selection.json, locked.json, comparison.json, and summary.txt. Run `python phase2/check_h.py` for offline checks of the grid, separate panels, cold start and agreement with full-catalog scoring.
