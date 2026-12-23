# Shelf Signal · Can personal taste improve a trending list?

**Emad Iqbal · 00000582353**

School of Interdisciplinary Engineering and Sciences (SINES), NUST · Applied Machine Learning · Individual project

[Submission poster (A0 PDF)](results/hybrid/Emad_Iqbal_Poster.pdf) · [Experiment H results](results/phase2/experiment_h.csv) · [Research notebook](notebooks/Recommendations.ipynb) · [Reproduction guide](phase2/README.md)

A shopper likes a pair of earbuds. Should the next ten suggestions follow what everyone else likes, what similar shoppers liked, or what the shopper's own review tells me? I started by grouping reviewers. After finding that even a good group could offer very little shared product history, I switched to a different question. Can the words describing a product help me personalize a short-lived trend?

I chose **semantic_10** for the storefront. It combines a ten-day popularity half-life with a much longer record of individual interests. In the last comparison it matched at least one later favorite for **210 of 5,000 shoppers**. The same ten-day trend alone reached **200**. Its NDCG@10 was the highest observed in that comparison. The planned 14-day comparison was inconclusive, and the ten-day model did not establish a clear advantage over 14-day popularity.

![Project poster with pipeline and matched comparisons](results/hybrid/preview.png)

## Try the storefront

Use Python 3.12 from the repository root.

```bash
python -m pip install -r demo/requirements.txt httpx
python test_demo.py
python -m uvicorn demo.app:app --port 8040
```

Open [Signal](http://127.0.0.1:8040). The packaged data works offline once dependencies are installed. For Docker, run `docker build -t shelf-signal .` and `docker run --rm -p 127.0.0.1:8040:8000 shelf-signal`.

1. Start as **Guest**. With no reviews, For You and Trending show the same list.
2. Try a five-star review of the TOZO T6. The T10 moves up and the T12 enters the displayed ten. Switch to Trending to isolate the effect of the review.
3. Open any pick and rate it. All rated products disappear from future picks. Four and five stars also contribute to the interest profile. Try up to three reviews including any preset history. Reset clears your additions.
4. Switch to a fictional shopper to start from a different history. Bookmarks are separate for each shopper on this browser. They do not affect ranking.

The [FastAPI app](demo/app.py) scores each request using a frozen historical catalog. It stores no real shopper histories. The example ratings are local to the page. The [interface](demo/index.html) adapts between a desktop sidebar and mobile tabs, with light and dark themes and category illustrations. [Design token attribution](demo/AppleDesign-LICENSE.txt).

## 1. Define the task before choosing a model

I treated the problem as ranking ten unseen electronics products per shopper. I knew what people reviewed and when. I had no record of which products they saw and ignored, so I could not label every unreviewed product a dislike. I used later four- and five-star reviews as observed positives. This measures recovery of recorded favorites, not sales or the effect of displaying a recommendation.

I excluded every product already reviewed, including low ratings. A shopper needed at least one positive in the evaluation window to contribute to the metrics. I kept positives missing from the earlier catalog in the main denominator. An in-catalog comparison answers a separate question about ranking reachable products.

| Measure | Question I used it to answer |
|---|---|
| Hit@10 | What share of shoppers had at least one match? |
| Precision@10 | What share of the ten positions matched? |
| Recall@K | What fraction of a shopper's later positives appeared in the first K, averaged across shoppers? |
| NDCG@10 | How early did matches appear relative to an ideal list for that shopper? |
| MRR@10 | How early was the first match, with zero for no match? |

I used **NDCG@10** to select models. I used Recall@100 and Recall@500 to distinguish a retrieval problem from a ranking problem. I compared models on the same people and resampled paired shopper differences 2,000 times for 95% intervals. The intervals hold the fitted models fixed.

## 2. Collect and sample the data

I used the [Amazon Reviews 2023 Electronics benchmark](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/benchmark/5core/timestamp), its original 5-core timestamp splits and matching parent-product metadata. I joined on `parent_asin` to keep product variants under a common identifier. The benchmark already filters interactions by activity. Its population does not represent every first-time visitor.

| Split | Original rows | Initial sample |
|---|---:|---:|
| Training | 13,096,427 | 676,272 |
| Validation | 1,161,644 | 158,700 |
| Test | 1,215,465 | 155,057 |
| Total | 15,473,536 | 990,029 |

I wanted a manageable first study that kept each selected person's complete history. [Step 01](scripts/01_collect_data.py) required a training review and at least one later review. I ranked the 753,604 eligible shoppers by training activity and divided them into three equal-sized groups. With seed 42 I shuffled within groups and assigned each about one third of the million-review budget. I retained 115,051 shoppers and 219,656 products.

That decision had a cost. Longer histories consumed more budget. Eligibility and the budget also depended on future activity. This favored returning shoppers and left genuine zero-history shoppers outside my initial evaluation. I revisited the decision explicitly after the first model comparisons.

## 3. Load, check and explore

[Step 02](scripts/02_load_data.py) converted the inputs into typed Parquet tables with Polars. I retained raw prices and parse status so a missing entry stayed distinguishable from a failed conversion. I confirmed row counts, required identifiers, valid stars, chronological boundaries and unique shopper–product pairs across splits. I kept the supplied timeline intact.

| Observation from the original sample | Decision it motivated |
|---|---|
| [99.9966% of the training matrix was empty](results/eda/Electronics_03_sparsity.json) | I stored interactions sparsely and measured neighbor availability explicitly. |
| [49.2% of training items had one review](results/eda/Electronics_02_distributions.json) | I shrank means toward the historical average so one enthusiastic rating carried less weight. |
| [About 56% of training products lacked a usable price](results/eda/Electronics_04_metadata.json) | I kept a missingness flag and avoided making price a requirement for recommendation. |
| [54.3% of test reviews involved products absent from training](results/eda/Electronics_05_coverage.json) | I distinguished products missing from history from products the ranker missed. Adding validation history lowered this figure to 35.2% for all test ratings. |

[Integrity checks](results/eda/Electronics_01_integrity.json) · [Rating distributions](results/eda/Electronics_02_ratings_by_split.png) · [Popularity curve](results/eda/Electronics_03_item_popularity.png)

## 4. Represent shoppers and products

I built separate training-only and training-plus-validation histories. Whenever I evaluated a later window I fitted transformations on the history available at its cutoff.

- **Products.** I extracted category paths, pooled rare categories, encoded category membership, and constructed review volume, smoothed ratings, log price and a missing-price indicator. I checked alternative category block weights so one large block would not dominate distances.
- **Shoppers.** I combined log activity, a mean rating smoothed with five observations at the historical mean, and category entropy with 127 shares across two category depths. A shopper who rates every product highly should not automatically look like someone who likes the same products.
- **Scaling and compression.** I standardized the numeric features, balanced them against the category block and checked alternative transformations. The first 20 principal components captured about 89.94% of variance in the original 130-column shopper representation. I retained these for the segmentation study.
- **Validation.** I checked shapes, missing values, catalog and user alignment, and the history boundaries before constructing candidate lists and targets.

[Shopper features](results/preprocessing/Electronics_12_user_features_train.json) · [PCA](results/preprocessing/Electronics_14_user_pca_train.json) · [Final schemas](results/preprocessing/Electronics_17_final_features_train.json) · [Target preparation](scripts/19_recsys_interactions_and_targets.py)

## 5. Try clustering, then test whether it helps shoppers

I expected people to share interests even if they had reviewed different products. I compared K-means, Gaussian mixtures, HDBSCAN, autoencoder plus K-means, and deep embedded clustering (DEC). I examined group sizes, noise, separation, seed agreement and stability over time. Those diagnostics describe a partition. Only later reviews could tell me whether it improved recommendations.

**First attempt.** My [user collaborative filter](scripts/usercf.py) ranked up to 50 neighbors by cosine similarity discounted by shared count divided by shared count plus five. Each neighbor needed at least two shared reviews and an unseen positive. I tried restricting the search to the shopper's group. With a single review there could never be a qualifying neighbor. Even the best HDBSCAN restriction [fell back about 96% of the time](results/recommendation/Electronics_28_main_table_train.csv).

**Second attempt.** I pooled popular products within groups. This allowed two shoppers with no items in common to share evidence. I varied time decay, group weight and the number of neighbor picks. I screened 16 configurations across five families, then compared a fixed blend with weights adapted to history length. All five validation folds chose ten DEC groups with 25% group weight in the fixed policy.

**What survived the later replay?** On 53,508 sampled test shoppers, recent popularity scored 0.011173 NDCG@10. Reserving one place for a neighbor when available scored 0.010217. Adding fixed DEC scored 0.010188. The matched DEC difference was −0.000029 with a 95% interval from −0.000184 to +0.000130. Even among 1,530 one-review shoppers, trend and group policies reached 101 and 100 shoppers respectively. I retained clustering as an investigated hypothesis and removed it from the final scoring rule.

[Family comparisons](results/hybrid/validation_extensions.json) · [Later replay](results/hybrid/replay.json) · [First-review audit](results/hybrid/first_review.json) · [Clustering notebook](notebooks/Recommendations.ipynb)

## 6. Diagnose the misses before adding complexity

I went back to the full source. All 990,029 sampled rows matched by split, shopper, product, rating and timestamp. I checked source counts and rating frequencies and recorded [file hashes](results/diagnostics/source.json). I then held the evaluation shoppers fixed while restoring earlier interactions.

Of 121,548 positive pairs in the sampled test period, 32,578 had no earlier benchmark review, 12,772 had disappeared through sampling, 74,387 were available but missed by recent popularity, and 1,811 were recovered. Those are pairs. The 1,811 matches belonged to 1,719 different shoppers.

Restoring history raised the fraction of a fixed 5,000-person panel with a usable neighbor from 37.76% to 69.52%. The ranking gain remained uncertain. Even among people who had a neighbor in the sample, only 35 of 20,630 matched the first neighbor pick. I decided to sample evaluation shoppers and keep all earlier reviews for evidence.

A different signal looked promising. Among targets with known level-three categories, 33.3% repeated an earlier category, versus 22.9% after shuffling products across events. I used that observation to motivate product and text experiments. [Complete diagnostic report](results/diagnostics/README.md)

## 7. Rebuild retrieval on full history

I used all 13,096,427 training reviews. They defined 329,445 products and 10,548,000 positive edges. I sampled 5,000 of the 446,746 eligible validation shoppers with seed 42. This included 205 people without training history. I evaluated against the historical catalog without sampling easier negative products. These scores use different people from the earlier replay.

| Method on the same 5,000 shoppers | NDCG@10 | Recall@500 |
|---|---:|---:|
| Recent popularity, 60 days | 0.013069 | 15.363% |
| Item cosine | 0.002617 | 3.522% |
| Item Jaccard | 0.003404 | 4.471% |
| BM25 item weighting | 0.002161 | 2.517% |
| Implicit ALS | 0.004668 | 7.202% |
| LightGCN | 0.003974 | 7.315% |
| ALS, 90-day confidence decay | 0.006340 | 10.307% |
| TF-IDF | 0.002273 | 3.577% |
| MiniLM similarity alone | 0.002247 | 2.923% |
| MiniLM with recent popularity | **0.013225** | **15.843%** |

Item similarity can start with one product. It generated candidates for 94.26% of the panel, but many were irrelevant to the later reviews. I moved to implicit ALS to learn latent preferences, then LightGCN to propagate information across the interaction graph. Even with 11 or more reviews, users scored higher under recent popularity than under either initial model. I investigated the signal those models omitted, namely time.

### Experiments A–D

**A · Recency in ALS.** I varied the confidence half-life from 30 to 365 days. Ninety days gave the best observed ALS ranking. The paired gain against plain ALS was +0.001672 with an interval from −0.000032 to +0.003301. I kept temporal ALS as a candidate source because it also found 153 positive pairs missed by the six other generators.

**B · Category and brand preferences.** I multiplied the popularity score by a boost based on each shopper's category or brand history. I compared two category depths, brand, uniform and decayed preferences, and two boost strengths. Large boosts sometimes hurt. A previous purchase can mean a need has already been met.

**C · Semantic text.** I encoded titles, available brands, category paths and short descriptions with TF-IDF and MiniLM. Similarity alone struggled. Boosting currently popular products with semantic similarity gave the best observed NDCG on this panel, although the paired interval against popularity included zero. I decided to tune both parts independently.

**D · Combine sources.** Seven lists together recovered 22.66% of targets on average, with up to 3,500 slots. Weighted fusion kept only 11.66% recall at 500. Reciprocal rank fusion scored 0.010314 NDCG@10. My first LambdaRank model scored 0.012860 but could only reorder the 500 candidates retained by weighted fusion. I changed the order of operations in F.

[Initial item comparisons](results/phase2/README.md) · [Models](phase2/models.py) · [Fusion](phase2/fusion.py)

## 8. Separate tuning from comparison

**E · Tune the two clocks.** I screened 300 semantic configurations and six popularity controls on the original 5,000 shoppers. I selected finalists with another 20,000. Popularity favored a 14-day half-life. Semantic scoring selected seven days for trends, 365 days for the profile, a boost of two and a cosine threshold of 0.4.

**F · Score before pruning.** I split training history at its 90th timestamp percentile. I trained LambdaRank on later events within that training period, using 3,114 informative groups and 7,160,689 pairs. I rebuilt the seven generators using all training reviews. The ranker saw about 2,214 candidates per shopper on average. Full-union ranking still scored poorly, so I did not deploy it.

**G · Check 50,000 different validation shoppers.** The seven-day semantic model beat seven-day popularity by 0.000407 NDCG, with a paired interval from +0.000182 to +0.000626. Its difference against independently tuned 14-day popularity was −0.000036, with an interval spanning zero. Holding the trend window fixed changed the question I could answer.

| G model | NDCG@10 | Hit@10 | Recall@500 |
|---|---:|---:|---:|
| 14-day popularity | 0.014017 | 4.150% | 15.191% |
| 7-day popularity | 0.013574 | 3.986% | 14.970% |
| 7-day semantic | 0.013981 | 4.088% | 15.502% |
| Full-union LambdaRank | 0.005860 | 1.822% | 13.139% |

## 9. Experiment H and my final choice

I wanted to know if personalization could improve the 14-day control. This time I kept five personalized finalists **per trend window** after screening 288 configurations. I selected one per window on the earlier selection panel, skipped G's 50,000 shoppers, and compared the locked choices on 5,000 other validation shoppers.

| Trend half-life | Popularity NDCG@10 | Personalized NDCG@10 | Paired 95% interval for the change |
|---|---:|---:|---:|
| 7 days | 0.012944 | 0.013446 | −0.000250 to +0.001238 |
| **10 days** | **0.012793** | **0.013524** | **+0.000174 to +0.001298** |
| 14 days | 0.013034 | 0.013137 | −0.000585 to +0.000819 |
| 21 days | 0.013050 | 0.013185 | −0.000600 to +0.000866 |

I selected the **ten-day semantic model** for early ranking and Recall@100 (8.417%). The seven-day model led Hit@10 and the 21-day model led Recall@500. The ten-day gain against its own control was 5.7% relative. Against 14-day popularity its paired interval was −0.000124 to +0.001118. The planned 14-day personalization comparison also included zero. I treat my storefront choice as exploratory because I inspected several comparisons. The intervals are unadjusted and do not cover selection or refitting uncertainty.

[Reported H metrics and intervals](results/phase2/experiment_h.csv) · [Search and comparison code](phase2/experiment_h.py)

## 10. How a recommendation reaches the screen

1. Sum positive product reviews, halving each review's weight every ten days from the last training timestamp.
2. Encode product text with MiniLM. Average the shopper's positive product vectors with a 730-day half-life and normalize the result.
3. When cosine similarity is at least 0.5, multiply trend by `1 + 2 × similarity`. Otherwise leave the trend unchanged. A shopper without positive evidence receives the unmodified trend.
4. Remove every reviewed product, sort by score and show ten. Saved items do not change the profile.

The [exporter](phase2/export_demo.py) computes trend from the full training split. The demo permits three reviews. Even after three exclusions at least ten of the initial thirteen products remain. Since the maximum boost is three, an item below one third of the thirteenth trend score cannot enter the top ten. This leaves **99 candidates** and makes live scoring possible without a large model download.

The checked-in example uses locally available titles and categories. The research run also included available brand and description text. The example demonstrates the selected rule and may give different rankings. To export using the full metadata, run `python phase2/export_demo.py --meta data/raw/raw/meta_categories/meta_Electronics.jsonl` and rebuild the container.

## Reproduction and limitations

- **Demo and poster.** The demo requires only the small dependencies above. Install `reportlab` and `pypdfium2`, then run `python scripts/34_poster.py` for the A0 PDF and preview.
- **Early work.** Install `requirements.txt`. Run `python scripts/01_collect_data.py --target-interactions 1000000 --seed 42`, then steps 02–07 for loading and EDA. The notebook includes optional rebuild cells for feature engineering and segmentation. Steps 33, 35, 36 and 37 document the hybrid experiments. Historical exports stay under ignored processed data so they cannot replace the live shop.
- **Diagnostics and final research.** See the [sampling audit](results/diagnostics/README.md) and [full-history protocols](phase2/README.md). The later tables summarize recorded experiment runs. H's CSV transcribes the reported aggregates, combining the identical previous and seven-day rows. Raw data, individual review histories, full embeddings and trained research models stay outside the repository.
- **Scope.** Reviews are selective. Metadata is a snapshot that may postdate historical decisions. Review-only retrieval cannot recover products absent from history. The original test period was inspected during the earlier research. H compares separate shoppers in a common validation period. It does not establish performance in a new time period or an effect on purchases.
