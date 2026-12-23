# Full-history validation · CPU experiments

Same 5,000 validation shoppers, 9,904 distinct positive targets, 329,445 earlier products, no sampled negatives. Of these shoppers, 205 had no history and received the popularity fallback. See [experiment guide](../../phase2/README.md).

| Method | Hit@10 | NDCG@10 | Recall@100 | Recall@500 | Catalog coverage@10 |
|---|---:|---:|---:|---:|---:|
| Recent popularity | 3.72% | 0.013069 | 7.22% | 15.36% | 0.004% |
| Jaccard | 0.94% | 0.003404 | 1.77% | 4.47% | 11.05% |
| Cosine | 0.72% | 0.002617 | 1.34% | 3.52% | 10.47% |
| BM25 | 0.56% | 0.002161 | 0.97% | 2.52% | 12.64% |

Recent popularity produced matches for 186 shoppers with only 13 distinct products across all top tens. Jaccard reached 47 shoppers with matches while showing a much broader catalog. All three item models produced candidates for 94.26% of shoppers. Each paired 95% interval for NDCG change lies below zero. Even the strongest item approach recovered only 3.22% of targets at 500 before popularity fill. Check retrieval as well as ranking when comparing ALS and LightGCN.

These results are a validation screen. The later model comparisons are in the project README. Run `python phase2/summary.py results/phase2` to view all paired intervals. The recent baseline was rerun after optimizing filtering and all metrics matched.
