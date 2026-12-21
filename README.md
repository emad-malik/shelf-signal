# Electronics recommendations for shoppers with short histories

Emad Iqbal · SINES, NUST · Applied Machine Learning

A shopper who has reviewed only one product cannot meet a two-product overlap rule. We tested whether other shoppers' category and rating habits could help us choose what to show them. The [research notebook](notebooks/Recommendations.ipynb) walks through the evidence. The shopping demo keeps the technical comparisons out of the storefront.

[View the A1 poster](results/hybrid/Emad_Iqbal_Poster.pdf) · [Preview the story](results/hybrid/preview.png)

## Open the storefront

From the repository root, use Docker Desktop and open http://127.0.0.1:8040.

    docker build -t aml-signal .
    docker run --rm -p 127.0.0.1:8040:8000 aml-signal

Alternatively, use Python 3.12.

    python -m pip install -r demo/requirements.txt httpx
    python test_demo.py
    python -m uvicorn demo.app:app --port 8040

Choose a fictional shopper, open a product to see why it appeared, and bookmark it. Switch to Trending to compare what everyone likes. Saved items stay in this browser and are separate for each shopper. Switching shoppers changes the example, while bookmarking does not retrain the model.

FastAPI assembles ten picks per example from offline predictions. The checked-in fixture contains product labels and recommendation lists only. The examples illustrate distinct rankings across groups and history types, selected without using future hits. They are not a representative performance sample. The illustrations convey product categories and are not manufacturer photos. The storefront uses [Apple Design Skill](https://github.com/dickwu/apple-design-skill) tokens, system appearance, sidebar navigation on wide screens and bottom tabs on narrow screens. See the [token license](demo/AppleDesign-LICENSE.txt).

## How the experiments fit together

The [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) Electronics sample has 990,029 reviews from 115,051 people. We kept chronological training, validation and test splits with 676,272, 158,700 and 155,057 reviews. Four or five stars count as positive. Each top-ten list excludes reviewed items. We average over people with at least one future positive, including positives outside the history catalog. This 5-core sample represents established reviewers, even when little history is visible at a cutoff.

1. **Why the original restriction struggled.** Even the best HDBSCAN configuration in the [original comparison](results/recommendation/Electronics_28_main_table_train.csv) reverted to unrestricted collaborative filtering for 95.9% of validation reviewers. The original user model ranks up to 50 neighbors by cosine similarity times overlap divided by overlap plus five, requiring two shared items and an unseen positive.
2. **Replace the restriction.** Keep up to one neighbor pick, then mix global and within-group positive-review shares. Each review loses half its weight every 60 days from the latest historical event. Ties use all-time popularity and then item ID. Step 33 compared 27 combinations of groups, decay and neighbor slots. The first [validation](results/hybrid/train.json) and [test replay](results/hybrid/train_valid.json) preserve that K-means experiment. Keys encode group count, half-life and neighbor cap.
3. **Compare the five families.** In [Step 35](results/hybrid/validation_extensions.json), 16 seed-zero configurations of K-means, Gaussian mixtures, HDBSCAN, autoencoder plus K-means and deep embedded clustering (DEC) use the same training features. All use hard labels. Unassigned HDBSCAN reviewers use population trends. With no neighbor pick and equal weights, five-component diagonal GMM led validation at 0.013082 NDCG@10 versus 0.012980 for recent popularity.
4. **Tune the weight.** With up to one neighbor pick, compare 10%, 25%, 50%, 75% and 100% group weight for every configuration, plus a 0% control. All five validation folds selected DEC with ten groups and 25% weight. This is the fixed recipe used for the shopping demo.
5. **Adapt by history length.** Within each fold, choose one configuration and separate weights for 1–2, 3–5 and 6+ reviews on four fifths of validation reviewers. Score the remaining fifth. Repeat for every fifth. The pooled adaptive and fixed scores were 0.012645 and 0.012645 after rounding. Sparse recall was 2.217% versus 2.287%. Using all validation reviewers selected 25%, 25% and 50%. The rules coincide on short histories in the later replay. These folds check weight selection conditional on the earlier modeling choices. They are not independent time periods.

## What carried over to later reviews?

[Step 36](results/hybrid/replay.json) refitted the selected models on combined training and validation history. All methods rank ten products for the same 53,508 test reviewers. Sparse recall covers 4,251 reviewers with one or two prior reviews.

| Method | NDCG@10 | Sparse recall | Reviewers with a hit | Products |
|---|---:|---:|---:|---:|
| Recent popularity | 0.011173 | 1.495% | 1,719 | 17 |
| Recent + GMM | 0.010923 | 1.488% | 1,658 | 26 |
| Recent + one neighbor | 0.010217 | 1.500% | 1,703 | 4,753 |
| Same with fixed DEC | 0.010188 | 1.542% | 1,699 | 4,753 |
| Same with adaptive DEC | 0.010221 | 1.542% | 1,705 | 4,754 |
| Original user CF | 0.002482 | 0.380% | 463 | 38,915 |

Recent popularity ranked highest. Allowing one neighbor pick increased product reach from 17 to 4,753 while 16 fewer people had a hit. Adding fixed DEC to that same policy changed NDCG by -0.000029 (paired 95% interval -0.000184 to +0.000130). Sparse recall rose 0.042 percentage points (interval -0.025 to +0.113 points). Adaptive minus fixed NDCG was +0.000033 (interval -0.000026 to +0.000095). The evidence does not establish a reliable gain from segmentation or adaptation. A reasonable next experiment would test the simpler neighbor rule against trends in a new time period.

The replay is retrospective. Step 24 and the initial hybrid study already used this test period. The 2,000 paired user bootstrap samples describe uncertainty for these predictions, excluding model selection and refitting uncertainty. DEC reached 100 refinement updates without meeting its stopping criterion. Results use one seed per configuration. Of 121,548 positive test reviews, 45,350 covered products outside the historical catalog. Recommendations cannot recover these. Review prediction does not establish sales impact, and catalog reach does not measure diversity within one list.

## Reproduction

The notebook runs on saved results. For refitting, install requirements.txt and use its optional preparation cells to create both historical windows with Steps 1–2, 8–14, 17 and 19. Downloads require dataset access. From those prepared windows run the following in the repository root with Python 3.12. Steps 26 and 27 can be skipped when all training labels already exist.

    python scripts/26_user_clusters.py --history train --seeds 0
    python scripts/27_dec_clusters.py --history train --seeds 0 --threads 2
    python scripts/33_hybrid.py
    python scripts/35_segment_experiments.py
    python scripts/27_dec_clusters.py --history train_valid --ks 10 --threads 2
    python scripts/36_replay.py
    python scripts/34_poster.py
    python test_segments.py
    python test_demo.py

Step 35 checks that the four reference rankings reproduce Step 33 scores. Step 36 checks the validation selection before refitting GMM and loading DEC labels. If a different training environment changes the winner, review that guard before replaying. The original Step 28 comparison CSV is included for context. Step 33 creates a private local snapshot. Step 36 exports only the recommendation fixture to demo/picks.json. Rebuild the image after regeneration.
