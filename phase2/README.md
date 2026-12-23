# Phase 2 · Full-history validation

## Run experiments A–D on the existing GPU checkout

Inside tmux, update the experimental branch and use the existing CUDA environment.

```bash
cd ~/shelf-phase2
git switch codex/recommendation-improvements
git pull --ff-only
source ~/aml-esp/.venv/bin/activate
python -m pip install "sentence-transformers>=3.4,<6" "lightgbm>=4,<5"
nvidia-smi
```

Choose a free card. For example, on GPU 1 run

```bash
bash phase2/gpu.sh 1 --suite
```

This runs the extended checks, loads the existing validation cache, and screens 26 configurations on the same 5,000 shoppers. MiniLM needs internet on its first use. The script looks for `meta_Electronics.jsonl` under the original raw directory, its `raw/meta_categories` or `meta_categories` subfolders, then the new cache. If missing, it downloads the full Electronics metadata from the same repository as step 01. To use another location, set `META_FILE` to the full JSONL path. Allow room for a multi-GB download. The launch records the metadata checksum. For a short systems check before the full run, prefix the command with `USERS_COUNT=256`. This still trains on the entire graph and encodes the entire catalog.

The final summary is printed and saved. To show the most recent run again use

```bash
run=$(ls -dt data/processed/phase2/runs/*/ | head -1)
cat "$run/summary.txt"
```

For a failed run, inspect `tail -50 "$run/run.log"` and `tail -50 "$run/check.log"`. Each completed model writes its JSON immediately. Reproduce a partial summary with `python phase2/summary.py "$run"`.

### Reading the results

* **A. Temporal ALS** compares plain ALS with 30, 60, 90, 180 and 365-day confidence half-lives. Each positive retains preference 1. Extra confidence is 20 times the decay weight measured at the training cutoff. Compare each paired NDCG change with plain ALS as well as recent popularity.
* **B. Personalized popularity** multiplies 60-day trend by one plus strength times the shopper's share of positive evidence for that product's category or brand. Compare full level-two and level-three paths and brand, uniform versus 90-day history weights, and strengths 1 and 4. Only known attributes enter each share. Unknown attributes keep the trend score. Brand comes from brand or details.Brand, never the store name. Check coverage before interpreting results. If coverage is zero the corresponding rows simply repeat the trend signal.
* **C. Text** compares TF-IDF, normalized MiniLM embeddings and recent popularity multiplied by one plus four times positive cosine similarity to the shopper's 90-day profile. Input text includes title, available brand, category path and up to 300 description characters. Catalog metadata may postdate training. Treat these results as exploratory.
* **D. Complementarity** measures all additional target matches outside recent's top 500. The union can have up to 1,000 items per pair. The fixed-budget comparison replaces up to 50 tail items from recent with the first unseen-in-list alternatives. It reports pairs gained and lost, and a paired change in mean shopper recall. An expanded union on its own does not establish a better 500-item list.
* **D. Ranking** combines recent, ALS, 90-day ALS, LightGCN, level-three temporal popularity at strength 4, TF-IDF and MiniLM. The source set is fixed in advance. Each source contributes at most 500 items before backfill. Reciprocal rank fusion sums 1/(60 + rank). Weighted fusion assigns half the weight to recent and divides the rest equally, after per-list min–max normalization. A constant native list receives 1. Missing entries receive 0. The pool summary counts positive pairs found by only one source.
* **D. LambdaRank** reorders weighted fusion's 500 items. It uses source rank contributions, normalized scores and log history size. Two alternating folds of the shuffled panel train on other shoppers' validation labels, using groups with both positive and unlabeled items. No shopper trains their own ranker. These are cross-fitted development estimates. Other methods use no validation labels for fitting. Preserve a fresh time window for final assessment. Paired intervals are descriptive, with no correction for multiple trials or refitting.

Shoppers with no positive history receive the exact recent fallback. Every list is checked for duplicates and prior reviews. Use `python phase2/check.py --suite` for the CPU integration test, including actual MiniLM and LightGBM. Local checks used synthetic brand examples and a limited real-data slice with titles and categories. The slice is for code verification only.

## Original baseline run

The first GPU run compares 64-dimensional implicit ALS and LightGCN to the same recent-popularity baseline. Results are for model development. The original test period has already been inspected, so reserve a separate evaluation before claiming generalization. The runner never loads test data.

## Start from the Ubuntu account

Use a separate clone to preserve the existing working tree, data and CUDA installation. The commands assume Python 3.11+ and the existing project environment. Check that your university allocation allows the selected card.

```bash
tmux new -s shelf2
```

Inside tmux, run the following once.

```bash
cd ~
git clone --single-branch --branch codex/recommendation-improvements https://github.com/emad-malik/shelf-signal.git shelf-phase2
cd ~/shelf-phase2
source ~/aml-esp/.venv/bin/activate
python -V
python -m pip install duckdb==1.5.5 numpy scipy scikit-learn
nvidia-smi
```

Choose a free GPU. For example, if card 1 is idle, run

```bash
bash phase2/gpu.sh 1
```

The wrapper pins one GPU, checks CUDA, runs the offline synthetic checks, builds the data cache if missing, then runs recent popularity, ALS and LightGCN. It saves each model's report immediately. Press Ctrl+B then D to detach. Reconnect with `tmux attach -t shelf2`. No need to clone again. To restart only LightGCN, run `bash phase2/gpu.sh 1 lightgcn` after checking card availability. Every launch creates a timestamped directory in `data/processed/phase2/runs/`. Read the summary or recover partial results with

```bash
cd ~/shelf-phase2
source ~/aml-esp/.venv/bin/activate
run=$(ls -dt data/processed/phase2/runs/*/ | head -1)
python phase2/summary.py "$run"
```

Keep raw data, models and logs local. Share the summary and model JSONs for analysis. No trained weights are saved in this screening round. If CUDA is unavailable, check the activated environment and driver before changing any packages. For memory pressure, retry ALS alone with `CUDA_VISIBLE_DEVICES=1 python phase2/run.py --models als --dim 32 --batch 8 --out data/processed/phase2/runs/als32`. The ranking batch size does not control full-graph training memory.

## Data and CPU baselines

Preparation looks for the original Electronics train and validation CSVs directly under `~/aml-esp/data/raw` or its `benchmark/5core/timestamp` subfolder. Set `RAW_DIR` to override the root. Missing or mismatched files are downloaded into the new cache from McAuley-Lab/Amazon-Reviews-2023. SHA-256 must match [Phase 1](../results/diagnostics/source.json). To rebuild manually or run without a GPU, use

```bash
python phase2/check.py
python phase2/prepare.py --raw ~/aml-esp/data/raw
python phase2/run.py --device cpu --models cosine bm25 jaccard --users 5000 --batch 16 --out data/processed/phase2/runs/items
python phase2/summary.py data/processed/phase2/runs/items
```

## How the experiment works

* All 13,096,427 earlier reviews establish seen products. All 10,548,000 ratings of at least four stars form the positive interaction graph. The last training timestamp must precede the first validation timestamp.
* Draw 5,000 shoppers without replacement from 446,746 validation shoppers with a positive target, including those with no history. The fixed seed is 42. Unlike Phase 1 these shoppers are drawn from the complete benchmark. Do not compare absolute scores across phases. Increasing `USERS_COUNT` extends the same shuffled panel.
* Rank against 329,445 training products, removing previously reviewed products regardless of rating. Retain future positives outside this catalog as misses. The in-catalog view also reports metrics after dropping those targets and any shoppers with none left. No sampled negatives are used in evaluation.
* Recent popularity sums positive reviews with a 60-day half-life. Cosine and Jaccard sum similarities to positive products in the history. BM25 uses a dot product of BM25-weighted item vectors, discounting prolific reviewers. ALS uses binary positive preferences, confidence 1 + 20 for positives and 1 elsewhere, regularization 0.1, five alternating updates and a final user solve. LightGCN uses two propagation layers, mean pooling including the initial embeddings and 50 Adam steps with sampled positive edges and uniformly drawn non-positive products. These are initial settings only.
* Empty profiles and short lists use recent popularity. Compare recall before and after fill to isolate retrieval. Latent models exclude products without positive edges from their own candidates. Top-500 ties use item ID order. The recent baseline breaks score ties by positive count first.
* **Recall@500** measures candidate retrieval. **NDCG@10** measures how early positives appear. The paired interval resamples the same shoppers 2,000 times against recent popularity. It excludes uncertainty from training seeds or tuning. Inspect zero, one, 2–5, 6–10 and 11+ prior review groups. Timings include host transfers and filtering during ranking. GPU peak is PyTorch allocated memory.
* The training median is six reviews and only 22.36% of training users have ten or more. Timestamp ties are rare. Defer SASRec until testing the value of order on longer histories.

## Additional experiments

For text, use the **full** original Electronics metadata JSONL. Set `META_FILE` if needed. Title and category metadata may have changed since the cutoff, so report these as exploratory. The semantic option downloads pretrained MiniLM weights on first use. Install its optional dependency in an environment compatible with the server's PyTorch. CPU TF-IDF requires no model download.

```bash
export META_FILE="$HOME/aml-esp/data/raw/raw/meta_categories/meta_Electronics.jsonl"
python phase2/run.py --device cpu --models tfidf --meta "$META_FILE" --out data/processed/phase2/runs/text
python -m pip install sentence-transformers
bash phase2/gpu.sh 1 semantic
```

After comparing standalone models, test reciprocal rank fusion with `--fuse` on the Python runner. It adds 1/(60 + rank) for each model's own top 500, including recent popularity once. Example for an idle GPU 1

```bash
CUDA_VISIBLE_DEVICES=1 python phase2/run.py --models als lightgcn --fuse --out data/processed/phase2/runs/fusion
```

Select configurations on validation. A high candidate recall with weak top-ten ranking warrants reranking experiments. Low retrieval suggests improving the candidate source first.
