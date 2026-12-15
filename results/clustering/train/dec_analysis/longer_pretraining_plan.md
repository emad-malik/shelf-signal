# DEC: bounded longer-pretraining comparison

## Question and design

Does raising the autoencoder pretraining cap from 100 to **200 epochs**, with the existing early-stopping rule unchanged, alter reconstruction and improve stability of AEKM or DEC partitions? All six baseline autoencoders reached 100 epochs; that fact alone does not establish that training longer will help.

Repeat the exact six split / initialisation / minibatch-order conditions from `full_01`, with the same 115,051 train-window users, 20-PC features, 10% reconstruction holdout, architecture, optimiser, batch size, patience 10, 0.1% relative improvement rule, K-Means seed and `n_init=20`, and DEC seed and 100-update cap. Set the sole intended change to the **pretraining maximum** of 200 epochs. This is a fresh refit from the same seeds, not a continuation from the old best checkpoints; the old checkpoints do not contain the optimiser and random-generator state needed for exact resumption. Early stopping may end a run before 200.

The four fixed-split conditions form the same 2×2 initialisation/order design; two additional split conditions remain exploratory. Each encoder is evaluated at K=5 and K=10, before and after DEC refinement. Input PCs and scaling were fitted on all train-window users, including autoencoder holdouts, so reconstruction holdout is not an independent test set. Review activity is observed engagement, not purchases or proven preference; users are a retrospectively selected returning-reviewer sample.

## Execute

The code below is prepared but **has not been run or tested**. Use the same Python environment and `--threads 2` as `full_01`. From the project root, first run:

```powershell
py -3.12 scripts/dec_pretraining_experiment.py --run-id longer_smoke_01 --smoke --epochs 200 --threads 2
```

The smoke run uses only 2,000 users, two pretraining epochs and two DEC updates. It verifies wiring, not the full 200-epoch path, comparison or scientific results. If it completes, run:

```powershell
py -3.12 scripts/dec_pretraining_experiment.py --run-id longer_200_01 --epochs 200 --threads 2
```

The full job trains six autoencoders and refines twelve DEC models on CPU. The prior 100-epoch full experiment took about 28 minutes on its recorded machine; the new duration is uncertain and may be longer. Runs are saved exclusively under `results/clustering/train/dec_pretraining_experiment/<run-id>/`; existing IDs are refused. Use a new ID after a failed run. It leaves existing checkpoints, labels and shared comparison results untouched. No recommendation targets are read.

The 200-epoch full run requires the complete local `full_01` baseline and all six original baseline label parquet files. It checks baseline input hashes (reference training code, shared helpers, features, registry and feature settings), population, design, model settings, package versions and thread count; it stops on mismatch. This includes exact Python version. The script itself changed to permit this experiment and is tracked separately in each manifest. Compare baseline and new training histories through epoch 100 after completion; matching settings and seeds do not guarantee bit-identical computations across hardware or operating-system conditions.

The manifest records `running` and changes to `complete` only after all results are written. A mismatch during initial validation may leave an empty new directory without a manifest; other failures may leave partial output. A complete full run includes `runs.csv`, `one_factor_pairs.csv`, `budget_comparison.csv`, six training histories and checkpoints, six label files, twelve DEC diagnostic files and `manifest.json`. Check for the final `Complete:` message and manifest status. The comparison reads baseline label files after fitting, verifies user-index alignment, and reports ARI between matched 100- and 200-cap partitions; it refuses to declare completion if files are missing or alignment differs.

## Prespecified analysis

1. Confirm full population, matched condition definitions, input provenance and 100-epoch histories. Report each run's best epoch, whether early stopping occurred and reconstruction loss change on the **same** holdout between the 100- and 200-cap refits. Different split conditions have different holdouts; do not compare their absolute MSE as paired data.
2. Compare the same one-factor pairs at each budget separately for AEKM and DEC at each K. Report all paired ARIs and convergence flags, not only the best or an average. `budget_comparison.csv` reports within-condition partition change between budgets, which is distinct from stability **across** conditions.
3. Report both capped and converged refinement runs. In the 100-epoch baseline, two K=10 refinements failed the existing stop criterion; any paired comparison involving those is provisional. Longer pretraining does not change the DEC refinement budget.
4. Inspect category engagement and membership overlap only after checking partitions; the current script does not calculate profiles, common-space silhouettes or recommendation metrics. A stable grouping alone does not demonstrate business or recommendation value.

No single ARI cutoff defines success. A useful result would show that the relevant matched stability comparisons improve consistently without severe cluster imbalance and with DEC refinement converged, while also reporting costs and exceptions. If longer pretraining does not improve stability, preserve that negative result rather than tuning the budget repeatedly. Test recommendation usefulness separately against unrestricted CF and matched AEKM on identical validation users, with fallback and popularity-fill rates; do not select on the previously used test window.
