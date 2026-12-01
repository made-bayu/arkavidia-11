# Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`)

Few-shot stateful cipher machine translation (**Accuracy@2** on query last word).  
**Latest Best Submission**: [`submissions/sub_14_r12_20261201_multifold_reranker_v5.csv`](submissions/sub_14_r12_20261201_multifold_reranker_v5.csv) — **Public LB = `0.79290`** (`ref 59206218`, Rank `#28 / 129`, **2-Fold CV `0.73951`**: `Fold 0 = 0.74637`, `Fold 1 = 0.73265`).  
**Prior LB**: [`submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv`](submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv) (`0.79148`), [`sub_11`](submissions/sub_11_r10_20261130_lgbm_reranker_v3.csv) (`0.46524`), [`sub_01`](submissions/sub_01_r01_20261130_transducer_baseline.csv) (`0.30141`).

- **100% Rule-Compliant**: **Zero LLMs**, **zero external data**. Combines a 5-fold from-scratch `38.71M`-param word-aligned CoT character Transformer (`p01_v2_aligned_cot`) with deterministic symbolic transducers (`r01, r02, r05, r08`) and a 100-feature LightGBM Binary+LambdaRank reranker (`r11`).

## Key Documentation & Reports

- **[Final Pipeline & LB `0.79148` Analysis](reports/final_pipeline_and_lb_analysis.md)** — Complete technical write-up: progression from `0.30141 -> 0.46524 -> 0.79148`, why word-aligned CoT solved seq2seq failure, 5-fold scaling, 100-feature reranker analysis, subgroup tables, and `Hamming=1` error autopsy.
- **[EDA & Day-0 Baseline Analysis](reports/eda_and_baseline_pipeline_report.md)** — Split anatomy, train-vs-test drift, causal determinism probes, and cipher rule taxonomy (`reports/figures/fig_01..fig_04.png`).
- **[RUNNING.md](RUNNING.md)** — Living project state, CV scorecard, and chronological run log.
- **[ARTIFACTS.md](ARTIFACTS.md)** — Artifact index and producer commands (`active` + `evidence`).
- **[submissions/LEDGER.md](submissions/LEDGER.md)** — Immutable submission & leaderboard ledger.

## Repository Layout & Excluded Binaries

- Excluded via `.gitignore` (GitHub `100 MB` file limit & competition data policy): raw competition files (`task-3-datavidia-11-0/*.csv`, `*.zip`), PyTorch `.pt` checkpoints (`~443 MB` each, SHA-256 hashes indexed in `ARTIFACTS.md` and `.meta.json` sidecars), `kaggle_datasets/`, `artifacts/{staging,scratch,archive}/`, and credentials.
- Re-download competition data:
  ```powershell
  kaggle competitions download -c task-3-datavidia-11-0 -p "task-3-datavidia-11-0"
  ```
- Reproduce final 5-fold fusion (`sub_12`) and reranked (`sub_13`) submissions from curated test beams & Fold-0 OOFs:
  ```powershell
  python scripts/fuse_p01_test_beams.py --folds 0 1 2 3 4 --run-id p01_v2_aligned_cot_5fold --sub-name sub_12_p01_v2_aligned_cot_5fold.csv
  python scripts/train_reranker_v3_f0.py --p01-test-beams artifacts/active/test_p01_v2_aligned_cot_5fold_beams.json --p01-test-tta 1.0 --run-id r11_20261201_lgbm_reranker_v4 --sub-prefix sub_13
  python scripts/verify_submission.py --sub sub_13_r11_20261201_lgbm_reranker_v4.csv --model none
  ```
