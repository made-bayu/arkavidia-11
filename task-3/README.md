# Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`)

Few-shot stateful cipher machine translation (**Accuracy@2** on query last word).  
**Best 100% Rule-Compliant Private LB Candidate (FAQ #1–#20)**: [`submissions/sub_17_r14_20261202_compliant_enc_reranker_5fold.csv`](submissions/sub_17_r14_20261202_compliant_enc_reranker_5fold.csv) *(submitted as `wind_legal.csv`, `ref 59251737`)* — **Public LB = `0.33971`**, **5-Fold Nested CV (`n=153,000`) Acc@2 = `0.26592 ± 0.0209`** (`Acc@1 = 0.22106`; `f0=0.23621, f1=0.25049, f2=0.28402, f3=0.29304, f4=0.26585`), trained over pure bidirectional Encoder-Only (`enc_only_v1`, `25.87M`, `is_causal=False`) with `[0.80,0.88,1.25,1.35,1.00]` weights. Prior 3-fold [`sub_16`](submissions/sub_16_r13_20261202_compliant_enc_reranker.csv) **Public LB = `0.33475`** (`ref 59243196`).  
**Zero-Feature-Engineering Pure Encoder Backup**: [`submissions/sub_enc_only_5fold_wt_v2.csv`](submissions/sub_enc_only_5fold_wt_v2.csv) (`[0.80,0.88,1.25,1.35,1.00]`, **Public LB = `0.31843`**, `ref 59251883`) & [`submissions/sub_15_enc_only_v1_5fold.csv`](submissions/sub_15_enc_only_v1_5fold.csv) — **5-Fold Solo OOF (`n=153,000`) Acc@2 = `0.23161`** (`Acc@1 = 0.18485`, `f2 Beam16 = 0.39078`, `f4 Beam16 = 0.34817`).  
**Historical Non-Compliant Public LB Reference (Retired under Day-2 FAQ #4/#11)**: [`submissions/sub_14_r12_20261201_multifold_reranker_v5.csv`](submissions/sub_14_r12_20261201_multifold_reranker_v5.csv) — Public LB `0.79290` (`ref 59206218`, Rank `#28 / 129`) & [`sub_13`](submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv) (`0.79148`).

- **FAQ #1–#20 Compliance**: Following Day-2 organizer clarifications banning decoder-containing architectures (FAQ #11) and handcrafted operation-search generators (FAQ #4), the final Private LB pipeline uses strictly a **pure bidirectional encoder (`is_causal=False`, zero decoder, trained solely on `train.csv`)**, A* slot decoding + TTA support shuffling, and an optional `#18` tabular GBDT reranker over those 8 neural beams. Zero TTT, zero test training, zero synthetic/permuted data, zero kNN retrieval.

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
- Reproduce the **100% FAQ #1–#20 compliant** Private LB pipeline (`sub_enc_only_5fold_wt.csv` & `sub_16_r13_20261202_compliant_enc_reranker.csv`) from saved 5-fold Encoder-Only (`enc_only_v1`) beams:
  ```powershell
  python scripts/train_compliant_reranker.py --folds 0 1 2 3 4 --oof-tta 1.0 --test-tta 5.0
  python scripts/verify_submission.py --sub sub_16_r13_20261202_compliant_enc_reranker.csv --model none
  python scripts/verify_submission.py --sub sub_enc_only_5fold_wt.csv --model none
  ```
- Historical (`sub_12`/`sub_13`, retired under Day-2 FAQ #4/#11):
  ```powershell
  python scripts/fuse_p01_test_beams.py --folds 0 1 2 3 4 --run-id p01_v2_aligned_cot_5fold --sub-name sub_12_p01_v2_aligned_cot_5fold.csv
  python scripts/train_reranker_v3_f0.py --p01-test-beams artifacts/active/test_p01_v2_aligned_cot_5fold_beams.json --p01-test-tta 1.0 --run-id r11_20261201_lgbm_reranker_v4 --sub-prefix sub_13
  ```
