# Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`)

Few-shot stateful cipher machine translation (**Accuracy@2** on query last word).  
**Best & Final Selected 100% Rule-Compliant Private LB Candidate (FAQ #1–#20)**: [`submissions/sub_19_r16_20261203_dual_enc_reranker.csv`](submissions/sub_19_r16_20261203_dual_enc_reranker.csv) (`ref 59306646`) — **Public LB = `0.39929`** (`+0.00922` over `sub_18`, `+0.05958` over `wind_legal.csv`), **3-Fold Nested CV (`n=91,800`) Acc@2 = `0.34565 ± 0.00607`** (`Acc@1 = 0.27261`, **`+0.00507` over `r15`**, `f0=0.33745, f2=0.35193, f3=0.34758`), fusing Iterative CMLM Mask-Predict (`enc_cmlm_v1` `f0,f2,f3`) + `enc_only_v1` (`5-fold`) + `115`-feature `#18` `lgb_50` reranker. Prior [`sub_18`](submissions/sub_18_r15_20261203_cmlm_reranker_3fold.csv) (`ref 59275464`) scored **`0.39007`**, [`sub_21`](submissions/sub_21_r16_5fold_cmlm_test.csv) (`5`-fold incl `f1@6.1k`) scored **`0.39361`**, and [`sub_17`](submissions/sub_17_r14_20261202_compliant_enc_reranker_5fold.csv) (`wind_legal.csv`) scored **`0.33971`**.  
**Zero-Feature-Engineering Pure CMLM Neural Backup**: [`submissions/sub_enc_cmlm_v1_3fold_wt.csv`](submissions/sub_enc_cmlm_v1_3fold_wt.csv) (`[0.96,1.03,1.01]`) — **3-Fold Solo OOF (`n=91,800`) Acc@2 = `0.32169 ± 0.00614`** (`Acc@1 = 0.25191`, `Beam16 = 0.51498`). Prior [`sub_enc_only_5fold_wt_v2.csv`](submissions/sub_enc_only_5fold_wt_v2.csv) **Public LB = `0.31843`** (`ref 59251883`).  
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
