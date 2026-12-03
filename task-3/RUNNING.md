# RUNNING.md — Arkavidia 11 Task 3 (`task-3-datavidia-11-0`)

**Competition**: Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`) — Few-shot stateful cipher machine translation  
**Metric**: **Accuracy@2** on the last word of each query sentence (exact string match, case-sensitive, leading/trailing spaces stripped, empty predictions counted wrong)  
**Deadline**: ~3 days from 2026-11-30  
**Compliance Rules**: **No LLMs**, **no external data**; non-LLM pretrained models and models trained from scratch solely on competition data are allowed.  
**Current Best Rule-Compliant Model (FAQ #1–#20 Final Private LB Selection)**: **`enc_cmlm_v1` (`f0,f2,f3`, `25.87M`, `is_causal=False`, `refine_steps=3`) + `enc_only_v1` (`5-fold` test) + `r16_20261203_dual_enc_reranker`** (`lgb_50` over `115` `#18` dual-encoder & length-agnostic support-alignment features, `n=91,800`) — **3-Fold Nested CV (`n=91,800`) Acc@2 = `0.34565 ± 0.00607`** (`Acc@1 = 0.27261`, **`+0.00507` over `r15` `0.34058`** and **`+0.02396` over solo CMLM `0.32169`**; `f0=0.33745, f2=0.35193, f3=0.34758`), **Public LB = `0.39929`** (`ref 59306646`, **`+0.00922` over `sub_18`**, **`+0.05958` over `wind_legal.csv`**).
**Pure Neural CMLM Baseline (Zero Reranker)**: **`enc_cmlm_v1` (`f0,f2,f3`, `refine_steps=3`)** — **3-Fold OOF (`n=91,800`) Acc@2 = `0.32169 ± 0.00614`** (`Acc@1 = 0.25191`; `f0 = 0.31343 (Beam16=0.50029)`, `f2 = 0.32814 (Beam16=0.53222)`, `f3 = 0.32350 (Beam16=0.51242)`).
**Compliant Submissions**:
- **Final Selected Best Compliant Public LB (`0.39929`) & CV (`0.34565 ± 0.00607`)**: `submissions/sub_19_r16_20261203_dual_enc_reranker.csv` (`ref 59306646`, `4,700 × 3`, **`+0.00922` LB over `sub_18`**, `ALL CHECKS PASSED`)
- **5-Fold CMLM `f0..f4` (incl. `f1@6.1k`) + `r16` (`0.39361`)**: `submissions/sub_21_r16_5fold_cmlm_test.csv` (`ref 59311191`, `4,700 × 3`, `ALL CHECKS PASSED`)
- **Submitted Compliant `r15` Public LB (`0.39007`) & CV (`0.34058 ± 0.00585`)**: `submissions/sub_18_r15_20261203_cmlm_reranker_3fold.csv` (`ref 59275464`, `4,700 × 3`, **`+0.05036` LB over `wind_legal.csv`**, `ALL CHECKS PASSED`)
- **Pure Neural CMLM Backup (Zero PP, CV `0.32169`)**: `submissions/sub_enc_cmlm_v1_3fold_wt.csv` (`[0.96,1.03,1.01]`, `4,700 × 3`, `ALL CHECKS PASSED`)
- **Submitted Compliant Public LB (`0.33971`)**: `submissions/sub_17_r14_20261202_compliant_enc_reranker_5fold.csv` *(uploaded as `wind_legal.csv`, `ref 59251737`, `Acc@2 = 0.26592 ± 0.0209`, `+0.02128` LB over pure `enc_only_v1`, `ALL CHECKS PASSED`)*
- **Prior Compliant Public LB (`0.33475`)**: `submissions/sub_16_r13_20261202_compliant_enc_reranker.csv` (`Acc@2 = 0.25918`, `4,700 × 3`, `ALL CHECKS PASSED`, submitted `ref 59243196`)
- **Pure Encoder Weighted v2 Public LB (`0.31843`)**: `submissions/sub_enc_only_5fold_wt_v2.csv` (`[0.80,0.88,1.25,1.35,1.00]`, `ref 59251883`, `ALL CHECKS PASSED`)
- **Pure Encoder Weighted Backup**: `submissions/sub_enc_only_5fold_wt.csv` (`[0.90,0.90,0.95,1.35,0.95]`, `ALL CHECKS PASSED`)
- **Pure Encoder Equal Backup**: `submissions/sub_15_enc_only_v1_5fold.csv` (equal-weight 5-fold, `ALL CHECKS PASSED`)
**Historical Non-Compliant Public LB Reference (Retired under Day-2 FAQ #4/#11)**: `submissions/sub_14_r12_20261201_multifold_reranker_v5.csv` (Public LB **`0.79290`**, `ref 59206218`, Rank `#28 / 129`; `p01_v2` causal decoder banned by #11, `r01..r08` heuristic search banned by #4 — keep unselected for Private LB).
**GPU Provisioning & Quota Policy (Mandatory Before Any GPU Run)**: Every Kaggle/Colab GPU plan must explicitly quote **(a)** per-job training hours, **(b)** per-job eval/inference hours (`OOF` + `test`), **(c)** **cumulative GPU quota hours** summed across all planned folds/jobs (separate from parallel wall-clock), and **(d)** remaining multi-task budget across active Task 3 (deadline `2026-12-03`) and upcoming Task 4 (`+3` days).
**Active CMLM Mask-Predict 3-Fold GPU Plan (`enc_cmlm_v1`, `f3 + f0 + f2`)**:
- Per fold (`NvidiaTeslaT4x2`, warm-started from `enc_only_v1`): `~1.6–2.8h` train (`10k` steps, cap `2.8h`) + `~0.7–0.8h` (`~45m`) eval (`Test TTA=5` + `Full OOF TTA=2`, `beam=16`, `refine_steps=3`) = **`~2.3–3.6h` GPU quota/fold**.
- **3-Fold Total (`f3 + f0 + f2`)**: **`~7.0–10.5h` cumulative Kaggle GPU quota** (`~5.0–7.0h` wall-clock), preserving ~`20h` of weekly quota for Task 3 reserve + upcoming Task 4 (`k_f1`, `k_f4` optional only if budget allows).

---

## 1. Data Contract & Split Structure

- **Raw files (read-only)** under `task-3-datavidia-11-0/`:
  - `train.csv`: `397,800` rows (`task_id`, `row_id`, `input`, `output`), `30,600` unique `TR*` machines × `13` rows each (`row_idx 0..12`).
    - `row_idx 0..7` (8 rows/task): long support-like sentences (5–8 words; mean 7.45 words; 0% 1-word).
    - `row_idx 8..12` (5 rows/task): shorter query-like sentences (1–7 words; mean ~3.71 words; ~20.9% 1-word). Query last words never appear in `row_idx 0..7` (0/10,000 checked; also disjoint across `row_idx 8..12` within a task in 3,000/3,000 tasks), and raw identity match (`in_last == out_last`) is 0.0%.
  - `test.csv`: `9,800` rows (`task_id`, `row_id`, `role`, `input`, `output`), `1,000` unique machines:
    - **850 unseen `T*` machines**: `6` `support` rows (5–8 words) + `5` `query` rows (1–7 words) = `4,250` queries (`90.43%` of LB).
    - **150 seen `TR*` machines** (all 150 present in `train.csv` with 13 labeled rows): `0` `support` rows in `test.csv` + `3` `query` rows (1–7 words) = `450` queries (`9.57%` of LB).
    - **Zero support-word overlap**: Query last word appears in that machine's support set `0 / 4,250` (`T*`) and `0 / 450` (`TR*`) times.
  - `sample_submission.csv`: `4,700` rows (`row_id`, `pred_1`, `pred_2`), exact 1-to-1 `row_id` set and order match with `test.csv[role == 'query']`.
- **Vocabulary & determinacy**:
  - Input charset: 19 lowercase letters (`abdeghiklmnoprstuwy`) + space.
  - Output charset: 26 lowercase letters (`a-z`) + space.
  - Closed word vocabulary: **300** unique input words, 100% shared between train and test; 100% word-count preservation (`len(in.split()) == len(out.split())` on all 397,800 train rows).
  - Input character coverage of query last words in 6 support rows: **99.95%** (`0.99953` on 3k tasks).

---

## 2. Key EDA Findings (`artifacts/evidence/eda_summary_v1.json`)

- **Left-to-right causal determinism**: Identical sentence prefixes (`w_0..w_k`) produce identical output (`1,170 / 1,170 = 1.0000`), and position-0 words are 100% deterministic (`1,157 / 1,157 = 1.0000`).
- **Context-dependence**: Only **0.4%** of tasks are pure word-invariant (`word_any_pos` consistency = `0.3450`). Conditioning on exact `(word, pos)` raises consistency to `0.5205` (making `28.7%` of tasks invariant). When the same word produces multiple outputs within a task, disambiguation match rates are `pos` = `0.3949`, `prev_last_char` = `0.2919`, `pos % 4` = `0.2918`, `pos % 3` = `0.2780`, `prev_vowel_count % 4` = `0.2452`.
- **Train vs Test `T*` Support Drift**:
  - Same-length word rate (`len(out) == len(in)`): **51.74%** in train (`0..7`, 30,600 tasks) vs **47.08%** in test `T*` support (850 tasks).
  - Length delta `+2`: `27.42%` train vs `29.16%` test `T*`; `+1`: `9.14%` vs `9.53%`; `+3`: `6.23%` vs `7.05%`.
  - Structural cipher signatures (train vs test `T*`):
    - `high_rotate_sim`: `33.73%` vs `40.00%`
    - `high_reverse_sim`: `15.38%` vs `16.71%`
    - `always_len_eq`: `18.32%` vs `15.88%`
    - `first_prefix_copy_suffix`: `10.81%` vs `11.65%`
    - `vowel_char_suffix`: `8.88%` vs `9.18%`
    - `has_reduplication`: `7.38%` vs `8.47%`
    - `first_char_const_suffix`: `7.31%` vs `8.00%`
    - `all_palindrome` (`2n-1` length): `0.00%` (`0/30,600`) in train vs `0.35%` (`3/850`) in test `T*` (note individual palindromic words occur in `2.42%` of train tasks).
  - Consonant/vowel class preservation on same-length pairs: **78.26%** (train) / **75.56%** (test `T*`).
- Executed EDA notebook: `notebooks/01_eda.ipynb`, figures in `reports/figures/fig_01_*.png` .. `fig_04_*.png`.

---

## 3. Canonical CV Protocol (`artifacts/evidence/folds_task_strat5_seed42.csv`)

- **Scheme**: 5-fold `StratifiedKFold(shuffle=True, random_state=42)` grouped strictly by `task_id` (`6,120` tasks/fold; `29–31` test `TR*` tasks/fold), stratified by `row_idx 0..7` structural properties (`is_in_test_tr`, `always_len_eq`, `dominant_len_delta_bucket`).
- **Primary OOF Benchmark (`T*`-style, 100% of tasks = 153,000 queries)**: Give model ONLY `row_idx 0..5` (6 support sentences) and predict last word of `row_idx 8..12` (5 queries). Matches the unseen `T*` test setup (`90.43%` of LB).
- **Secondary Diagnostic (`TR*`-style, deterministic 1,000 tasks/fold = 5,000 queries incl. all 150 test `TR*` tasks)**: Give model `row_idx 0..11` (12 support sentences) and predict `row_idx 12`. Approximates `TR*` (`9.57%` of LB).

---

## 4. Model Results (5-Fold OOF)

| Run ID | Model | T\* Acc@1 | T\* Acc@2 (mean ± std) | TR\* Acc@2 (mean ± std, n=5k) |
|---|---|---|---|---|
| `ref0` | Identity Copy (`last_word`) | 0.00000 | 0.00000 ± 0.00000 | 0.00000 |
| `r00_20261130_unigram_char_ref` | `UnigramCharReference` | 0.05914 ± 0.00157 | 0.09944 ± 0.00246 | 0.11780 ± 0.00719 |
| `r01_20261130_transducer_baseline` | `PerTaskTransducerBaseline` | 0.20607 ± 0.00222 | 0.27334 ± 0.00326 | 0.30460 ± 0.01001 |
| `r02_20261130_transducer_v2` | `PerTaskTransducerV2` | `0.25641 ± 0.00353` | `0.33384 ± 0.00367` | `0.37380 ± 0.00564` |
| **`r08_20261130_transducer_v3`** | **`PerTaskTransducerV3`** | **`0.29473 ± 0.00353`** | **`0.37671 ± 0.00302`** | **`0.41220 ± 0.00685`** |

### Subgroup Breakdown (`r08_20261130_transducer_v3`, T\*-style n=153,000)
- `wc == 1` (`n=31,924`): Acc@1 = `0.29150`, **Acc@2 = `0.37417`**
- `wc >= 2` (`n=121,076`): Acc@1 = `0.29558`, **Acc@2 = `0.37737`**
- `always_len_eq` (`n=28,035`): Acc@1 = `0.27737`, **Acc@2 = `0.37842`**
- `len_changing` (`n=124,965`): Acc@1 = `0.29863`, **Acc@2 = `0.37632`**

### Subgroup Breakdown (`r02_20261130_transducer_v2`, T\*-style n=153,000)
- `wc == 1` (`n=31,924`): Acc@1 = `0.25714`, **Acc@2 = `0.33364`**
- `wc >= 2` (`n=121,076`): Acc@1 = `0.25622`, **Acc@2 = `0.33390`**
- `always_len_eq` (`n=28,035`): Acc@1 = `0.24698`, **Acc@2 = `0.34607`**
- `len_changing` (`n=124,965`): Acc@1 = `0.25853`, **Acc@2 = `0.33110`** (up from `0.26241` in `r01`!)

### Subgroup Breakdown (`r01_20261130_transducer_baseline`, T\*-style n=153,000)
- `wc == 1` (`n=31,924`): Acc@1 = `0.20599`, **Acc@2 = `0.27202`**
- `wc >= 2` (`n=121,076`): Acc@1 = `0.20609`, **Acc@2 = `0.27369`**
- `always_len_eq` (`n=28,035`): Acc@1 = `0.22732`, **Acc@2 = `0.32206`**
- `len_changing` (`n=124,965`): Acc@1 = `0.20130`, **Acc@2 = `0.26241`**

---

## 5. What Worked, What Didn't, & Error Analysis

- **What worked**:
  - Detecting outer structural wrappers (`palindrome_2n_1`, `vowel_char_suffix`, `first_char_const_suffix`, `first_prefix_copy_suffix`, `fixed_suffix/prefix`, `circumfix`) + inner core permutations (`identity`, `reverse`, `rot_l1..3`, `rot_r1..2`) via leave-one-sentence-out (LOSO) scoring boosted OOF Acc@2 from **0.09944 (`r00`) -> 0.27334 (`r01`)** (+17.4 pp).
  - Combining beam candidates across top-1 and competitive runner-up structural hypotheses lifted `r01` from Acc@1 `0.20607` -> Acc@2 `0.27334` (+6.73 pp).
  - Zero-allocation sparse argmax + persistent `ProcessPoolExecutor` cut CPU 5-fold runtime from ~83 min projected to ~11.4 min (`681s` for `r01`).
- **What didn't / failure modes (Fold 0 diagnostics, `n=30,600`, `22,137` misses)**:
  - `r01` gets the **exact output word length right 75.88%** of the time (`66.72%` on misses).
  - **Edit-distance headroom**: `ed = 1` accounts for `7,269` queries (`23.75%` of all queries) and `ed = 2` for `5,717` (`18.68%`), meaning **42.43% of all queries are within 1–2 characters** (`70.09%` within `ed <= 2`).
  - **Structural blind spots (Fold 0 Acc@2)**: `has_reduplication` (`0.0230`, `n=461` tasks), `high_rotate_sim` (`0.1530`, `n=2,108` tasks — variable syllable-pivot rotations), `mixed` length-delta (`0.1561` vs `+2` `0.3465` and `0` `0.2992`), and `+3+` (`0.0000`).
- **`r02_20261130_transducer_v2` Fold 0 gains vs `r01`** (`n=30,600`):
  - `has_reduplication`: `0.0230 -> 0.4195` (**+39.65 pp**)
  - `+3+` length delta: `0.0000 -> 0.3480` (**+34.80 pp**)
  - `high_rotate_sim`: `0.1530 -> 0.3033` (**+15.03 pp**)
  - `mixed` length delta: `0.1561 -> 0.2807` (**+12.46 pp**)
  - `+2` length delta: `0.3465 -> 0.4123` (**+6.58 pp**)
  - `0` length delta: `0.2992 -> 0.3242` (**+2.50 pp**)
- **Public LB (`0.30141`, 30% split) vs OOF CV (`~0.2763` LB-weighted / `~0.2748` bucket-reweighted)**:
  - `+0.025–0.027` gap is **`+1.41–1.50 sigma`** under task-clustered 30%-split variance (Fold 0 task-level Acc@2 `std = 0.30792` -> `SE = 0.01778` over ~300 tasks), aided slightly by longer test support sentences (`64.24%` vs `61.44%` 8-word rows) and `3/850` `palindrome_2n_1` tasks. Expect potential mean reversion toward `~0.275–0.285` on the 70% private split; **CV decides, not public LB**.
- **Submission Verification (`scripts/verify_submission.py`)**:
  - `sub_01_r01_20261130_transducer_baseline.csv`: `(4700, 3)`, exact `row_id` alignment, 0 NaNs/empties, `pred_1 != pred_2` rate = `1.0000`, `pred_1 == raw_last_word` rate = `0.0457`, standalone `.joblib` reload reproduced `200 / 200` test queries bit-for-bit.

---

## 6. Next Steps (GPU Phase Ready)

1. **Kaggle `NvidiaTeslaT4x2` From-Scratch In-Context Character Seq2Seq Transformer (`r02`)**:
   - Strictly compliant with competition rules (**no LLMs, no external data**): train a compact custom character-level encoder-decoder (or causal Transformer / RNN-attention) **from scratch solely on `train.csv`** using `KAGGLE_CLI_METHOD.md` (`kaggle kernels push --accelerator NvidiaTeslaT4x2`). Takes 6–12 supports + query prefix -> decodes target last word char-by-char with top-2 beam search. (Non-LLM pretrained character seq2seq like ByT5-small is also allowed as a secondary option, though from-scratch char vocab of ~32 tokens avoids BPE/natural-language priors on synthetic words.)
   - Local CPU PyTorch is CPU-only (`2.14.1+cpu`), so heavy neural training goes straight to Kaggle T4x2 kernels.
2. **Additional symbolic rules + `r01` × `r02` Top-2 Ensemble**:
   - Add internal vowel-insertion/reduplication/character-level state rules (e.g., cumulative char index, previous output char) to symbolic transducer, and pair neural beam #1 with symbolic beam #1 (or log-prob reranking) for `pred_1, pred_2`.

---

## 7. Dated Log

- **2026-11-30**: Bootstrapped project skeleton, copied `KAGGLE_CLI_METHOD.md`, created canonical 5-fold CV (`folds_task_strat5_seed42.csv`), completed full EDA (`eda_summary_v1.json`, 4 figures, executed `notebooks/01_eda.ipynb`), ran 5-fold CV for `ref0` (`0.00000`), `r00` (`0.09944`), and `r01` (`0.27334`), verified `sub_01_r01_20261130_transducer_baseline.csv` standalone reload (`200/200`), generated PDF + Markdown reports, and logged Public LB **`0.30141`** (`30%` split) analysis in `reports/eda_and_baseline_pipeline_report.md`.
- **2026-11-30 (Upgrade + Kaggle T4x2 Launch)**:
  - Implemented `r02_20261130_transducer_v2` (`scripts/transducer_v2.py` — composable closed-syllable reduplication + syllable-pivot core rotations). Head-to-head on 1,000 Fold 0 tasks (`n=5,000` queries): **`0.3374` Acc@2** (`Acc@1=0.2550`) vs `r01`'s `0.2714` (`+0.0660` Acc@2).
  - Uploaded canonical folds dataset `bayudiatmika/ark3-folds-seed42` and launched `r03_20261130_ic_encdec_f0` on Kaggle `NvidiaTeslaT4x2` Slot #1 (manually cancelled by user after 62 min at step 3750, `loss=1.88`, as `r04` dominated it).
  - Built, smoke-tested, and launched **from-scratch** ~25.4M-param Shared-Support `MultiQueryCipherTransformer` (`r04_20261130_ic_multiquery_f0`) on Kaggle `NvidiaTeslaT4x2` Slot #2 (`bayudiatmika/ark3-r04-ic-multiquery-f0`, status `RUNNING`; reached `Acc@2=0.08980` at step 3000, `loss=1.484` at step 3800).
  - `r05_20261130_r02_refiner_f0` finished on Kaggle T4×2 (`COMPLETE`, `9180s`): **Fold 0 T\*-style Acc@1 = `0.25873`, Acc@2 = `0.33768`** (beating `r02`'s `0.33471`), solving `1,461` (`4.78%`) Fold 0 queries missed by both `r01` and `r02`.
  - `r04_20261130_ic_multiquery_f0` finished on Kaggle T4×2 (`COMPLETE`, `14058s`, step `15000`): **Fold 0 T\*-style Acc@2 = `0.21294`** (`TR* = 0.22200`), uniquely solving `1,283` (`4.19%`) Fold 0 queries missed by `r01`, `r02`, and `r05` (`4-model oracle union = 0.42931`).
  - `r06_20261130_hybrid_ensemble` (`best_heavy` 4-model blend `r05+r02+r01+r04`) achieved **Fold 0 Acc@1 = `0.27219`, Acc@2 = `0.35905`**.
  - `r07_20261130_lgbm_reranker` (strict 5-fold nested-CV LightGBM over all 8 candidate guesses + support stats + MBR char similarity) jumped to **Fold 0 Acc@1 = `0.29389`, Acc@2 = `0.37314`** (`+0.09657` over `r01`), verified as `sub_07_r07_20261130_lgbm_reranker.csv`.
  - Completed full 5-fold CV for `r02_20261130_transducer_v2` in `527.9s`: **T\*-style Acc@2 = `0.33384 ± 0.00367`** (`+0.06050` over `r01`), **TR\*-style Acc@2 = `0.37380 ± 0.00564`** (`+0.06920`), verified `sub_02_r02_20261130_transducer_v2.csv` (`200/200` standalone reload match).
  - Uploaded `r04` step-15,000 checkpoint (`bayudiatmika/ark3-r04-ckpt-f0`, 97 MB, `ready`), smoke-tested (`exit 0`, plus standalone `state_dict` load verified: `step=15000`, `val_acc2_fast=0.2108`, `25,436,578` params), and pushed `r04b_20261130_ic_multiquery_resume_f0` (`bayudiatmika/ark3-r04b-ic-multiquery-resume-f0`, up to `18,000` resume steps, `lr=3e-4 -> 2e-5`, `max_hours=3.2`) to Kaggle `NvidiaTeslaT4x2` (`KernelWorkerStatus.RUNNING`). Waiting 3 hours without polling per user request.
  - Completed full 5-fold CPU CV for `r08_20261130_transducer_v3` (`PerTaskTransducerV3` — adding `first_cons_const_suffix`, vowel-sequence `rev_vowels`/`rot_vow_l1`/`rot_vow_r1`/`rev_cons`, `vowel_ord` & `char_pos` inner modes, `edge_after`, task Caesar-shift/vowel-collapse prior, and rolling prefix Caesar-shift states) in `1484.9s`: **T\*-style Acc@2 = `0.37671 ± 0.00302`** (`Acc@1 = 0.29473`, Fold 0 `0.37814`, `+0.04287` over `r02`), **TR\*-style Acc@2 = `0.41220 ± 0.00685`** (`+0.03840`), verified `sub_09_r08_20261130_transducer_v3.csv` (`200/200` standalone `.joblib` reload). Fold 0 5-model Oracle Union jumped to **`0.46327`** (`14,176/30,600`, `r08` adding `1,039` unique solved queries, `r04` adding `1,074` unique).
  - Ran `r09_20261130_lgbm_reranker_v2` (54-feature Binary + LambdaRank 50/50 blend over `r01+r02+r04+r05+r08`): **Fold 0 Nested T\*-style Acc@1 = `0.31922`, Acc@2 = `0.39889`** (`+0.02075` over `r08`, `+0.02575` over `r07`). Saved `sub_10_r09_20261130_lgbm_reranker_v2.csv`.
  - `r04b_20261130_ic_multiquery_resume_f0` finished on Kaggle T4×2 (`COMPLETE`, `14534.94s`, effective best step `28,500`, fast val `0.21900`): **Fold 0 T\*-style Acc@1 = `0.16013`, Acc@2 = `0.22402`** (`+0.01108` over `r04`), **TR\*-style Acc@2 = `0.23700`** (`+0.01500`). Keeping both `r04` + `r04b` lifted the 6-model Fold 0 Oracle Union from `0.46327` -> **`0.47624`** (`+397` queries).
  - Ran `r10_20261130_lgbm_reranker_v3` (`r01+r02+r04+r04b+r05+r08`, 58 features, 186,013 candidates): **Fold 0 Nested T\*-style Acc@1 = `0.32007`, Acc@2 = `0.40183`** (`+0.00294` over `r09`, `+0.02369` over `r08`, `+0.12526` over `r01` Fold 0). Verified `sub_11_r10_20261130_lgbm_reranker_v3.csv` -> **Submitted Public LB (`30%` split) = `0.46524`** (`+0.16383` over `sub_01`'s `0.30141`).
  - Probed `r11` FSM partitioning (`w_vow_start`, `pos_mod`, `shwy`) on 1k Fold 0 tasks (`0.38320` gated vs `0.38280` `r08`). Staged non-LLM pretrained backup dataset `bayudiatmika/ark3-byt5-small`, passed `--smoke` (`exit 0`), and pushed 30-min full-sentence Fold 0 backup pilot `bayudiatmika/ark3-p03-byt5-small-f0` (`KernelWorkerStatus.QUEUED` -> Kaggle `NvidiaTeslaT4x2`).
  - Ran `p03_byt5_small_f0` Fold 0 30-min pilot on Colab `Tesla T4` (`batch_size=4`, `grad_accum=8`, `FP32` + grad checkpointing, `1818s` train + `455.5s` beam eval, `2385s` total): reached **79 optimizer steps** (`loss 4.2494 -> 1.9870`, fast val `n=250`: `0.00000 -> 0.00400 -> 0.02800`), **Pilot `n=2,000` (`400` Fold-0 tasks) Acc@1 = `0.02100`, Acc@2 = `0.02500`** (`50/2000` vs `r08=0.39700`, `r10=0.41400`). Kaggle `T4 x2` run (`bayudiatmika/ark3-p03-byt5-small-f0`) later completed (`2454.5s`, **149 steps**, `loss 4.1976 -> 1.6124`, **Pilot `n=2,000` Acc@1 = `0.04100`, Acc@2 = `0.05200`** (`104/2000`)). Did NOT scale `ByT5` (too slow in FP32 on T4).
  - Built, smoke-tested (`exit 0`, KV-cache left-pad unit test `max_diff=3.87e-07`), and launched **100% compliant from-scratch** `p01_aligned_cot` (`scripts/train_p01_aligned_cot.py`, `14.26M` params `FP16` RMSNorm+RoPE+SwiGLU+SDPA, word-aligned interleaved supports `<Wk> wk <EQ> ok`, all-word CoT supervision, `word_idx`/`char_idx`/`cum_in_chars` coords) on Colab `Tesla T4` (`--max-hours 0.50`, `2,639` steps, `1,945.8s` total): fast-val `n=300` reached `0.13667 @ 5m` -> `0.36667 @ 15m` -> `0.43000 @ 20m` -> `0.45667 @ 25m` -> `0.50333 @ 30m (step 2639)`; **Final `pilot_2k` (`n=2,000`, `beam=4`): `Acc@1 = 0.36850`, `Acc@2 = 0.48900`** (`978/2,000` vs `r08=0.39700`, `r10=0.41400`). **`p01 + r08` 2-model Oracle Union on `pilot_2k` = `0.56000`** (`1,120/2,000`; `p01_only = +326`, `r08_only = +142`). Naive last-3-block TTT quick check (`6` steps on 6 supports, `n=300`, `86.6s`): `0.51000` vs `0.52667` baseline (overfit supports).
  - Upgraded to `p01_v2_aligned_cot` (`scripts/train_p01_v2_aligned_cot.py`, `38.71M` params, `d=512, n_layers=12, n_heads=8, d_ff=1408`, adding `in_wlen` + `rev_cidx` coords, multi-GPU DDP, `sm_75` native `float16` SDPA guard, TTA-3 support permutation fusion, full OOF/beam/`test.csv` export): passed local `--smoke` (`max_diff=2.38e-07`, `exit 0`). Ran `Fold 2` on Colab `Tesla T4` (`21:20–23:35+ WIB` until ~5h Colab session disconnected at ~23:45 WIB): fast-val (`n=350`) climbed `0.15143 @ 15m (step 1084)` -> `0.26000 @ 30m (step 2058)` -> `0.33429 @ 45m (step 3047)` -> `0.39143 @ 60m (step 4036)` -> `0.41143 @ 75m (step 5022)` -> `0.45714 @ 90m (step 6015)` -> `0.48286 @ 105m (step 6997)` -> **`0.51429 @ 120m (step 8019, Acc@1=0.39143)`**, `loss=0.5078 @ step 8650`. Pushed `bayudiatmika/ark3-p01-code` (`ready`) + Kaggle `NvidiaTeslaT4x2` `DDP` runs `bayudiatmika/ark3-p01-v2-aligned-cot-f0` and `-f1` (`QUEUED` at `23:53 WIB`).
- **2026-12-01 (`p01_v2` Fold 1 Full OOF + Multi-Fold Launch + `TR*` Test Bug Fix)**:
  - `bayudiatmika/ark3-p01-v2-aligned-cot-f1` (`NvidiaTeslaT4x2` DDP, `4.2h` train -> `17,102` steps, best ckpt step `13,252` @ `fast_acc2=0.68286`) completed `pilot_2k` (**`Acc@1=0.57000, Acc@2=0.70750`**), **full Fold-1 `T*` (`n=30,600`, TTA-3): `Acc@1=0.59507, Acc@2=0.72637`** (`+31.2 pp` over `r10`, `+34.5 pp` over `r08`), and **`TR* 1k`: `Acc@1=0.64700, Acc@2=0.76600`**, before failing at `25,686s` on `--predict-test` (`KeyError: 'TR00021'`). Fold 1 `p01_v2 + r08` Oracle Union = **`0.75680`** (`r08` adds `+931` unique queries). Recovered `model_p01_v2_aligned_cot_f1.pt`, `oof_p01_v2_aligned_cot_f1.npy`, `oof_..._2k.npy`, `oof_..._beams.json` into `artifacts/active/` with verified `.meta.json` sidecars and `logs/p01_v2_aligned_cot_f1.log`.
  - Root-caused & fixed `KeyError: 'TR00021'`: all `150` `TR*` test tasks (`450` queries in `test.csv`) store their `13` labeled support rows in `train.csv` (`output == ''` in `test.csv`). Updated `scripts/train_p01_v2_aligned_cot.py` (test `task_groups` fallback verified `0/4,700` missing, `max_prefix_tokens=1,247`, `--eval-only`, `--skip-pilot`, `--eval-tta 1`, `max_len=2560`, up to `12` supports per TTA view, `--predict-test` ordered before `--eval-full`; local `--smoke` + `f1` ckpt standalone reload verified OK). Pushed `bayudiatmika/ark3-p01-code` v4 and updated secret Gist (`8ab6de5`).
  - Active parallel runs at `08:28 WIB`: Kaggle `f0` (`RUNNING` since `02:24 WIB`, in post-training `eval_full` ~`09:35 WIB`), WSL `colab-cli` `Fold 2` (`p01_v2_f2` on `T4`, `Step 4750/20000`, `0.39714 @ step 4549`), and user Chrome Colab tabs for `f3` & `f4` (`2.9h` training; plan to recover via `--eval-only` and chain Session 2 with `--resume-ckpt` to `~0.26` loss).
  - `bayudiatmika/ark3-p01-v2-aligned-cot-f0` finished `eval_full` + `val_tr_1k` cleanly (`4.2h` train -> `17,627` steps, best ckpt step `15,756` @ `fast_acc2=0.74571`) before hitting the same pre-fix `KeyError: 'TR00021'` at `25,354s`: **`pilot_2k` `Acc@1=0.60750, Acc@2=0.73250`**, **full Fold-0 `T*` (`n=30,600`, TTA-3): `Acc@1=0.60925, Acc@2=0.73958`**, **`TR* 1k`: `Acc@1=0.61000, Acc@2=0.75700`**. Fold 0 `p01_v2 + r08` Oracle Union = **`0.76882`** (`r08` adds `+895`); `p01_v2 + all prior (r01..r08)` = **`0.78265`** (`+1,318`). Curated `model_p01_v2_aligned_cot_f0.pt` (verified reload), `oof_p01_v2_aligned_cot_f0*.npy`, `oof_..._beams.json`, `.meta.json` sidecars, and `logs/p01_v2_aligned_cot_f0.log`. `~3h+` Kaggle GPU quota remains in reserve.
  - Benchmarked Fold-0 `scripts/train_reranker_v3_f0.py` (`r01..r08 + p01_v2_f0`, 100 features incl. `p01` top-4 beam probs, `sup_exact_delta_prob`, `within-query` relative diffs, char/cons/vow similarities): strict 5-fold nested CV **`Acc@1=0.61654 (+0.00729), Acc@2=0.74438 (+0.00480)`** (`+511/-364 = +147` net over `0.73958`; `wc==1` `0.82075`, `wc>=2` `+0.00608`; candidate pool ceiling **`0.84703`**). Fold-0 miss autopsy (`n=7,969`): `78.12%` exact length match in top-2, `2,255` (`28.3%`) Hamming=1, `2,694` (`33.81%`) already in `p01` beams #3/#4.
  - Colab multi-fold status: `f2` finished Part 1 (`step=13,053`, `fast_acc2=0.54571`, `pilot_2k=0.57150` — verified local backup saved), reached `Step 15,700` (`fast_acc2=0.56000`) in Part 2 before Colab ended the VM (`11:01 WIB`). Chrome `f3` (`step=17,021`, **`fast_acc2=0.75714`**) & `f4` (`step=17,420`, **`fast_acc2=0.67143`**) checkpoints curated from `f3 f4/` into `artifacts/active/`. Staged all 5 fold checkpoints into `bayudiatmika/ark3-p01-ckpts` for Kaggle parallel TTA-3 inference (`eval4`: `f0,f1,f3,f4`, `~55m`) + `f2` `1.1h` DDP boost + test (`~1.5h`).
- **2026-12-01 (Final 5-Fold Completion, Fusion, and `sub_13` Reranker)**:
  - Completed Kaggle `T4x2` `eval4` (`bayudiatmika/ark3-p01-v2-eval4`, `3,489s`) generating verified TTA-3 `test.csv` predictions (`4,700 × 2`) + top-4 beams for `f0, f1, f3, f4`.
  - Completed Kaggle `T4x2` `f2-boost` (`bayudiatmika/ark3-p01-v2-f2-boost`, `6,043s` total): resumed `f2` from step `13,053` (`0.54571`) -> step `17,653` (**`fast_val_acc2=0.61714`, `Acc@1=0.50000`**), plus `--predict-test --test-tta 3` (`sub_p01_v2_aligned_cot_f2.csv` verified `4,700 × 3`, `ALL CHECKS PASSED`). Curated `f2` `.pt`, `.npy`, beams, metrics, and log into `artifacts/active/` and `logs/p01_v2_f2_boost.log`; archived interim 4-fold runs into `artifacts/archive/`.
  - Ran `scripts/fuse_p01_test_beams.py` across all 5 folds (`f0..f4`, equal weights, TTA-3 normalized) -> **`submissions/sub_12_p01_v2_aligned_cot_5fold.csv`** (`mean top1_p=0.3051`, `pred_1 != pred_2 = 1.0000`, `ALL CHECKS PASSED`).
  - Ran `scripts/train_reranker_v3_f0.py` (`--p01-test-beams test_p01_v2_aligned_cot_5fold_beams.json --p01-test-tta 1.0`) -> **`submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv`** (`4,700 × 3`, `raw_last_word=0.0000`, `ALL CHECKS PASSED`; Nested Fold-0 CV **`Acc@2=0.74438`**, `Acc@1=0.61654`, `+0.00480` over `p01_v2` solo; `99.72%` `pred_1` and `98.49%` `pred_2` from `p01_5fold` top-4 beams, `88.06%` `pred_1` agreement with `sub_12` across `4,700` queries: `T*=0.8835`, `TR*=0.8533`).
  - **Public LB Verified**: Submitted `sub_13_r11_20261201_lgbm_reranker_v4.csv` (`ref 59195454`) -> **Public Score = `0.79148`** (Rank **`#25 / 122`**, `+0.32624` over `sub_11`'s `0.46524`, `+0.49007` over `sub_01`'s `0.30141`, LB median `0.67907`). Wrote comprehensive analysis report at `reports/final_pipeline_and_lb_analysis.md`.
- **2026-12-01 (Zero-GPU CPU Multi-Fold Stack `r12_20261201_multifold_reranker_v5`)**:
  - Empirical pre-checks across `153,000` train queries confirmed `0 / 153,000` raw echoes (`in_last == out_last`), `p01_b4 + (r01, r02, r08)` pool ceilings of `0.84248` (`f0`) / `0.83186` (`f1`), and rejected novel char-marginal synthetic candidates (`0.0069` / `0.0031` precision).
  - Trained `scripts/train_reranker_v4_multifold.py` (`LightGBM Binary + LambdaRank + XGBoost + CatBoost` with Levenshtein MBR, per-task char alignment & output bigram phonotactics, `p01_ratio_top1` scale-invariant beam ratios, and zero-echo masking):
    - **Stage A (`61,200` Fold 0+1 queries, `r01, r02, r08 + p01_v2`, `111` feats)**: `heavy_tree` hit **`0.73926`** (`f0=0.74588`, already beating `r11`'s `0.74438` without `r04/r04b/r05`; `f1=0.73265`, `+0.00628` over `p01_v2`). Joint pair diversity probe (`div_alpha`) rejected (`+0.00007 < 1e-4`, kept calibrated top-2).
    - **Stage B (`30,600` Fold 0 queries, all 6 priors `r01..r08 + p01_v2`, `123` feats) + Stage A/B Blend (`w_all6=0.75`)**: **`Fold 0 = 0.74637`** (`Acc@1=0.61876`, `+0.00199` / `+61` net over `r11`, `+0.00679` / `+208` net over `p01_v2`; `wc==1: 0.82262`, `wc>=2: 0.72606`), **`Fold 1 = 0.73265`** (`Acc@1=0.60484`), **2-Fold Mean = `0.73951`**.
    - Built & verified **`submissions/sub_14_r12_20261201_multifold_reranker_v5.csv`** using weighted 5-fold beams `[1.05, 1.0, 0.70, 1.05, 0.90]` (`4,700 × 3`, `raw_last_word=0.0000`, `ALL CHECKS PASSED`; `93.49%` `pred_1` / `93.05%` top-2 agreement with `sub_13`, `diff=306` `pred_1`).
    - **Public LB Verified**: Submitted `sub_14_r12_20261201_multifold_reranker_v5.csv` (`ref 59206218`) -> **Public Score = `0.79290`** (`+0.00142` over `sub_13`'s `0.79148`, Rank `#28 / 129`; CV `+0.00199` and LB `+0.00142` aligned in lockstep).
- **2026-12-02 (Day-2 FAQ #1–#20 Compliance Pivot -> `enc_only_v1` + `r13_20261202_compliant_enc_reranker`)**:
  - Audited full Day-2 FAQ (#1–#20) clarifications: decoder architectures trained from scratch (`p01_v2` causal LM, `r04/r05` seq2seq) violate FAQ #11, and brute-force rule combination search (`r01, r02, r08`) violates FAQ #4. Retired `sub_12..sub_14` from Private LB selection.
  - Built, unit-tested (`is_causal=False`, `pad_diff=3.58e-07`, `rev_attn_delta=6.29e-02`, zero test/synthetic leakage), and trained 5 folds of **`AlignedBidirectionalEncoder` (`enc_only_v1`, `25.87M` params, 8 bidirectional layers, MLM + length head + A\* slot decoding)** strictly on `train.csv` via Colab, then boosted `f1`/`f3` and ran 4-wave TTA-5 test + TTA-1 full OOF on Kaggle `T4x2` (`bayudiatmika/ark3-enc-eval-boost`, `1,895.4s`):
    - **Verified Full OOF (`n=30,600` each, `beam=8`)**: `f0 Acc@1=0.16062, Acc@2=0.19729 (Beam8=0.26820)`, `f1 Acc@1=0.16938, Acc@2=0.20993 (Beam8=0.28935)`, `f3 Acc@1=0.20899, Acc@2=0.26670 (Beam8=0.36866)`. Combined `[0, 1, 3]` (`n=91,800`): **`Acc@1=0.17966 | Acc@2=0.22464`**.
    - Saved & verified pure encoder CSVs `submissions/sub_15_enc_only_v1_5fold.csv` (equal blend) and `submissions/sub_enc_only_5fold_wt.csv` (`[0.90,0.90,0.95,1.35,0.95]`, `ALL CHECKS PASSED`, `93.34%` `pred_1` agreement with `sub_15`).
  - Trained FAQ #18-compliant 4-family GBDT reranker (`scripts/train_compliant_reranker.py`, `r13_20261202_compliant_enc_reranker`, `1,644.2s`) over `enc_only_v1` top-8 beams (`91,800` OOF queries, 73 automatic EDA/alignment features, zero synthetic targets, zero decoders, zero `#4` candidate generators):
    - **Nested 5-Fold CV (`n=91,800`)**: `eq_4way` (`lgb_bin=0.25856`, `lgb_rnk=0.25805`, `xgb_bin=0.25844`, `cat_bin=0.25782`) reached **`Acc@1=0.21630 | Acc@2=0.25918`** (**`+0.03454` Acc@2**, **`+0.03664` Acc@1** over solo Encoder): **`f0: 0.19729 -> 0.23585 (+0.03856)`**, **`f1: 0.20993 -> 0.24961 (+0.03967)`**, **`f3: 0.26670 -> 0.29209 (+0.02539)`**.
    - Verified **`submissions/sub_16_r13_20261202_compliant_enc_reranker.csv`** (`4,700 × 3`, `pred_1 != pred_2 = 1.0000`, `pred_1 == raw_last_word = 0.0000`, `ALL CHECKS PASSED`; `62.45%` `pred_1` agreement with `sub_enc_only_5fold_wt.csv`).
    - **Compliant Public LB Verified**: Submitted `sub_16_r13_20261202_compliant_enc_reranker.csv` (`ref 59243196`) -> **Public Score = `0.33475`** (`+0.07557` over 3-fold `TTA=1` single-fold OOF `0.25918`, driven by 5-fold `TTA=5` weighted beam fusion).
  - Curated `antdb123/ark3-enc-eval-f24` (`586.2s` on T4×2) from `output_eval f4/`, completing **all 5 folds (`153,000` queries)** of `enc_only_v1` with **`beam=16`** on `f2` & `f4`: **`f2 Acc@1=0.20137, Acc@2=0.25386 (Beam8=0.35124, Beam16=0.39078)`**, **`f4 Acc@1=0.18389, Acc@2=0.23029 (Beam8=0.31252, Beam16=0.34817)`** (5-Fold Solo Mean = **`0.23161`**). Launched CPU `r14_20261202_compliant_enc_reranker_5fold` across all `153,000` queries (`[0.80, 0.88, 1.25, 1.35, 1.00]`).
  - Built & pushed CMLM Mask-Predict upgrade (`train_encoder_only.py` `--cmlm-prob 0.70 --refine-steps 3 --refine-len-beam 2 --beam-size 16`, DDP zero-grad guard verified on `--smoke`) + Linux friend bundle (`kaggle_bundles/cmlm_enc_5fold/`). Locked scope to **3 folds (`f3 + f0 + f2`, `~7.0–10.5h` cumulative GPU quota)** and added mandatory GPU quota estimation rules to parent `AGENTS.md` + `RUNNING.md` to protect Task 3 & upcoming Task 4 budget.
  - Completed CPU **`r14_20261202_compliant_enc_reranker_5fold`** (`2,503.7s`, all `153,000` queries across `f0..f4`): `lgb_50` reached **5-Fold CV `Acc@2 = 0.26592 ± 0.0209`** (`Acc@1 = 0.22106`, `+0.03431` over 5-fold solo Encoder `0.23161`; `f0=0.23621 (+0.03892)`, `f1=0.25049 (+0.04056)`, `f2=0.28402 (+0.03016)`, `f3=0.29304 (+0.02634)`, `f4=0.26585 (+0.03556)` — improved every shared fold over `r13`). Verified `submissions/sub_17_r14_20261202_compliant_enc_reranker_5fold.csv` & `submissions/sub_enc_only_5fold_wt_v2.csv` (`ALL CHECKS PASSED`; `sub_17` vs `sub_16` `p1_eq=0.8509`).
    - **Compliant Public LB Verified**: Submitted `wind_legal.csv` (`sub_17_r14_20261202_compliant_enc_reranker_5fold.csv`, `ref 59251737`) -> **Public Score = `0.33971`** (`+0.00496` over `sub_16`'s `0.33475`, tracking CV `+0.00674` cleanly). Also submitted pure-encoder `sub_enc_only_5fold_wt_v2.csv` (`ref 59251883`) -> **Public Score = `0.31843`** (`+0.02128` LB lift from `#18` reranking).
  - Curated **`enc_cmlm_v1_f3`** (`antdb123/ark3-cmlm-f3`, `8,914.8s` / `2.48h` total: `1.61h` train + `15m` test + `36m` full OOF) from `out_cmlm_f3/`: **`f3` pure neural Mask-Predict OOF (`n=30,600`, `TTA=2, refine=3`) jumped to `Acc@1 = 0.25611, Acc@2 = 0.32350`** (`+0.05680` over `enc_only_v1` `f3`'s `0.26670` and `+0.03046` over `r14` `f3`'s `0.29304`), with **`Beam4=0.39837, Beam8=0.45801, Beam16=0.51242`** (`CMLM + enc_only` top-2 union `0.35134`, top-8 union `0.47863`). Verified `submissions/sub_enc_cmlm_v1_f3.csv` (`ALL CHECKS PASSED`).
- **2026-12-03 (`enc_cmlm_v1_f0` + Repacked `f2` Ckpt + `r15` Launch)**:
  - Curated **`enc_cmlm_v1_f0`** (`antdb123/ark3-cmlm-f0`, `8,831.0s` / `2.45h` total) from `out_cmlm_f0/`: **`f0` pure neural Mask-Predict OOF (`n=30,600`, `TTA=2, refine=3`) jumped to `Acc@1 = 0.24611, Acc@2 = 0.31343`** (`+0.11614` over `enc_only_v1` `f0`'s `0.19729` and `+0.07722` over `r14` `f0`'s `0.23621`), **`Beam4=0.38392, Beam8=0.44350, Beam16=0.50029`**. **2-Fold `f0+f3` (`n=61,200`) solo CMLM mean = `0.31847`** (`w_old=0.00` beat `w_old=0.20` `0.31808`).
  - Curated **`enc_cmlm_v1_f2`** (`antdb123/ark3-cmlm-f2`, `8,949s` / `2.49h` total) from `out_f2/`: **`f2` pure neural Mask-Predict OOF (`n=30,600`, `TTA=2, refine=3`) jumped to `Acc@1 = 0.25350, Acc@2 = 0.32814`** (`+0.07428` over `enc_only_v1` `f2`'s `0.25386`, `+0.04412` over `r14` `f2`'s `0.28402`), **`Beam4=0.40752, Beam8=0.47294, Beam16=0.53222`** (`sub_enc_cmlm_v1_f2.csv` `ALL CHECKS PASSED`). **Complete 3-Fold (`f0+f2+f3`, `n=91,800`) Solo CMLM Mean = `0.32169 ± 0.00614`** (`Acc@1=0.25191`, `Beam16=0.51498`).
  - Completed CPU **`r15_20261203_cmlm_reranker_3fold`** (`3,018.6s`, `91,800 × 16 = ~1.47M` CMLM candidate rows): `eq_4way` reached **3-Fold Nested CV `Acc@2 = 0.34058 ± 0.00585`** (`Acc@1 = 0.26742`, `+0.01889` over solo CMLM `0.32169`, **`+0.07466` over `r14`'s `0.26592`**): **`f0: 0.31343 -> 0.33284 (+0.01941)`**, **`f2: 0.32814 -> 0.34699 (+0.01886)`**, **`f3: 0.32350 -> 0.34190 (+0.01840)`**. Verified `sub_18_r15_20261203_cmlm_reranker_3fold.csv` & `sub_enc_cmlm_v1_3fold_wt.csv` (`ALL CHECKS PASSED`; `s18` vs `wind_legal` `p1_eq=0.5362`).
    - **Compliant Public LB Verified**: Submitted `sub_18_r15_20261203_cmlm_reranker_3fold.csv` (`ref 59275464`) -> **Public Score = `0.39007`** (**`+0.05036` LB over `wind_legal.csv`'s `0.33971`**).
  - Completed CPU **`r16_20261203_dual_enc_reranker`** (`scripts/train_compliant_reranker_v2.py`, `6,049.5s`, `1,643,313 × 119` rows with `115` `#18` features combining `CMLM16 + enc_only` pools, length-agnostic prefix/suffix/reversed-prefix support alignments, edge bigrams, continuous palindrome mirror sim, and `wc`/previous-word state): `lgb_50` reached **3-Fold Nested CV `Acc@2 = 0.34565 ± 0.00607`** (`Acc@1 = 0.27261`, **`+0.00507` over `r15`**, `+0.02396` over solo CMLM): **`f0: 0.33284 -> 0.33745 (+0.00461)`**, **`f2: 0.34699 -> 0.35193 (+0.00494)`**, **`f3: 0.34190 -> 0.34758 (+0.00568)`** (`sup_anylen_align_best` & `_rel_diff` ranked `#1/#2` importance). Verified `sub_19_r16_20261203_dual_enc_reranker.csv` (`ALL CHECKS PASSED`, `s19` vs `s18` `p1_eq=0.7738, p2_eq=0.5506`).
