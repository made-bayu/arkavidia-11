# Arkavidia 11 Task 3 (`task-3-datavidia-11-0`) — EDA, Non-LLM Pipeline & Public LB (`0.30141`) Analysis

**Competition**: Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`) — Few-Shot Stateful Cipher Machine Translation  
**Metric**: **Accuracy@2** on the encrypted last word of each query sentence (exact match, case-sensitive, leading/trailing spaces stripped)  
**Public Leaderboard (30% split)**: **`0.30141`** (`sub_01_r01_20261130_transducer_baseline.csv`)  
**Date**: 2026-11-30

> **Zero-LLM / Zero-Neural-Network Confirmation**  
> Competition rules ban **LLMs** and **external data** (non-LLM pretrained models and from-scratch models trained solely on competition data are allowed). Neither an LLM nor a neural network was used in any model so far: both `r00_20261130_unigram_char_ref` (`UnigramCharReference`) and `r01_20261130_transducer_baseline` (`PerTaskTransducerBaseline`) are **100% deterministic symbolic + statistical character transducers** written in pure Python, NumPy, and Joblib and executed locally on CPU. A compact **from-scratch** character-level seq2seq Transformer (`r02`, trained solely on `train.csv` on Kaggle `NvidiaTeslaT4x2` GPUs) is planned next.

---

## Executive Scorecard

| Run ID | Model Family | T\*-Style OOF Acc@1 | T\*-Style OOF Acc@2 (n=153,000) | TR\*-Style Diag. Acc@2 (n=5,000) | LB-Weighted OOF Est. | Public LB (30% split) |
|---|---|---|---|---|---|---|
| `ref0` | Identity Copy (`last_word`) | `0.00000` | `0.00000 ± 0.00000` | `0.00000` | `0.0000` | — |
| `r00_20261130_unigram_char_ref` | `UnigramCharReference` (CPU) | `0.05914 ± 0.00157` | `0.09944 ± 0.00246` | `0.11780 ± 0.00719` | `0.1012` | — |
| **`r01_20261130_transducer_baseline`** | **`PerTaskTransducerBaseline` (CPU)** | **`0.20607 ± 0.00222`** | **`0.27334 ± 0.00326`** | **`0.30460 ± 0.01001`** | **`~0.2763`** | **`0.30141`** |

---

## 1. Data Contract & Split Anatomy

Each `task_id` represents one stateful cipher machine reading sentences left-to-right, character-by-character (including spaces), preserving exact word counts (`100.0%` across all `397,800` training rows). For every query row, the model must output two guesses (`pred_1`, `pred_2`) for the encrypted form of the **last word** of the sentence.

| Split / Subset | Tasks | Rows | Sentence Length (Words) | Key Structural Properties |
|---|---:|---:|---|---|
| `train.csv` `row_idx 0..7` | 30,600 | 244,800 | 5–8 words (mean 7.45, 0% 1-word) | Long support-like sentences (`TR*` machines) |
| `train.csv` `row_idx 8..12` | 30,600 | 153,000 | 1–7 words (mean ~3.71, 20.87% 1-word) | Query-like; last word never in `0..7`; identity copy = `0.0000` |
| `test.csv` unseen `T*` (`90.43%` LB) | 850 | 9,350 | Support: 5–8 (6/task) \| Query: 1–7 (5/task) | `4,250` queries; `0/4,250` query last words in support |
| `test.csv` seen `TR*` (`9.57%` LB) | 150 | 450 | Support: 13 rows in `train.csv` \| Query: 1–7 (3/task) | `450` queries; `0/450` query last words in 13 train rows |
| `sample_submission.csv` | 1,000 | 4,700 | — | Exact 1-to-1 `row_id` set and order match with `test.csv` queries |

- **Closed Synthetic Vocabulary**: Exactly **300** unique input words, 100% shared between `train.csv` and `test.csv`; 19 input letters (`abdeghiklmnoprstuwy`) and 26 output letters (`a-z`).
- **Character Coverage**: Even though query last words are 100% unseen at the word level (`0/4,700` in test; `0/10,000` checked in train `8..12`), 6 support rows cover **99.95%** (`0.99953`) of query last-word input characters (**99.996%** with 8 support rows).

![Sentence Word-Count Distributions](figures/fig_01_wordcount_and_split.png)

---

## 2. Word-Length Drift, Causal Determinism & Statefulness

### Determinism & Memory Probe (3,000 Train Tasks, `row_idx 0..7`)
- **100.0% causal prefix determinism**: Identical sentence prefixes (`w_0..w_k`) produce identical outputs (`1,170 / 1,170 = 1.0000`), and position-0 words are 100% deterministic (`1,157 / 1,157 = 1.0000`).
- **Near-universal context-dependence**: Only **0.40%** (`12 / 3,000`) of tasks are pure word-invariant (`word_any_pos` consistency = `0.3450`). Conditioning on exact `(word, pos)` raises consistency to `0.5205` (making `28.7%` of tasks invariant).
- **Disambiguation of context-dependent words**: When the same word produces multiple outputs within a task, exact match rates conditioned on candidate state features are:
  - Exact `pos`: **`0.3949`**
  - `prev_last_char`: **`0.2919`**
  - `pos % 4`: **`0.2918`**
  - `pos % 3`: **`0.2780`**
  - `prev_vowel_count % 4`: `0.2452`
  - `pos % 2`: `0.2234`

### Train vs Test `T*` Support Drift (`30,600` vs `850` Tasks)
- **Same-length word rate** (`len(out) == len(in)`): **`51.74%`** in train (`0..7`) vs **`47.08%`** in test `T*` (`-4.66 pp` shift toward length-changing rules).
- **+2 length delta**: `27.42%` (train) vs `29.16%` (test `T*`); `+1`: `9.14%` vs `9.53%`; `+3`: `6.23%` vs `7.05%`.
- **Normalized Levenshtein distance**: mean `0.528` (train) vs `0.565` (test `T*`).
- **All-palindrome shift**: `0 / 30,600` (`0.00%`) all-palindrome tasks in train vs `3 / 850` (`0.35%`) in test `T*` (`T10081`, etc., `2n-1` palindromes), though `2.42%` of train tasks contain individual palindromic outputs.

![Word Length Delta Drift](figures/fig_02_length_delta_drift.png)
![Statefulness and Determinism](figures/fig_03_statefulness_and_determinism.png)

---

## 3. Cipher Rule Taxonomy & Concrete Machine Examples

Most machines compose **(a) an outer structural wrapper** (palindrome mirroring, last-vowel + char suffix, prefix-copy suffix, or circumfix), **(b) an inner letter permutation** (identity, reversal, or cyclic rotation), and **(c) a stateful character substitution** that preserves consonant/vowel class **`78.26%`** of the time on same-length pairs in train (**`75.56%`** in test `T*`).

| Structural Cipher Signature | Train (30,600) | Test T\* (850) | Shift |
|---|---:|---:|---:|
| High Cyclic-Rotation Sim (`rot_l1..3` / `rot_r1..2`) | 33.73% | 40.00% | +6.27 pp |
| High Reverse Sim (`w_in[::-1]`) | 15.38% | 16.71% | +1.33 pp |
| Always Same Length (`len(out) == len(in)`) | 18.32% | 15.88% | -2.44 pp |
| Prefix-Copy Suffix (`w_in[:1..3]` / 1st syl) | 10.81% | 11.65% | +0.84 pp |
| Last-Vowel + Constant Char Suffix (`+2`) | 8.88% | 9.18% | +0.30 pp |
| Leading 2–3 Char Reduplication | 7.38% | 8.47% | +1.09 pp |
| First-Char + Constant Char Suffix (`+2`) | 7.31% | 8.00% | +0.69 pp |
| All-Palindrome Outputs (`2n-1` / `2n`) | 0.00% | 0.35% | +0.35 pp |

**Representative Machines**:
- `TR00000` (stateful same-len substitution): `misa->mdzp | umet->jmnt | kiwo->krwr | nudam->njdjm/ndddm/npdpm` (consonant skeleton preserved, vowels shift with context).
- `TR00002` (prefix-copy suffix + sub): `ora->orao | ayil->ayila | nipu->nibuni | reye->reyere | litepas->litepasli`.
- `T10081` (test `2n-1` palindrome): `ora->opapo | nogi->loeieol | kiwo->oidodio | kelit->iejiuijei` (`core + core[:-1][::-1]`).
- `T10164` (`rot_l2` + `last_vowel` + `'n'`): `dipobe->bedlpoen | nobelatde->belatdeboen | ora->raoan | nipu->blpuun`.

![Cipher Rule Taxonomy](figures/fig_04_cipher_rule_taxonomy.png)

---

## 4. Day-0 Non-LLM Pipeline Architecture

All modeling runs on a canonical 5-fold `StratifiedKFold(shuffle=True, random_state=42)` split grouped strictly by `task_id` ([folds_task_strat5_seed42.csv](file:///C:/Coding/VS%20code/data%20science/Arkavidia%20task%203/artifacts/evidence/folds_task_strat5_seed42.csv): `6,120` tasks/fold, `29–31` test `TR*` tasks/fold, stratified on `is_in_test_tr`, `always_len_eq`, and dominant length-delta bucket from `row_idx 0..7`). Fold global priors (`G_uni`, `G_pos`) are fit strictly on the 4 training folds.

```mermaid
flowchart LR
    A["Support Pairs & Query<br/>T*: 6 sup | TR*: 13 train<br/>+ Fold Global Prior G_pos"] --> B["Wrapper x Core Search<br/>9 wrappers x 7 cores<br/>Exact LOSO Scoring -> Top-2"]
    B --> C["State Mode Selection<br/>LOSO over 6 modes:<br/>none, pos, pos%2..4, prev_last"]
    C --> D["6-Level Char Backoff<br/>G_pos -> T_uni -> T_edge<br/>-> T_prev/next -> T_state -> T_st_ctx"]
    D --> E["Width-8 Beam + Wrapper<br/>Mix Top-1 & Runner-Up<br/>-> (pred_1, pred_2)"]
```

- **Reference 0 (`identity`)**: Outputs `last_word(input)` for both guesses.
- **Reference 1 (`r00`, `UnigramCharReference`)**: Estimates per-task `P(c_out | c_in)` from same-length support word pairs (prefix-truncated fallback if none), smoothed toward fold `G_uni`, decoded via width-4 beam search.
- **Baseline 1 (`r01`, `PerTaskTransducerBaseline`)**:
  1. Proposes up to 9 structural outer wrappers (`none`, `palindrome_2n_1`, `palindrome_2n`, `fixed_suffix`, `fixed_prefix`, `circumfix`, `vowel_char_suffix`, `first_char_const_suffix`, `first_prefix_copy_suffix`) and pairs each with `identity` + top-2 pre-screened core permutations (`reverse`, `rot_l1..3`, `rot_r1..2`), ranked via exact leave-one-sentence-out (LOSO) score.
  2. Selects the best state mode (`none`, `pos`, `pos_mod2`, `pos_mod3`, `pos_mod4`, `prev_last_char`) via LOSO using zero-allocation sparse argmax.
  3. Blends 6 hierarchical levels via cascaded Dirichlet interpolation (`global_pos -> task_uni -> task_edge -> task_prev/next -> task_state -> task_state_prev/next`).
  4. Runs width-8 beam search on top-1 and competitive runner-up hypotheses, returning the top-2 distinct non-empty `[a-z]+` strings `(pred_1, pred_2)`.
- **Verification**: All per-fold + all-rows `.joblib` checkpoints and `.npy` arrays were saved with SHA-256 `.meta.json` sidecars; `verify_submission.py` verified `4,700 × 3` rows, `100.0%` `pred_1 != pred_2`, `4.57%` raw identity rate, and **200/200** bit-for-bit match on standalone reload of `model_r01_20261130_transducer_baseline.joblib`.

---

## 5. 5-Fold CV Results & Public LB (`0.30141`) Analysis

### 5-Fold OOF & Subgroup Breakdown (`r01_20261130_transducer_baseline`)
Per-fold T\*-style Acc@2: `F0: 0.27657, F1: 0.27676, F2: 0.26993, F3: 0.27438, F4: 0.26905` (`0.27334 ± 0.00326`).

| Subgroup (T\*-style OOF, `n=153,000`) | Queries | Acc@1 | Acc@2 |
|---|---:|---:|---:|
| Overall | 153,000 | 0.20607 | 0.27334 |
| `always_len_eq` | 28,035 | 0.22732 | 0.32206 |
| `len_changing` | 124,965 | 0.20130 | 0.26241 |
| `wc == 1` (1-word query) | 31,924 | 0.20599 | 0.27202 |
| `wc >= 2` (multi-word query) | 121,076 | 0.20609 | 0.27369 |

### Why Did Public LB Score `0.30141` vs `~0.2763` LB-Weighted OOF CV?

1. **Task-clustered sampling variance on the 30% public split (`+1.4–1.5 sigma`)**:
   - In Fold 0 (`6,120` tasks), per-task Acc@2 has **mean `0.27657`, std `0.30792`** (hits out of 5 queries: `{0: 2538, 1: 1252, 2: 899, 3: 631, 4: 480, 5: 320}`).
   - Because queries are **clustered by machine** (`task_id`), a 30% public split (~`1,410` rows across ~`300` tasks) has a **task-clustered 1-sigma SE of `0.01778`** (vs `0.01191` under naive row independence).
   - Thus `+0.0251` (`0.30141` vs `0.2763`) is **`+1.41 sigma`** (or `+1.50 sigma` vs bucket-reweighted `0.2748`), squarely inside normal 95% public-split variance `[0.240, 0.310]`.
2. **Test `T*` bucket shift does NOT make test easier overall (`0.2716` expected `T*` Acc@2)**:
   - Reweighting Fold 0 dominant-length-delta bucket Acc@2 by the actual `850` test `T*` task mix yields `0.2716` (combined with `9.57%` `TR*` at `0.3046` → **`0.2748`**):

| Dominant Length-Delta Bucket | Train Share (`30,600`) | Test T\* Share (`850`) | Fold 0 `r01` Acc@1 | Fold 0 `r01` Acc@2 |
|---|---:|---:|---:|---:|
| `0` (same length) | 53.74% | 48.00% | 0.2147 | 0.2992 |
| `+2` | 23.82% | 25.41% | 0.2753 | **0.3465** |
| `mixed` | 21.06% | 25.53% | 0.1217 | **0.1561** |
| `+3+` | 0.81% | 0.82% | 0.0000 | 0.0000 |
| `+1` | 0.54% | 0.12% | 0.0485 | 0.0727 |
| `neg` | 0.04% | 0.12% | 0.0000 | 0.0000 |

3. **Modest real tailwinds on test**:
   - `test_T_support` has slightly longer sentences (`64.24%` 8-word rows vs `61.44%` in train `0..7`), giving ~2% more support tokens per task.
   - `TR*` test machines have 13 support sentences in `train.csv` (vs 12 in our `TR*`-style diagnostic).
   - `r01` explicitly detects `palindrome_2n_1`, solving the `3/850` `all_palindrome` test tasks cleanly.
4. **70% Private LB Warning**: The 30% public split has **5.4× larger standard error (`±0.0178`)** than our 5-fold OOF (`±0.0033`). On the remaining 70% private split, a mean-reversion pullback toward **`~0.275–0.285`** is completely normal for this baseline. **Always trust 5-fold OOF CV over public LB.**

### High-Leverage Error & Headroom Analysis (Fold 0, `n = 30,600`)

#### A. Edit-Distance Goldmine (`42.43%` of ALL queries are 1–2 chars away!)
Across Fold 0's `22,137` misses, taking `min(levenshtein(pred_1, target), levenshtein(pred_2, target))`:
- **`ed = 1`**: **`7,269`** queries (**`23.75%` of ALL queries** / `32.84%` of misses) — off by **1 single character**!
- **`ed = 2`**: **`5,717`** queries (**`18.68%` of ALL queries** / `25.83%` of misses).
- **`ed = 3`**: `3,576` (`11.69%` of all); **`ed >= 4`**: `5,575` (`18.22%` of all).
- Combined with `0.2766` exact hits, **`70.09%` of all Fold 0 queries are already within Levenshtein distance `<= 2`**!

#### B. Structural Blind Spots (Fold 0 `r01` Acc@2 by Support Signature)

| Support Signature | Tasks (`n` / 6,120) | Acc@2 (True) | Acc@2 (False) | Diagnosis |
|---|---:|---:|---:|---|
| `vowel_char_suffix` | 550 | **0.4418** | 0.2603 | Wrapper captured cleanly |
| `first_char_const_suffix` | 696 | **0.3368** | 0.2688 | Wrapper captured cleanly |
| `always_len_eq` | 1,156 | **0.3273** | 0.2647 | Clean alignment; residual errors are stateful char shifts |
| `first_prefix_copy_suffix` | 650 | **0.3031** | 0.2734 | Works well, misses multi-vowel copies |
| `high_reverse_sim` | 986 | 0.2594 | 0.2799 | Partial capture; some reverse+insert combos missed |
| `high_rotate_sim` | 2,108 | **0.1530** | 0.3415 | **Major blind spot**: variable syllable/vowel-pivot rotations (not fixed `rot_l2`) |
| `has_reduplication` | 461 | **0.0230** | 0.2972 | **Major blind spot**: no leading-reduplication wrapper in `r01` |

---

## 6. Prioritized Roadmap

1. **Track A — `r02` From-Scratch In-Context Character Seq2Seq Transformer on Kaggle `NvidiaTeslaT4x2` GPUs** (highest ceiling, 100% rule-compliant):
   - Train a compact character-level encoder-decoder Transformer **from scratch solely on `train.csv`** (`KAGGLE_CLI_METHOD.md`, `--accelerator NvidiaTeslaT4x2`, no LLMs and no external data). Uses exact ~32-token character vocabulary (`a-z`, space, delimiters) so there is zero subword/natural-language bias on synthetic cipher words. (Non-LLM pretrained character models are also permitted if needed, though from-scratch training on 30,600 machines fits the domain cleanly.)
   - Directly targets the **`42.4%` `ed <= 2` near-misses**, `mixed` length-delta (`0.1561`), variable-pivot `high_rotate_sim` (`0.1530`), and arbitrary stateful finite-state rules.
2. **Track B — `r01b` Symbolic Transducer Upgrade (fast CPU)**:
   - Add missing wrappers for `has_reduplication` (`redup_2`, `redup_3`, `redup_first_syl`; currently `0.0230` Acc@2 on 7.5–8.5% of tasks!) and variable-pivot rotations (`rot_first_vowel`, `rot_first_syl`; `high_rotate_sim` affects 33.7–40.0% of tasks!).
   - Add character-level running state (`char_idx_in_sent`, `prev_out_char`) for `ed = 1` stateful vowel fixes.
3. **Track C — Accuracy@2 Hybrid Ensemble**:
   - Pair neural `r02` top beam with upgraded symbolic `r01b` top beam (or log-prob reranking) so `pred_1` and `pred_2` hedge distinct model families.
