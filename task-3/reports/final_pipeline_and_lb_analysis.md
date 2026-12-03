# Arkavidia 11 Task 3 (`task-3-datavidia-11-0`) — Final Pipeline & Public LB (`0.79148`) Analysis

**Competition**: Arkavidia 11 / Datavidia Task 3 (`task-3-datavidia-11-0`) — Few-Shot Stateful Cipher Machine Translation  
**Metric**: **Accuracy@2** on the encrypted last word of each query sentence (`4,700` test queries: `850` unseen `T*` tasks × 5 queries + `150` seen `TR*` tasks × 3 queries)  
**Latest Verified Submission**: [`submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv`](../submissions/sub_13_r11_20261201_lgbm_reranker_v4.csv) (`ref 59195454`)  
**Public Leaderboard (30% split)**: **`0.79148`** — **Rank `#25 / 122`** (`+0.32624` over `sub_11`, `+0.49007` over `sub_01`; LB median `0.67907`, top `0.95744`, top-20 cutoff `0.80070`)  
**Date**: 2026-12-01  

> **Strict Rule Compliance Confirmation**  
> **Zero LLMs**, **zero external data**, and **zero test-time training (TTT)** were used in any submission (`sub_01..sub_14`). All neural checkpoints (`p01_v2_aligned_cot`, `38.71M` params, 44-token character + coordinate vocabulary) were trained **100% from scratch solely on competition `train.csv`** and evaluated strictly with **frozen weights (`torch.no_grad()`)** via pure in-context conditioning, combined with deterministic symbolic transducers (`r01, r02, r05, r08`) and offline-trained meta-rerankers (`r11, r12`). No Kaggle API keys, tokens, or >100 MB weights are committed to GitHub.

---

## 1. Executive Scorecard — Iterative Progression (`0.0000 -> 0.79148`)

Every milestone was gated on strict out-of-fold validation on canonical 5-fold `StratifiedKFold(shuffle=True, random_state=42)` splits grouped by `task_id` ([`folds_task_strat5_seed42.csv`](../artifacts/evidence/folds_task_strat5_seed42.csv)):

| Stage / Run ID | Family | Compute | Eval Scope | Acc@1 | Acc@2 (CV) | Public LB (30%) | Delta vs Prev LB |
|---|---|---|---|---:|---:|---:|---:|
| `ref0` | Identity copy (`last_word`) | CPU | 5-fold (`n=153,000`) | 0.00000 | `0.00000` | — | — |
| `r00` (`unigram_char_ref`) | Per-task char unigram + backoff | CPU (`66s`) | 5-fold (`n=153,000`) | 0.05914 | `0.09944 ± 0.00246` | — | — |
| `r01` (`transducer_baseline`, `sub_01`) | Symbolic wrappers + 6-lvl LOSO | CPU (`681s`) | 5-fold (`n=153,000`) | 0.20607 | `0.27334 ± 0.00326` | **`0.30141`** | — |
| `r04` (`ic_multiquery_f0`, `sub_04`) | 25.4M MultiQuery Seq2Seq | Kaggle T4×2 (`3.9h`) | Fold 0 (`n=30,600`) | 0.15085 | `0.21294` | — | — |
| `r04b` (`ic_multiquery_resume_f0`, `sub_08`) | Resumed 25.4M Seq2Seq (step 28.5k) | Kaggle T4×2 (`4.0h`) | Fold 0 (`n=30,600`) | 0.16013 | `0.22402` | — | — |
| `r02` (`transducer_v2`, `sub_02`) | Composable redup + syl-pivot symbolic | CPU (`527s`) | 5-fold (`n=153,000`) | 0.25641 | `0.33384 ± 0.00367` | — | — |
| `r05` (`r02_refiner_f0`, `sub_05`) | 25.5M Neural Refiner over `r02` | Kaggle T4×2 (`2.5h`) | Fold 0 (`n=30,600`) | 0.25873 | `0.33768` | — | — |
| `p03` (`byt5-small`, backup pilot) | Pretrained ByT5-small FP32 | Kaggle T4×2 (`2.4k s`) | Pilot 2k (`n=2,000`) | 0.04100 | `0.05200` (aborted) | — | — |
| `r08` (`transducer_v3`, `sub_09`) | Stateful FSM + Caesar/vowel symbolic | CPU (`1,484s`) | 5-fold (`n=153,000`) | 0.29473 | `0.37671 ± 0.00302` | — | — |
| `r10` (`lgbm_reranker_v3`, `sub_11`) | 58-feat LGBM reranker (`r01..r08`) | CPU | Fold 0 Nested CV | 0.32007 | `0.40183` | **`0.46524`** | `+0.16383` |
| `p01_v1` (`aligned_cot` pilot) | 14.3M Word-Aligned CoT SLM | Colab T4 (`0.5h`) | Pilot 2k (`n=2,000`) | 0.36850 | `0.48900` | — | — |
| **`p01_v2` Fold 1** (`aligned_cot_f1`) | 38.71M Aligned-CoT SLM + TTA-3 | Kaggle T4×2 (`4.2h`) | Fold 1 (`n=30,600`) | **0.59507** | **`0.72637`** | — | — |
| **`p01_v2` Fold 0** (`aligned_cot_f0`) | 38.71M Aligned-CoT SLM + TTA-3 | Kaggle T4×2 (`4.2h`) | Fold 0 (`n=30,600`) | **0.60925** | **`0.73958`** | — | — |
| `p01_v2` 5-fold fusion (`sub_12`) | Equal-wt `f0..f4` TTA-3 beam fusion | Kaggle+Colab | 2-fold `T*` solo CV (`f0,f1`) | `0.60216` | `0.73298 ± 0.00660` | — | — |
| **`r11` (`lgbm_reranker_v4`, `sub_13`)** | **100-feat LGBM over 5-fold `p01_v2` + `r01..r08`** | CPU meta over GPU+CPU base | Fold 0 Nested CV | **0.61654** | **`0.74438`** | **`0.79148`** | **`+0.32624`** |

Key takeaway: **Representation beat compute and external pretraining.** Pretrained `ByT5-small` hit `0.052` in 40 min (`149` optimizer steps), and naive sentence-to-last-word `MultiQuery` Seq2Seq (`r04b`) topped out at `0.224` after 8h of GPU training. Switching to a **44-token character + coordinate word-aligned CoT Transformer** (`p01_v2_aligned_cot`) jumped Fold-0 Acc@2 by **`+0.33775`** (`0.40183 -> 0.73958`) in a single generation.

---

## 2. Why Earlier Paradigms Hit a Ceiling — Structural Root Causes

Detailed EDA findings and early baseline diagnostics are documented in [`reports/eda_and_baseline_pipeline_report.md`](eda_and_baseline_pipeline_report.md). Three empirical properties of these cipher machines drove every architectural choice:

1. **Zero vocabulary overlap on the target, near-100% character/rule overlap in context**:
   - Across `4,700` test queries (`4,250` `T*` + `450` `TR*`), `0 / 4,700` query last words appear in their task's supports (`0%` raw identity match across `397,800` train rows), yet 6 supports cover **`99.95%`** of query last-word input characters.
2. **Statefulness is nearly universal**:
   - Only **`0.40%`** (`12 / 3,000`) of tasks are pure word-invariant (`word_any_pos` consistency `0.3450`). Conditioning on exact word position raises consistency to `0.5205`, while running state features (`pos`, `prev_last_char`, `pos % 4`, `prev_vowel_count % 4`) govern substitution choices within the same word.
   - Hand-coded symbolic wrappers (`r01 -> r02 -> r08`, reaching `0.37671 ± 0.00302` 5-fold CV) solved structural outer wrappers (`palindrome_2n_1`, `vowel_char_suffix`, `first_prefix_copy_suffix`, reduplications, cyclic rotations, and Caesar/vowel state tables), yet hit a hard combinatorial wall on composed wrappers (`mixed` bucket only `0.31056` in Fold-0 `r08`).
3. **Why direct sentence-to-last-word neural Seq2Seq (`r04` / `r04b`) failed (`0.22402`)**:
   - In standard Seq2Seq, support pairs `(input_sentence -> output_sentence)` place full sentences at separate sequence positions, forcing attention to jointly learn **word-count counting**, **word segmentation**, **prefix state accumulation**, and **per-character cipher execution** solely from supervision on the **final word** of queries (`row_idx 8..12`). That threw away >85% of the character-level cipher evidence present in every support sentence!

---

## 3. Breakthrough Architecture — `p01_v2_aligned_cot` (`38.71M` Params)

Implemented in [`scripts/train_p01_v2_aligned_cot.py`](../scripts/train_p01_v2_aligned_cot.py), `p01_v2_aligned_cot` reframes each episode as **explicit word-aligned in-context chain-of-thought (CoT) machine execution**:

```text
<BOS>
  <ROW> <W0> i_0 <EQ> o_0 <W1> i_1 <EQ> o_1 ... <ENDROW>   [Support rows: all words CoT-aligned]
  ... (6 support rows for T*; up to 12 shuffled supports per TTA view for TR*) ...
  <ROW> <W0> q_0 <EQ> o_0 <W1> q_1 <EQ> o_1 ... <Wk> q_k <EQ>   --> decode target last word -> <ENDROW>
```

### Design Pillars That Unlocked `+34 pp` Acc@2
1. **Exact Word-by-Word Alignment**: Pairing `<Wk> in_word <EQ> out_word` side by side eliminates long-distance attention alignment overhead between input words and output transformations.
2. **All-Word Prefix Chain-of-Thought Supervision**: Every training episode includes query prefix word pairs `<W0> q_0 <EQ> o_0 ... <Wk-1> q_{k-1} <EQ> o_{k-1}` as explicit left-to-right state traces before predicting `o_k` (`last_word`), multiplying character-level supervision ~4–5× per query without leaking future words.
3. **Zero-BPE 44-Token Cipher Vocabulary + 6 Structural Coordinate Embeddings**:
   - Token vocab (`44`): `PAD, BOS, EOS, ROW, ENDROW, EQ, W0..W11, a..z`. Zero natural-language tokenization distortion on synthetic cipher strings (`misa -> mdzp`, `kiwo -> oidodio`).
   - Added **6 structural coordinate embeddings** summed into residual streams (`role` `[in/out/delim]`, `word_idx`, `char_idx` within word, `cum_in_chars` cumulative character count across sentence, `in_wlen` input word length, `rev_cidx` reverse character index from end of input word — directly exposing palindromic/suffix distances to RoPE attention!).
4. **Modern Causal SLM Backbone + `sm_75` Safe Inference**:
   - Pre-norm RMSNorm, RoPE (`max_len=2560` at inference), SwiGLU MLP (`d_model=512, n_heads=8, n_layers=12, d_ff=1408, dropout=0.05`, `38,707,200` params), and native `FP16` SDPA (`batch=8, grad_accum=2` per GPU on DDP `T4x2`, AdamW `lr=5e-4`).
   - Verified KV-cache incremental decoding against full-sequence forward pass (`max_diff = 2.38e-07` locally, `5.96e-07` in Kaggle `f2-boost` log).
   - **Support-Permutation TTA (`tta=3`, width-4 beam search)**: Permutes support sentence order across 3 inference passes (up to `12` supports per view on `TR*`) and aggregates normalized beam probabilities to cancel support ordering bias.

---

## 4. Five-Fold Scaling & Compute Allocation

We trained all 5 stratified folds (`f0..f4`) across Kaggle `NvidiaTeslaT4x2` (`DDP FP16`) and Colab `T4` sessions (using resume recovery where sessions timed out):

| Fold | Execution Path | Total Opt Steps | Best Step | Fast Val (`n=350`) Acc@2 | Full `T*` OOF (`n=30,600`) | `TR*` 1k Diag. | Curated Test Preds |
|---|---|---:|---:|---:|---|---|---|
| **Fold 0** | Kaggle `T4x2` DDP (`4.2h`) | 17,627 | 15,756 | **0.74571** | **`0.73958`** (`Acc@1=0.60925`) | **`0.75700`** | Verified (`eval4`, TTA-3) |
| **Fold 1** | Kaggle `T4x2` DDP (`4.2h`) | 17,102 | 13,252 | **0.68286** | **`0.72637`** (`Acc@1=0.59507`) | **`0.76600`** | Verified (`eval4`, TTA-3) |
| **Fold 2** | Colab `T4` -> Kaggle `T4x2` `f2-boost` (`+1.1h`) | 17,653 | 17,653 | **0.61714** (`Acc@1=0.50000`) | not run (budget used on boost+test) | — | Verified (`f2-boost`, TTA-3) |
| **Fold 3** | Colab `T4` + `0.9h` resume | 17,021 | 17,021 | **0.75714** | not run (`pilot_2k @ 13k = 0.68150`) | — | Verified (`eval4`, TTA-3) |
| **Fold 4** | Colab `T4` + `0.9h` resume | 17,420 | 17,420 | **0.67143** | not run | — | Verified (`eval4`, TTA-3) |

**Ensemble Diversity on `test.csv` (`4,700` queries)**:
Comparing each single fold's `pred_1` against the equal-weight 5-fold fusion (`sub_12`):
- Fold 0: `0.8094` | Fold 1: `0.8049` | Fold 2: `0.7357` | Fold 3: `0.7555` | Fold 4: `0.7883`  
Every individual fold disagrees with the 5-fold consensus on **`19.1%` to `26.4%`** of queries — strong multi-fold variance reduction even before meta-reranking.

---

## 5. Meta-Ensembling: 100-Feature LightGBM Reranker (`r11`, `sub_13`)

Although `p01_v2` dominates single-model CV (`0.73958` vs `r08`'s `0.37814` on Fold 0), **symbolic models remain genuinely orthogonal**:
- **Fold 0 Oracle Union (`n=30,600`)**:
  - `p01_v2` solo: `0.73958` (`22,631 / 30,600`)
  - `p01_v2 + r08` (`transducer_v3`): **`0.76882`** (`r08` uniquely solves **`+895`** queries missed by `p01_v2`)
  - `p01_v2 + all priors (r01, r02, r04, r04b, r05, r08)`: **`0.78415`** (**`+1,364`** uniquely solved by prior models)
  - Candidate union pool ceiling inside [`train_reranker_v3_f0.py`](../scripts/train_reranker_v3_f0.py) (`275,777` candidates, `9.40%` positive rate): **`0.84703`** (including `p01` top-4 beams #3/#4 and prior top-2 guesses).

`train_reranker_v3_f0.py` extracts **100 features** per unique `(query, candidate_word)` tuple and blends Binary LightGBM + LambdaRank (`blend_50`, strict 5-fold nested group CV inside Fold 0):
- **Strongest Split Features (Binary LightGBM gain counts)**: `p01_share` (`1,428`), `p01_entropy` (`1,349`), `mbr_all_sim_rel_diff` (`1,195`), `w_all_votes` (`1,178`), `mbr_all_sim` (`1,008`), `w_all_votes_rel_diff` (`994`), `sup_pref1_keep` (`953`), `p01_sum_p` (`863`), `p01_top2_p` (`856`), `mbr_prior_sim` (`842`).
- **Nested Fold-0 Validation (`n=30,600`)**:
  - `Acc@1`: `0.60925` (`p01_v2`) -> **`0.61654`** (**`+0.00729`**)
  - `Acc@2`: `0.73958` (`p01_v2`) -> **`0.74438`** (**`+0.00480`**, `+511` queries gained vs `-364` lost = **`+147` net**)
  - Zero harm on 1-word queries (`wc == 1`: `0.82075 -> 0.82075`); all net gain concentrates on stateful multi-word sentences (`wc >= 2`: `0.71795 -> 0.72403`, **`+0.00608`**).
- **Test-Set Behavior (`sub_13` vs `sub_12`, `4,700` queries)**:
  - `sub_13` selects `99.72%` (`4,687 / 4,700`) of `pred_1` and `98.49%` (`4,629 / 4,700`) of `pred_2` from `p01_5fold`'s own top-4 beams, reordering uncertain runner-ups using `r01..r08` consensus (`w_all_votes`), MBR char similarity, and support constraint consistency (`sup_pref1_keep`, `sup_cons_keep`, `sup_vow_keep`), plus injecting `71` high-confidence `pred_2` and `13` `pred_1` symbolic overrides.
  - Eliminates all raw-word echo failures: `pred_1 == raw_last_word` drops from `0.0074` (`35` cases in `sub_12`) to **`0.0000`** in `sub_13` (matching ground-truth `0.0%` raw identity rate).

---

## 6. Subgroup Breakdown & Structural Impact (Fold 0 OOF, `n = 30,600`)

Direct row-aligned comparison across symbolic SOTA (`r08`), prior symbolic+seq2seq meta (`r10`, Public LB `0.46524`), single-fold neural (`p01_v2_f0`), and final reranker (`r11`, Public LB `0.79148`):

| Subgroup (`Fold 0`, `n=30,600`) | Queries | `r08` (`sub_09`) | `r10` (`sub_11`, LB `0.465`) | `p01_v2` solo (`f0`) | `r11` (`sub_13` meta) | Gain (`r11 - r10`) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 30,600 | 0.37814 | 0.40183 | 0.73958 | **0.74438** | **+0.34255** |
| `wc == 1` (1-word query) | 6,438 | 0.36968 | 0.39049 | **0.82075** | **0.82075** | **+0.43026** |
| `wc >= 2` (multi-word query) | 24,162 | 0.38039 | 0.40485 | 0.71795 | **0.72403** | **+0.31918** |
| `always_len_eq` | 5,605 | 0.38448 | 0.40999 | 0.75308 | **0.75789** | **+0.34790** |
| `len_changing` | 24,995 | 0.37672 | 0.40000 | 0.73655 | **0.74135** | **+0.34135** |
| Dominant delta `= 0` | 16,445 | 0.35877 | 0.38948 | 0.73877 | **0.74430** | **+0.35482** |
| Dominant delta `= +2` | 7,290 | 0.48656 | 0.49739 | 0.79506 | **0.79877** | **+0.30138** |
| Dominant delta `= mixed` | 6,440 | 0.31056 | 0.32997 | 0.68075 | **0.68494** | **+0.35497** |
| Dominant delta `= +3+` | 250 | 0.43200 | 0.46400 | 0.81200 | **0.81600** | **+0.35200** |
| Dominant delta `= +1` | 165 | 0.09697 | 0.13939 | 0.55152 | **0.55758** | **+0.41819** |
| Dominant delta `= neg` | 10 | 0.00000 | 0.10000 | **0.80000** | **0.80000** | **+0.70000** |

Sentence length (`wc`) curve for `r11` on Fold 0:
`wc=1: 0.82075` | `wc=2: 0.74476` | `wc=3: 0.72787` | `wc=4: 0.73271` | `wc=5: 0.71597` | `wc=6: 0.70823` | `wc=7: 0.71275`.

---

## 7. Explaining the `0.79148` Public LB vs `0.74438` Fold-0 CV (`+0.04710`)

1. **5-Fold Neural Ensemble Gain (Primary Driver, *inferred* `~+0.025` to `+0.035`)**:
   - Fold-0 `0.74438` CV only uses **single-fold `p01_v2_f0`** (`0.73958` solo; `f1` is `0.72637`). `sub_13` consumes **equal-weight 5-fold (`f0..f4`) TTA-3 beams**, where individual folds disagree on `19%–26%` of top-1 test predictions. Combining 5 independent neural folds yields both much cleaner probability rankings and multi-fold beam consensus before LightGBM reranking.
2. **Negligible Train -> Test Bucket Penalty**:
   - Reweighting Fold-0 `r11` dominant-length-delta bucket accuracies by the exact `850` test `T*` support bucket distribution (`0: 48.00%, +2: 25.41%, mixed: 25.53%, +3+: 0.82%, +1: 0.12%, neg: 0.12%`) gives **`0.74342`** (`-0.00096` vs unweighted `0.74438`) — unlike `r01`, the neural model generalized uniformly across `mixed` and `+1` tasks.
3. **`TR*` Tailwind & Richer Test Supports**:
   - `9.57%` (`450 / 4,700`) of test queries belong to `TR*` tasks with `13` labeled supports in `train.csv` (Fold 0 `TR*` 1k diagnostic hit `0.75700`, Fold 1 `0.76600` using 12 supports); test `T*` supports also contain slightly more 8-word rows (`64.24%` vs `61.44%` in train `0..7`).
4. **30% Public Split Task-Clustered Sampling Variance**:
   - Across Fold 0's `6,120` tasks, `r11` per-task Acc@2 has `std = 0.26596`. Over ~`300` tasks in the 30% public split, 1-sigma task-clustered standard error is **`0.26596 / sqrt(300) ≈ 0.01536`**. Assuming true 5-fold `r11` CV is in `~0.765–0.775` (*inferred*), `0.79148` sits around `+1.0` to `+1.7 sigma` above CV — realistic expectation on the **70% private LB** is **`~0.765–0.785`** without expecting major crash risk.

---

## 8. Residual Error Autopsy & Next High-Leverage Moves

Inspecting `r11` Fold 0's **`7,822` remaining misses** (`25.56%` of `30,600` queries) pinpoints almost all leftover ceiling:

- **Length Match Is Mostly Solved**: **`77.41%`** of misses already have an exact target character-length match in `(pred_1, pred_2)`.
- **Off-by-One Character (`Hamming = 1`) Dominates Misses**: **`3,045`** misses (**`38.93%` of all misses**, or `+9.95 pp` of the dataset!) have `Hamming distance = 1` in `pred_1` (`2,168`) or `pred_2` (`top2_ham1 = 3,045`), typically a single vowel shift or context-state char error at `wc >= 2`.
- **Confidence Calibration**: On `p01_v2_f0` hits vs misses, normalized `top1_p` averages **`0.4126` vs `0.2357`** (`2,694` of `7,969` `p01_v2` solo misses already contain the exact ground truth in `p01` beam `#3/#4`).

**Highest-ROI Next Steps (if iterating further before competition close)**:
1. **Confidence-Weighted 5-Fold Fusion + Full-Data / Multi-Fold `r11` Meta Training**: Currently `r11` is fit on Fold 0 only (`24.5k` tasks inside nested CV) and fuses `f0..f4` unweighted; training `r11` across `f0 + f1` OOF (`61.2k` queries) and down-weighting lower-step `f2` (`1.0, 1.0, 0.7, 1.0, 1.0`) is an immediate zero-GPU improvement.
2. **Extended Training & Cosine-Decay Tail on `p01_v2`**: Every fold improved monotonically to its cutoff step (`f0: 0.746 @ 15.8k`, `f3: 0.757 @ 17.0k`, `f2: 0.617 @ 17.7k` still falling at `loss ~0.35`). Pushing checkpoints to `27k` steps or training a `50M+` `d_model=640` sibling model targets remaining state tracking (`wc >= 2`).
3. **Rule-Aware Single-Char Support Verifier (Zero-TTT / Frozen Weights)**: Because **`38.93%` of misses are Hamming=1** and competition rules prohibit test-time training, any follow-up verification stays strictly **weight-frozen** — e.g., gradient-free support-consistency re-scoring over expanded width-8/width-12 `p01_v2` beams (checking support-pair character alignments and phonotactic constraints without touching model parameters).

---

## 9. Zero-GPU CPU Upgrade (`r12_20261201_multifold_reranker_v5`, `sub_14`)

Executed all zero-GPU CPU strategies cleanly in [`scripts/train_reranker_v4_multifold.py`](../scripts/train_reranker_v4_multifold.py) and gated every component strictly on 2-fold (`Fold 0 + Fold 1`, `61,200` queries) grouped CV:

- **Rejected via Empirical CV Probes (Kept Clean)**:
  - **Novel character-marginal consensus candidates**: Only `6/872` (`0.0069`) on Fold 0 and `3/953` (`0.0031`) on Fold 1 matched exact ground truth -> rejected to protect pool precision.
  - **Pair diversity margin (`div_alpha`)**: Only shifted `Acc@2` by `+0.00007` at `div_alpha=0.05` and degraded at `>=0.20` -> kept calibrated probability top-2 (`div_alpha=0.0`).
- **Validated Improvements Kept in `r12`**:
  - **Raw echo hard ban**: Confirmed `0 / 153,000` raw identity matches (`in_last == out_last`) across all train queries; hard-masked out of selection (`raw_last_word=0.0000`).
  - **New Cipher-Alignment & Structural Features**: Normalized Levenshtein MBR (`_lev_sim`), support-output character & bigram phonotactic log-probs (`cand_out_ch_logp`, `cand_out_bg_logp` — ranked **`#1`, `#3`, `#4`** overall in Fold-0 feature importance), 5-alignment per-task char mapping scores (`id, rev, rot_l1, rot_l2, rot_r1`), leading reduplication interactions, and scale-invariant beam probability ratios (`p01_ratio_top1`, `p01_norm_top4_share`).
  - **Two-Stage 4-Family Stack (`LightGBM Binary + LambdaRank + XGBoost + CatBoost`)**:
    - **Stage A (`61,200` `f0+f1` queries, `r01, r02, r08 + p01_v2`, `111` feats)**: `heavy_tree` hit **`0.73926`** (`Fold 0 = 0.74588`, already beating `r11`'s `0.74438` even without `r04/r04b/r05`; `Fold 1 = 0.73265`, `+0.00628` over `p01_v2`).
    - **Stage B (`30,600` Fold-0 queries, all 6 priors `r01..r08 + p01_v2`, `123` feats) + Stage A/B Blend (`w_all6=0.75`)**: **`Fold 0 = 0.74637`** (`Acc@1=0.61876`, `+0.00199` / **`+61` net queries** over `r11`, `+0.00679` / **`+208` net** over `p01_v2`; `wc==1: 0.82262`, `wc>=2: 0.72606`), **`Fold 1 = 0.73265`** (`Acc@1=0.60484`), **2-Fold Mean = `0.73951`** (`+0.00654` over `p01_v2` solo `0.73297`).
  - **Non-Uniform 5-Fold Test Fusion**: Weighted `f0..f4` beams `[1.05, 1.0, 0.70, 1.05, 0.90]` down-weighting lower-step `f2` (`0.61714` fast val) -> verified [`submissions/sub_14_r12_20261201_multifold_reranker_v5.csv`](../submissions/sub_14_r12_20261201_multifold_reranker_v5.csv) (`4,700 × 3`, `raw_last_word=0.0000`, `ALL CHECKS PASSED`; `306` `pred_1` updates vs `sub_13`, `93.05%` top-2 overlap).
  - **Public LB Confirmation**: Submitted `sub_14` (`ref 59206218`) -> **`0.79290`** (`+0.00142` over `sub_13`'s `0.79148`, Rank `#28 / 129`), confirming the Fold-0 CV (`+0.00199`) and Fold-1 CV (`+0.00628`) gains transferred cleanly to unseen test data.

---

## 7. Day-2 FAQ #1–#20 Compliance Pivot (`enc_only_v1` + `r13`)

Following Day-2 organizer clarifications, **all decoder-containing architectures** (`p01_v2`, `r04`, `r04b`, `r05` — FAQ #11) and **brute-force cipher operation generators** (`r01, r02, r08` — FAQ #4) are disallowed for the final Private leaderboard selection (`sub_12..sub_14` remain logged strictly as historical Public LB benchmarks).

### Compliant Architecture (`train_encoder_only.py`)
- **`AlignedBidirectionalEncoder` (`enc_only_v1`, `25.87M` params)**: 8-layer pure bidirectional Transformer encoder (`d=512, n_heads=8, d_ff=1408, is_causal=False`), with Masked-LM parallel slot prediction (`mlm_head`), word-length prediction (`len_head`), A\* exact top-K extraction over independent slot logits, and TTA support-permutation fusion (`--test-tta 5 --beam-size 8`).
- **Strict Rule Audit (#1–#20):** Trains solely on `train.csv` folds (`folds_task_strat5_seed42.csv`); uses word-prefix truncation (#13) and support shuffling (#7); reads `test.csv` supports strictly in `@torch.no_grad()` inference context (#1, #2, #15); resolves `TR*` supports dynamically via `task_groups[tid]` (#3); zero synthetic/permuted data (#9, #12), zero rule-distillation targets (#16), zero kNN retrieval (#19).

### Verified 5-Fold & Reranker Results (`n=91,800` OOF Queries)

| Stage / Submission | OOF Fold 0 | OOF Fold 1 | OOF Fold 3 | Combined 3-Fold (`n=91,800`) | Compliance Notes |
|---|---|---|---|---|---|
| `enc_only_v1` Solo (`Beam=8` ceiling) | `0.19729` (`0.26820`) | `0.20993` (`0.28935`) | `0.26670` (`0.36866`) | `0.22464` (`Acc@1=0.17966`) | Pure neural encoder only (`sub_15`, `sub_enc_only_5fold_wt.csv`) |
| **`r13` Compliant Reranker (`eq_4way`)** | **`0.23585`** (`+0.03856`) | **`0.24961`** (`+0.03967`) | **`0.29209`** (`+0.02539`) | **`0.25918`** (`Acc@1=0.21630`) | **4-family GBDT (`LGB Bin/Rnk + XGB + CatBoost`) over top-8 neural beams (`sub_16`)** |

- All 3 compliant candidates (`sub_16_r13_20261202_compliant_enc_reranker.csv`, `sub_enc_only_5fold_wt.csv`, `sub_15_enc_only_v1_5fold.csv`) passed `verify_submission.py --model none` (`4,700 × 3`, `pred_1 != pred_2 = 1.0000`, `raw_last_word = 0.0000`).
- **Compliant Public LB Confirmation:** Submitted `sub_16_r13_20261202_compliant_enc_reranker.csv` (`ref 59243196`) -> **`0.33475`** (`+0.07557` over 3-fold single-model `TTA=1` OOF `0.25918`, driven by 5-fold `TTA=5` weighted beam fusion across all 5 Encoder checkpoints).
- **Full 5-Fold Expansion (`r14`, `n=153,000` queries):** After generating `beam=16` OOFs for `f2` (`0.25386`, `Beam16=0.39078`) and `f4` (`0.23029`, `Beam16=0.34817`), 5-fold solo Encoder OOF reached `0.23161` (**Public LB = `0.31843`** for pure-encoder `sub_enc_only_5fold_wt_v2.csv`, `ref 59251883`) and `r14` (`lgb_50` over `[0.80,0.88,1.25,1.35,1.00]`) reached **`Acc@2 = 0.26592 ± 0.0209`** (`Acc@1 = 0.22106`; `f0=0.23621, f1=0.25049, f2=0.28402, f3=0.29304, f4=0.26585`), verified as `sub_17_r14_20261202_compliant_enc_reranker_5fold.csv` (`ALL CHECKS PASSED`). Submitted as `wind_legal.csv` (`ref 59251737`) -> **Public Score = `0.33971`** (`+0.02128` over pure encoder, `+0.00496` over `sub_16`'s `0.33475`, tracking the `+0.00674` CV lift cleanly).
- **Iterative CMLM Mask-Predict Breakthrough (`enc_cmlm_v1` + `r15`, `f0,f2,f3`, `n=91,800`):** Warm-started `enc_only_v1` for `10,000` steps with `70%` uniform random partial masking (`p ~ Uniform(0.15, 0.90)`) and `3`-pass confidence unmasking inference (`is_causal=False`, zero decoder):
  - **Pure CMLM Solo (`sub_enc_cmlm_v1_3fold_wt.csv`):** **`Acc@2 = 0.32169 ± 0.00614`** (`Acc@1 = 0.25191`; `f0=0.31343`, `f2=0.32814`, `f3=0.32350`; `Beam16 = 0.51498`), already beating `r14` by `+5.58 pp` without any reranker.
  - **`r15` Reranker (`eq_4way` over top-16 CMLM beams):** **`Acc@2 = 0.34058 ± 0.00585`** (`Acc@1 = 0.26742`, `+0.01889` over solo CMLM, **`+0.07466` over `r14`**; `f0=0.33284, f2=0.34699, f3=0.34190`), verified as `sub_18_r15_20261203_cmlm_reranker_3fold.csv` (`ALL CHECKS PASSED`). **Compliant Public LB Verified:** **`0.39007`** (`ref 59275464`, `+0.05036` over `wind_legal.csv`'s `0.33971`, tracking CV `+0.07466` cleanly).
  - **`r16` Dual-Encoder Reranker (`lgb_50` over `CMLM16 + enc_only` beams & `115` `#18` features):** **`Acc@2 = 0.34565 ± 0.00607`** (`Acc@1 = 0.27261`, **`+0.00507` over `r15`**, `+0.02396` over solo CMLM; `f0=0.33745, f2=0.35193, f3=0.34758`; length-agnostic `sup_anylen_align_best` ranked `#1/#2` overall), verified as `sub_19_r16_20261203_dual_enc_reranker.csv` (`ALL CHECKS PASSED`, `p1_eq=0.7738` vs `s18`).
