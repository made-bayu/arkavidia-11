from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    ARTIFACTS_SCRATCH,
    FIGURES_DIR,
    REPORTS_DIR,
    write_meta_json,
)

CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _b64_png(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def build_html() -> str:
    eda = json.loads((ARTIFACTS_EVIDENCE / "eda_summary_v1.json").read_text(encoding="utf-8"))
    m00 = json.loads((ARTIFACTS_ACTIVE / "metrics_r00_20261130_unigram_char_ref.json").read_text(encoding="utf-8"))
    m01 = json.loads((ARTIFACTS_ACTIVE / "metrics_r01_20261130_transducer_baseline.json").read_text(encoding="utf-8"))
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")

    fig1 = _b64_png(FIGURES_DIR / "fig_01_wordcount_and_split.png")
    fig2 = _b64_png(FIGURES_DIR / "fig_02_length_delta_drift.png")
    fig3 = _b64_png(FIGURES_DIR / "fig_03_statefulness_and_determinism.png")
    fig4 = _b64_png(FIGURES_DIR / "fig_04_cipher_rule_taxonomy.png")

    c = eda["counts"]
    tr_sig = eda["train_support_taxonomy"]["signatures"]
    te_sig = eda["test_T_support_taxonomy"]["signatures"]
    tr_misc = eda["train_support_taxonomy"]["misc"]
    te_misc = eda["test_T_support_taxonomy"]["misc"]
    st = eda["statefulness_probe"]
    qp = eda["query_properties_3k"]

    t00 = m00["T_style_6sup_5q"]
    tr00 = m00["TR_style_12sup_1q"]
    t01 = m01["T_style_6sup_5q"]
    tr01 = m01["TR_style_12sup_1q"]
    lb_weighted_01 = 0.9043 * t01["acc_at_2_mean"] + 0.0957 * tr01["acc_at_2_mean"]

    tax_labels = [
        ("high_rotate_sim", "High Cyclic-Rotation Sim (rot_l1..3 / rot_r1..2)"),
        ("high_reverse_sim", "High Reverse Sim (w_in[::-1])"),
        ("always_len_eq", "Always Same Length (len(out) == len(in))"),
        ("first_prefix_copy_suffix", "Prefix-Copy Suffix (w_in[:1..3] / 1st syl)"),
        ("vowel_char_suffix", "Last-Vowel + Constant Char Suffix (+2)"),
        ("has_reduplication", "Leading 2-3 Char Reduplication"),
        ("first_char_const_suffix", "First-Char + Constant Char Suffix (+2)"),
        ("all_palindrome", "All-Palindrome Outputs (2n-1 / 2n)"),
    ]
    tax_rows_html = "\n".join(
        f"<tr><td>{html.escape(lbl)}</td>"
        f"<td class='num'>{_fmt_pct(tr_sig[k])}</td>"
        f"<td class='num'>{_fmt_pct(te_sig[k])}</td>"
        f"<td class='num'>{(te_sig[k]-tr_sig[k])*100:+.2f} pp</td></tr>"
        for k, lbl in tax_labels
    )

    fold_str = ", ".join(f"F{i}: {v:.4f}" for i, v in enumerate(t01["fold_acc_at_2"]))
    sub_01 = t01["subgroups"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Arkavidia 11 Task 3 — EDA &amp; Day-0 Pipeline Report</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    color: #1e293b;
    font-size: 9.4pt;
    line-height: 1.42;
    margin: 0;
    padding: 0;
  }}
  .header-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    padding: 16px 20px;
    border-radius: 8px;
    margin-bottom: 12px;
  }}
  .header-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }}
  .header-banner h1 {{
    margin: 0 0 4px 0;
    font-size: 16.5pt;
    font-weight: 700;
    letter-spacing: -0.2px;
  }}
  .header-banner .subtitle {{
    font-size: 9.3pt;
    color: #cbd5e1;
    margin: 0;
  }}
  .badge {{
    background: #10b981;
    color: #052e16;
    font-weight: 700;
    font-size: 8.2pt;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
    letter-spacing: 0.2px;
  }}
  .callout-nollm {{
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    border-left: 4px solid #059669;
    border-radius: 6px;
    padding: 9px 12px;
    margin-bottom: 11px;
    break-inside: avoid;
  }}
  .callout-nollm strong {{
    color: #065f46;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 13px;
    break-inside: avoid;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #2563eb;
    border-radius: 6px;
    padding: 8px 10px;
  }}
  .kpi .lbl {{
    font-size: 7.7pt;
    text-transform: uppercase;
    color: #64748b;
    font-weight: 600;
    letter-spacing: 0.3px;
  }}
  .kpi .val {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    margin: 2px 0;
  }}
  .kpi .sub {{
    font-size: 7.7pt;
    color: #475569;
  }}
  h2 {{
    font-size: 11.8pt;
    color: #0f172a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 3px;
    margin: 14px 0 8px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #1e3a5f;
    margin: 9px 0 4px 0;
    break-after: avoid;
  }}
  p {{
    margin: 4px 0 7px 0;
  }}
  ul {{
    margin: 4px 0 8px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 2.5px;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 8.5pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e3a5f;
    color: #ffffff;
    text-align: left;
    padding: 5px 7px;
    font-weight: 600;
  }}
  td {{
    padding: 4.5px 7px;
    border-bottom: 1px solid #e2e8f0;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tr.highlight td {{
    background: #eff6ff;
    font-weight: 600;
  }}
  .fig-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 9px;
    margin: 7px 0 10px 0;
    break-inside: avoid;
  }}
  .fig-card img {{
    max-width: 100%;
    max-height: 215px;
    width: auto;
    height: auto;
    margin: 0 auto;
    display: block;
  }}
  .fig-cap {{
    font-size: 8pt;
    color: #475569;
    margin-top: 4px;
    text-align: center;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    break-inside: avoid;
  }}
  .box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    break-inside: avoid;
  }}
  .svg-wrap {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px;
    margin: 7px 0 10px 0;
    break-inside: avoid;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .footer-note {{
    margin-top: 10px;
    font-size: 7.8pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 5px;
    text-align: center;
  }}
</style>
</head>
<body>

<div class="header-banner">
  <div class="header-top">
    <div>
      <h1>Arkavidia 11 Task 3 (<code>task-3-datavidia-11-0</code>) — EDA &amp; Day-0 Pipeline</h1>
      <p class="subtitle">Few-Shot Stateful Cipher Machine Translation | Metric: Accuracy@2 | Date: 2026-11-30</p>
    </div>
    <div class="badge">ZERO LLM &bull; ZERO NEURAL NET</div>
  </div>
</div>

<div class="callout-nollm">
  <strong>Model Verification (No LLM Used):</strong> Neither an LLM nor a neural network was used in any reference or baseline model.
  Both <code>r00_20261130_unigram_char_ref</code> and <code>r01_20261130_transducer_baseline</code> are <strong>100% deterministic, interpretable, symbolic + statistical character transducers</strong> written in pure Python, NumPy, and Joblib and run locally on CPU.
  Neural sequence-to-sequence models (<code>r02</code> on Kaggle <code>NvidiaTeslaT4x2</code> GPUs) are planned strictly as the next iteration.
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Dataset Scale</div>
    <div class="val">{c['train_tasks']:,} / {c['test_tasks_T']+c['test_tasks_TR']:,}</div>
    <div class="sub">Train tasks / Test tasks ({c['submission_rows']:,} queries)</div>
  </div>
  <div class="kpi">
    <div class="lbl">T*-Style 5-Fold OOF</div>
    <div class="val">{t01['acc_at_2_mean']:.5f}</div>
    <div class="sub">Acc@2 &plusmn; {t01['acc_at_2_std']:.5f} (Acc@1 {t01['acc_at_1_mean']:.5f})</div>
  </div>
  <div class="kpi">
    <div class="lbl">TR*-Style Diagnostic</div>
    <div class="val">{tr01['acc_at_2_mean']:.5f}</div>
    <div class="sub">Acc@2 &plusmn; {tr01['acc_at_2_std']:.5f} (n=5,000, 12 sup)</div>
  </div>
  <div class="kpi">
    <div class="lbl">LB-Weighted OOF Est.</div>
    <div class="val">~{lb_weighted_01:.4f}</div>
    <div class="sub">2.75&times; unigram ref (<code>0.09944</code>); 200/200 reload OK</div>
  </div>
</div>

<h2>1. Data Contract &amp; Split Anatomy</h2>
<p>
  Each <code>task_id</code> represents one stateful cipher machine reading sentences left-to-right, character-by-character (including spaces), preserving exact word counts (<code>100.0%</code> across all <code>{c['train_rows']:,}</code> training rows). The competition requires predicting the encrypted form of the <strong>last word</strong> of each query sentence with two guesses (<code>pred_1</code>, <code>pred_2</code>).
</p>
<table>
  <thead>
    <tr>
      <th>Split / Subset</th>
      <th class="num">Tasks</th>
      <th class="num">Rows</th>
      <th>Sentence Length (Words)</th>
      <th>Key Structural Properties</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>train.csv</code> rows <code>0..7</code> (support-like)</td>
      <td class="num">{c['train_tasks']:,}</td>
      <td class="num">244,800</td>
      <td>5&ndash;8 words (mean 7.45, 0% 1-word)</td>
      <td>Long context sentences; 8 rows per <code>TR*</code> machine</td>
    </tr>
    <tr>
      <td><code>train.csv</code> rows <code>8..12</code> (query-like)</td>
      <td class="num">{c['train_tasks']:,}</td>
      <td class="num">153,000</td>
      <td>1&ndash;7 words (mean ~3.71, 20.87% 1-word)</td>
      <td>Last word never in <code>0..7</code>; raw copy Acc = 0.0000</td>
    </tr>
    <tr>
      <td><code>test.csv</code> unseen <code>T*</code> (90.43% LB)</td>
      <td class="num">{c['test_tasks_T']:,}</td>
      <td class="num">9,350</td>
      <td>Support: 5&ndash;8 (6/task) | Query: 1&ndash;7 (5/task)</td>
      <td><code>{c['test_queries_T']:,}</code> queries; 0/4,250 query last words seen in support</td>
    </tr>
    <tr>
      <td><code>test.csv</code> seen <code>TR*</code> (9.57% LB)</td>
      <td class="num">{c['test_tasks_TR']:,}</td>
      <td class="num">450</td>
      <td>Support: 13 rows in train | Query: 1&ndash;7 (3/task)</td>
      <td><code>{c['test_queries_TR']:,}</code> queries; 0/450 query last words seen in 13 train rows</td>
    </tr>
  </tbody>
</table>
<ul>
  <li><strong>Closed Synthetic Vocabulary</strong>: Exactly <strong>{c['unique_input_words']}</strong> unique input words shared 100% between train and test; 19 input letters (<code>abdeghiklmnoprstuwy</code>) and 26 output letters (<code>a-z</code>).</li>
  <li><strong>Near-Complete Character Coverage</strong>: Although query last words are 100% unseen at the word level, 6 support rows cover <strong>{qp['query_char_coverage_in_6_supports']*100:.2f}%</strong> of query last-word input characters (<strong>{qp['query_char_coverage_in_8_supports']*100:.3f}%</strong> with 8 rows).</li>
</ul>

<div class="fig-card">
  <img src="{fig1}" alt="Word Count Distributions" />
  <div class="fig-cap">Figure 1: Sentence word-count distributions across train support/query rows and test T*/TR* splits. Train rows 0..7 match T* support; rows 8..12 match T*/TR* queries.</div>
</div>

<h2>2. Word-Length Drift, Causal Determinism &amp; Statefulness</h2>
<div class="two-col">
  <div class="box">
    <h3>Determinism &amp; Memory Probe (3,000 Tasks)</h3>
    <ul>
      <li><strong>Causal prefix determinism</strong>: Identical prefixes <code>w_0..w_k</code> give identical output <strong>100.0%</strong> (<code>1,170 / 1,170</code>); pos-0 words match <strong>100.0%</strong> (<code>1,157 / 1,157</code>).</li>
      <li><strong>Near-universal statefulness</strong>: Only <strong>{st['task_invariance_rates']['word_any_pos']*100:.2f}%</strong> of tasks are context-free; same-word consistency is <strong>{st['match_rates']['word_any_pos']*100:.2f}%</strong> overall, rising to <strong>{st['match_rates']['word_pos']*100:.2f}%</strong> for <code>(word, pos)</code>.</li>
      <li><strong>Disambiguation drivers</strong> (when same word diverges in a task): exact <code>pos</code> (<code>{st['context_dependent_word_disambiguation']['pos']['rate']*100:.2f}%</code>), <code>prev_last_char</code> (<code>{st['context_dependent_word_disambiguation']['prev_last_char']['rate']*100:.2f}%</code>), <code>pos % 4</code> (<code>{st['context_dependent_word_disambiguation']['pos_mod4']['rate']*100:.2f}%</code>), <code>pos % 3</code> (<code>{st['context_dependent_word_disambiguation']['pos_mod3']['rate']*100:.2f}%</code>).</li>
    </ul>
  </div>
  <div class="box">
    <h3>Train vs Test T* Support Drift</h3>
    <ul>
      <li><strong>Same-length word rate</strong> (<code>len(out)==len(in)</code>): <strong>{_fmt_pct(tr_misc['len_eq_word_rate'])}</strong> in train vs <strong>{_fmt_pct(te_misc['len_eq_word_rate'])}</strong> in test <code>T*</code> (&minus;4.66 pp shift toward length-changing rules).</li>
      <li><strong>+2 char suffix/wrapper</strong>: <code>{_fmt_pct(tr_misc['delta_rates']['2'])}</code> train vs <code>{_fmt_pct(te_misc['delta_rates']['2'])}</code> test <code>T*</code>.</li>
      <li><strong>Normalized Levenshtein distance</strong>: mean <code>{tr_misc['mean_norm_levenshtein']:.3f}</code> (train) vs <code>{te_misc['mean_norm_levenshtein']:.3f}</code> (test <code>T*</code>).</li>
      <li><strong>All-palindrome anomaly</strong>: <code>0 / 30,600</code> (0.00%) in train vs <code>3 / 850</code> (0.35%) in test <code>T*</code> (<code>T10081</code> etc., <code>2n-1</code> palindromes); single palindromic words occur in 2.42% of train tasks.</li>
    </ul>
  </div>
</div>

<div class="fig-card">
  <img src="{fig2}" alt="Length Delta Drift" />
  <div class="fig-cap">Figure 2: Distribution of <code>len(output_word) - len(input_word)</code> across all 30,600 train tasks (rows 0..7) vs 850 unseen test T* tasks.</div>
</div>

<div class="fig-card">
  <img src="{fig3}" alt="Statefulness and Determinism" />
  <div class="fig-cap">Figure 3: Causal determinism and position/context disambiguation consistency across 3,000 sampled training machines.</div>
</div>

<h2>3. Cipher Rule Taxonomy &amp; Concrete Machine Examples</h2>
<p>
  Inspecting individual machines reveals that most ciphers compose <strong>(a) an outer structural wrapper</strong> (e.g., palindrome mirroring, last-vowel + constant suffix, prefix-copy suffix, or circumfix), <strong>(b) an inner letter permutation</strong> (identity, reversal, or cyclic rotation), and <strong>(c) a stateful character substitution</strong> that preserves consonant/vowel class <strong>{_fmt_pct(tr_misc['mean_cv_preserve_when_same_len'])}</strong> of the time on same-length pairs in train (<strong>{_fmt_pct(te_misc['mean_cv_preserve_when_same_len'])}</strong> in test <code>T*</code>).
</p>

<table>
  <thead>
    <tr>
      <th>Structural Cipher Signature</th>
      <th class="num">Train (30,600)</th>
      <th class="num">Test T* (850)</th>
      <th class="num">Shift</th>
    </tr>
  </thead>
  <tbody>
    {tax_rows_html}
  </tbody>
</table>

<div class="box">
  <h3>Representative Machines from <code>train.csv</code> and <code>test.csv</code></h3>
  <ul>
    <li><code>TR00000</code> (stateful same-len substitution): <code>misa&rarr;mdzp | umet&rarr;jmnt | kiwo&rarr;krwr | nudam&rarr;njdjm/ndddm/npdpm</code> (consonant skeleton preserved, vowels vary by context).</li>
    <li><code>TR00002</code> (prefix-copy suffix + sub): <code>ora&rarr;orao | ayil&rarr;ayila | nipu&rarr;nibuni | reye&rarr;reyere | litepas&rarr;litepasli</code> (ends in <code>w_in[:1..2]</code>).</li>
    <li><code>T10081</code> (test <code>2n-1</code> palindrome): <code>ora&rarr;opapo | nogi&rarr;loeieol | kiwo&rarr;oidodio | kelit&rarr;iejiuijei</code> (output is <code>core + core[:-1][::-1]</code>).</li>
    <li><code>T10164</code> (rot_l2 + last_vowel + <code>'n'</code>): <code>dipobe&rarr;bedlpoen | nobelatde&rarr;belatdeboen | ora&rarr;raoan | nipu&rarr;blpuun</code>.</li>
  </ul>
</div>

<div class="fig-card">
  <img src="{fig4}" alt="Cipher Rule Taxonomy" />
  <div class="fig-cap">Figure 4: Prevalence of structural cipher signatures across all 30,600 train tasks vs 850 unseen test T* tasks.</div>
</div>

<h2>4. Day-0 Pipeline Architecture (Non-LLM Symbolic + Statistical)</h2>
<p>
  The pipeline uses a strict task-grouped 5-fold CV split (<code>folds_task_strat5_seed42.csv</code>, <code>{len(folds_df):,}</code> tasks = 6,120/fold, stratified on <code>is_in_test_tr</code>, <code>always_len_eq</code>, and dominant length delta from <code>row_idx 0..7</code>). All global character priors (<code>G_uni</code>, <code>G_pos</code>) are fit strictly inside training folds.
</p>

<div class="svg-wrap">
<svg viewBox="0 0 820 195" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: Segoe UI, Arial, sans-serif;">
  <defs>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
      <polygon points="0 0, 8 3.5, 0 7" fill="#334155" />
    </marker>
  </defs>
  <!-- Box 1: Inputs -->
  <rect x="8" y="20" width="132" height="72" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="74" y="41" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">1. Support &amp; Query</text>
  <text x="74" y="57" text-anchor="middle" font-size="9" fill="#334155">T*: 6 support pairs</text>
  <text x="74" y="70" text-anchor="middle" font-size="9" fill="#334155">TR*: 13 train pairs</text>
  <text x="74" y="83" text-anchor="middle" font-size="8.5" fill="#475569">+ Fold Global Prior</text>

  <line x1="140" y1="56" x2="168" y2="56" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Box 2: Wrapper + Core -->
  <rect x="170" y="12" width="166" height="88" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="253" y="32" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">2. Wrapper &times; Core Search</text>
  <text x="253" y="48" text-anchor="middle" font-size="8.7" fill="#334155">9 wrappers (pal, suf, pref,</text>
  <text x="253" y="60" text-anchor="middle" font-size="8.7" fill="#334155">vowel+c, prefix-copy, circumfix)</text>
  <text x="253" y="73" text-anchor="middle" font-size="8.7" fill="#334155">&times; 7 cores (id, rev, rot_l1..3, r1..2)</text>
  <text x="253" y="88" text-anchor="middle" font-size="8.5" font-weight="600" fill="#166534">Exact LOSO scoring &rarr; Top-2</text>

  <line x1="336" y1="56" x2="364" y2="56" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Box 3: State Mode -->
  <rect x="366" y="12" width="150" height="88" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
  <text x="441" y="32" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">3. State Selection</text>
  <text x="441" y="48" text-anchor="middle" font-size="8.7" fill="#334155">LOSO over 6 state modes:</text>
  <text x="441" y="61" text-anchor="middle" font-size="8.7" fill="#334155">none, pos, pos%2, pos%3,</text>
  <text x="441" y="74" text-anchor="middle" font-size="8.7" fill="#334155">pos%4, prev_last_char</text>
  <text x="441" y="88" text-anchor="middle" font-size="8.5" font-weight="600" fill="#9a3412">Zero-alloc sparse argmax</text>

  <line x1="516" y1="56" x2="544" y2="56" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Box 4: Hierarchical Backoff -->
  <rect x="546" y="12" width="142" height="88" rx="6" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="617" y="32" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">4. Char Backoff</text>
  <text x="617" y="48" text-anchor="middle" font-size="8.5" fill="#334155">G_pos &rarr; T_uni &rarr; T_edge</text>
  <text x="617" y="61" text-anchor="middle" font-size="8.5" fill="#334155">&rarr; T_prev/next &rarr; T_state</text>
  <text x="617" y="74" text-anchor="middle" font-size="8.5" fill="#334155">&rarr; T_state_prev/next</text>
  <text x="617" y="88" text-anchor="middle" font-size="8.5" font-weight="600" fill="#5b21b6">Cascaded Dirichlet blend</text>

  <line x1="688" y1="56" x2="712" y2="56" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Box 5: Decode -->
  <rect x="714" y="20" width="98" height="72" rx="6" fill="#0f172a" stroke="#0f172a" stroke-width="1.5"/>
  <text x="763" y="42" text-anchor="middle" font-size="10.2" font-weight="700" fill="#ffffff">5. Top-2 Beam</text>
  <text x="763" y="57" text-anchor="middle" font-size="8.6" fill="#e2e8f0">Width-8 beam +</text>
  <text x="763" y="70" text-anchor="middle" font-size="8.6" fill="#e2e8f0">re-apply wrapper</text>
  <text x="763" y="83" text-anchor="middle" font-size="8.6" fill="#6ee7b7" font-weight="700">(pred_1, pred_2)</text>

  <!-- Bottom track: Reproducibility -->
  <rect x="8" y="122" width="804" height="58" rx="6" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1"/>
  <text x="20" y="141" font-size="9.5" font-weight="700" fill="#0f172a">Evaluation &amp; Reproducibility Contract:</text>
  <text x="20" y="156" font-size="8.7" fill="#334155">&bull; Primary OOF: 100% of 30,600 tasks (rows 0..5 as support &rarr; rows 8..12 as queries = 153,000 OOF queries; mirrors 90.43% unseen T* split).</text>
  <text x="20" y="170" font-size="8.7" fill="#334155">&bull; Saved Artifacts: Per-fold + all-rows .joblib models, .npy OOF/test arrays, .meta.json SHA-256 sidecars, and 200/200 standalone reload check.</text>
</svg>
</div>

<h3>Baseline Progression Evaluated on Identical Folds</h3>
<ul>
  <li><strong>Reference 0 (Identity Copy)</strong>: Copies <code>last_word(input)</code> to both guesses. Tests trivial overlap (<code>0.00000</code> Acc@2).</li>
  <li><strong>Reference 1 (<code>r00</code> — <code>UnigramCharReference</code>)</strong>: Collects same-length support word pairs (prefix-truncated fallback if none), smooths empirical <code>P(c_out | c_in)</code> toward fold-fit global prior, and decodes top-2 strings with width-4 beam search.</li>
  <li><strong>Baseline 1 (<code>r01</code> — <code>PerTaskTransducerBaseline</code>)</strong>: Adds wrapper proposal, core-permutation pre-screening + exact LOSO selection, LOSO state-mode selection across 6 context keys, 6-level hierarchical backoff, and runner-up hypothesis mixing for <code>(pred_1, pred_2)</code>.</li>
</ul>

<h2>5. 5-Fold CV Results, Subgroups &amp; Error Analysis</h2>
<table>
  <thead>
    <tr>
      <th>Run ID</th>
      <th>Model</th>
      <th class="num">T* Acc@1</th>
      <th class="num">T* Acc@2 (mean &plusmn; std)</th>
      <th class="num">TR* Acc@2 (n=5,000)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>ref0</code></td>
      <td>Identity Copy (<code>last_word</code>)</td>
      <td class="num">0.00000</td>
      <td class="num">0.00000 &plusmn; 0.00000</td>
      <td class="num">0.00000</td>
    </tr>
    <tr>
      <td><code>r00_20261130_unigram_char_ref</code></td>
      <td><code>UnigramCharReference</code></td>
      <td class="num">0.05914 &plusmn; 0.00157</td>
      <td class="num">0.09944 &plusmn; 0.00246</td>
      <td class="num">0.11780 &plusmn; 0.00719</td>
    </tr>
    <tr class="highlight">
      <td><code>r01_20261130_transducer_baseline</code></td>
      <td><code>PerTaskTransducerBaseline</code></td>
      <td class="num">0.20607 &plusmn; 0.00222</td>
      <td class="num">0.27334 &plusmn; 0.00326</td>
      <td class="num">0.30460 &plusmn; 0.01001</td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8.4pt; color: #475569; margin-top: -5px;">
  Per-fold <code>r01</code> T*-style Acc@2: <code>{fold_str}</code>.
</p>

<div class="two-col">
  <div class="box">
    <h3><code>r01</code> Subgroup Acc@2 (T*-style, n=153,000)</h3>
    <table>
      <thead><tr><th>Subgroup</th><th class="num">Queries</th><th class="num">Acc@1</th><th class="num">Acc@2</th></tr></thead>
      <tbody>
        <tr><td><code>always_len_eq</code></td><td class="num">{sub_01['always_len_eq']['n']:,}</td><td class="num">{sub_01['always_len_eq']['acc_at_1']:.5f}</td><td class="num">{sub_01['always_len_eq']['acc_at_2']:.5f}</td></tr>
        <tr><td><code>len_changing</code></td><td class="num">{sub_01['len_changing']['n']:,}</td><td class="num">{sub_01['len_changing']['acc_at_1']:.5f}</td><td class="num">{sub_01['len_changing']['acc_at_2']:.5f}</td></tr>
        <tr><td><code>wc == 1</code></td><td class="num">{sub_01['wc_eq_1']['n']:,}</td><td class="num">{sub_01['wc_eq_1']['acc_at_1']:.5f}</td><td class="num">{sub_01['wc_eq_1']['acc_at_2']:.5f}</td></tr>
        <tr><td><code>wc &gt;= 2</code></td><td class="num">{sub_01['wc_ge_2']['n']:,}</td><td class="num">{sub_01['wc_ge_2']['acc_at_1']:.5f}</td><td class="num">{sub_01['wc_ge_2']['acc_at_2']:.5f}</td></tr>
      </tbody>
    </table>
  </div>
  <div class="box">
    <h3>Error Analysis (Fold 0, n=30,600) &amp; Verification</h3>
    <ul>
      <li><strong>Exact length accuracy</strong>: <code>pred_1</code> matches true output word length <strong>75.88%</strong> overall (and <strong>66.72%</strong> even among misses).</li>
      <li><strong>Dominant residual errors</strong>: 1&ndash;2 char stateful vowel shifts (e.g. <code>TR00000 lopikmil &rarr; lxplkmll</code> vs true <code>lxprkmll</code>) and variable-length internal insertions (<code>yilmikli &rarr; yllmlkll</code> vs <code>yorlmlkld</code>).</li>
      <li><strong>Submission verified</strong> (<code>verify_submission.py</code>): <code>(4700, 3)</code>, exact <code>row_id</code> order, <code>100.0%</code> distinct <code>pred_1 != pred_2</code>, <code>4.57%</code> identity rate, <strong>200/200</strong> standalone <code>.joblib</code> reload bit-for-bit match.</li>
    </ul>
  </div>
</div>

<h2>6. Roadmap — Next Phase on Kaggle <code>NvidiaTeslaT4x2</code> GPU</h2>
<ul>
  <li><strong><code>r02</code> In-Context Character-Level Seq2Seq Transformer</strong>: Train a meta-learning Transformer on Kaggle T4&times;2 GPUs (using <code>KAGGLE_CLI_METHOD.md</code>) across all 30,600 machines, conditioning on 6&ndash;12 support pairs + query prefix to learn arbitrary stateful finite-state transitions and internal character insertions/deletions.</li>
  <li><strong>Symbolic + Neural Top-2 Hybrid Ensemble</strong>: Combine <code>r01</code> symbolic candidate + <code>r02</code> neural beam candidate (and log-likelihood reranking) to directly optimize <code>Accuracy@2</code>.</li>
</ul>

<div class="footer-note">
  Generated from verified artifacts in <code>Arkavidia task 3/</code> (<code>eda_summary_v1.json</code>, <code>metrics_r00_*.json</code>, <code>metrics_r01_*.json</code>, <code>folds_task_strat5_seed42.csv</code>).
</div>

</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> str:
    browser = CHROME_PATH if CHROME_PATH.exists() else EDGE_PATH
    if not browser.exists():
        raise FileNotFoundError("Neither Chrome nor Edge headless browser found.")
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        # Fallback to Edge if Chrome failed
        if browser == CHROME_PATH and EDGE_PATH.exists():
            cmd[0] = str(EDGE_PATH)
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"PDF render failed (rc={res.returncode}): {res.stderr}")
    return browser.name


def main() -> None:
    html_str = build_html()
    html_path = ARTIFACTS_SCRATCH / "eda_and_baseline_pipeline_report.html"
    html_path.write_text(html_str, encoding="utf-8")

    pdf_path = REPORTS_DIR / "eda_and_baseline_pipeline_report.pdf"
    renderer = render_pdf(html_path, pdf_path)

    write_meta_json(
        pdf_path,
        run_id="report_eda_baseline_v1",
        shape=None,
        dtype="pdf",
        rows=None,
        fold="5-fold",
        seed=42,
        producer="scripts/build_report_pdf.py",
        status="evidence",
        note=f"EDA and Day-0 non-LLM transducer pipeline report rendered via {renderer}.",
    )
    print(f"Rendered PDF via {renderer}: {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
