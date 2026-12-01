from __future__ import annotations

import collections
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (
    ARTIFACTS_EVIDENCE,
    FIGURES_DIR,
    VOWELS,
    load_raw_data,
    write_meta_json,
)

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def last_vowel(w: str) -> str:
    for ch in reversed(w):
        if ch in VOWELS:
            return ch
    return w[-1] if w else ""


def first_syllable(w: str) -> str:
    for i, ch in enumerate(w):
        if ch in VOWELS:
            return w[: i + 1]
    return w[:1]


def best_rotate_sim(wi: str, wo: str) -> tuple[float, float]:
    n = len(wi)
    if n == 0 or len(wo) == 0:
        return 0.0, 0.0
    m = min(n, len(wo))
    fwd_sim = sum(a == b for a, b in zip(wi[:m], wo[:m])) / max(n, len(wo))
    best_rot = 0.0
    for k in (1, 2, 3):
        if k < n:
            rl = wi[k:] + wi[:k]
            rr = wi[-k:] + wi[:-k]
            s_l = sum(a == b for a, b in zip(rl[:m], wo[:m])) / max(n, len(wo))
            s_r = sum(a == b for a, b in zip(rr[:m], wo[:m])) / max(n, len(wo))
            best_rot = max(best_rot, s_l, s_r)
    return fwd_sim, best_rot


def classify_tasks(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, int], dict[str, float]]:
    """Compute structural cipher taxonomy, length deltas, and edit stats across all tasks in df."""
    deltas = collections.Counter()
    total_words = 0
    norm_levs = []
    cv_preserve = []
    same_len_words = 0

    sig_counts = collections.Counter()
    n_tasks = 0

    for _, g in df.groupby("task_id", sort=False):
        n_tasks += 1
        pairs = []
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                pairs.append((wi, wo))
                total_words += 1
                d = len(wo) - len(wi)
                deltas[d] += 1
                if d == 0:
                    same_len_words += 1

        # Evaluate task-level signatures across all words in task
        n_p = len(pairs)
        if n_p == 0:
            continue

        all_eq = all(len(wo) == len(wi) for wi, wo in pairs)
        all_pal = all(len(wo) >= 3 and wo == wo[::-1] for _, wo in pairs)

        # Fixed suffix of length k in 1..4
        fixed_suf = False
        for k in (1, 2, 3, 4):
            sufs = {wo[-k:] for wi, wo in pairs if len(wo) - len(wi) == k and len(wo) >= k}
            if len(sufs) == 1 and sum(1 for wi, wo in pairs if len(wo) - len(wi) == k) / n_p >= 0.7:
                fixed_suf = True
                break

        # vowel_char_suffix: len(wo)-len(wi)==2 and wo[-2:] == last_vowel(wi) + const_char
        vc_suf = False
        d2_pairs = [(wi, wo) for wi, wo in pairs if len(wo) - len(wi) == 2 and len(wo) >= 2]
        if len(d2_pairs) / n_p >= 0.6:
            c_matches = [wo[-1] for wi, wo in d2_pairs if wo[-2] == last_vowel(wi)]
            if len(c_matches) / len(d2_pairs) >= 0.75 and len(set(c_matches)) <= 2:
                vc_suf = True

        # first_char_const_suffix: len(wo)-len(wi)==2 and wo[-2] == wi[0] and constant wo[-1]
        fc_suf = False
        if len(d2_pairs) / n_p >= 0.6:
            fc_matches = [wo[-1] for wi, wo in d2_pairs if wo[-2] == wi[0]]
            if len(fc_matches) / len(d2_pairs) >= 0.75 and len(set(fc_matches)) <= 2:
                fc_suf = True

        # first_prefix_copy_suffix: wo ends with wi[:k] (k in 1..3) or first_syllable(wi)
        fpc_hits = 0
        for wi, wo in pairs:
            if len(wo) > len(wi):
                fs = first_syllable(wi)
                if (len(wi) >= 2 and wo.endswith(wi[:2])) or (len(fs) >= 2 and wo.endswith(fs)) or wo.endswith(wi[:1]):
                    fpc_hits += 1
        first_prefix_copy_suf = (fpc_hits / n_p) >= 0.6

        # has_reduplication: repeated 2 or 3 char prefix in wo (wo[:2]==wo[2:4] or wo[:3]==wo[3:6])
        redup_hits = sum(
            1
            for _, wo in pairs
            if (len(wo) >= 5 and wo[:2] == wo[2:4]) or (len(wo) >= 7 and wo[:3] == wo[3:6])
        )
        has_redup = (redup_hits / n_p) >= 0.35

        # reverse similarity vs forward similarity (on sample up to 25 words for speed)
        rev_better = 0
        rot_better = 0
        for wi, wo in pairs[:25]:
            m = min(len(wi), len(wo))
            if m == 0:
                continue
            fwd_s, rot_s = best_rotate_sim(wi, wo)
            rev_s = sum(a == b for a, b in zip(wi[::-1][:m], wo[:m])) / max(len(wi), len(wo))
            if rev_s > fwd_s + 0.12:
                rev_better += 1
            if rot_s > fwd_s + 0.12:
                rot_better += 1
            # Edit distance & C/V preservation on first 10 words per task
        for wi, wo in pairs[:8]:
            d_lev = levenshtein(wi, wo)
            norm_levs.append(d_lev / max(len(wi), len(wo), 1))
            if len(wi) == len(wo) and len(wi) > 0:
                cv_ok = sum((a in VOWELS) == (b in VOWELS) for a, b in zip(wi, wo))
                cv_preserve.append(cv_ok / len(wi))

        if all_eq:
            sig_counts["always_len_eq"] += 1
        if fixed_suf:
            sig_counts["fixed_suffix"] += 1
        if vc_suf:
            sig_counts["vowel_char_suffix"] += 1
        if fc_suf:
            sig_counts["first_char_const_suffix"] += 1
        if first_prefix_copy_suf:
            sig_counts["first_prefix_copy_suffix"] += 1
        if all_pal:
            sig_counts["all_palindrome"] += 1
        if has_redup:
            sig_counts["has_reduplication"] += 1
        if rev_better / min(n_p, 25) >= 0.35:
            sig_counts["high_reverse_sim"] += 1
        if rot_better / min(n_p, 25) >= 0.35:
            sig_counts["high_rotate_sim"] += 1

    sig_rates = {k: sig_counts[k] / max(1, n_tasks) for k in [
        "always_len_eq",
        "fixed_suffix",
        "vowel_char_suffix",
        "first_char_const_suffix",
        "first_prefix_copy_suffix",
        "all_palindrome",
        "has_reduplication",
        "high_reverse_sim",
        "high_rotate_sim",
    ]}
    delta_rates = {str(k): v / max(1, total_words) for k, v in deltas.items()}
    misc = {
        "n_tasks": n_tasks,
        "total_words": total_words,
        "len_eq_word_rate": same_len_words / max(1, total_words),
        "mean_norm_levenshtein": float(np.mean(norm_levs)) if norm_levs else 0.0,
        "median_norm_levenshtein": float(np.median(norm_levs)) if norm_levs else 0.0,
        "mean_cv_preserve_when_same_len": float(np.mean(cv_preserve)) if cv_preserve else 0.0,
    }
    return sig_rates, deltas, {**misc, "delta_rates": delta_rates}


def probe_statefulness(train: pd.DataFrame, n_tasks: int = 3000) -> dict:
    sample_tids = train["task_id"].unique()[:n_tasks]
    sub = train[(train["task_id"].isin(sample_tids)) & (train["row_idx"] < 8)]

    stats = {
        k: [0, 0]
        for k in [
            "exact_prefix",
            "pos0_word",
            "word_pos",
            "word_pos_mod2",
            "word_pos_mod3",
            "word_pos_mod4",
            "word_any_pos",
        ]
    }
    # When same word gives DIFFERENT outputs in the same task, how often do state keys disambiguate?
    diff_probe = {
        k: [0, 0]
        for k in [
            "pos",
            "pos_mod2",
            "pos_mod3",
            "pos_mod4",
            "prev_last_char",
            "prev_char_count_mod2",
            "prev_char_count_mod3",
            "prev_char_count_mod4",
            "prev_vowel_count_mod2",
            "prev_vowel_count_mod3",
            "prev_vowel_count_mod4",
        ]
    }

    task_word_inv = 0
    task_pos_inv = 0
    task_mod2_inv = 0
    task_mod3_inv = 0

    for _, g in sub.groupby("task_id", sort=False):
        maps = {k: {} for k in stats}
        word_outputs: dict[str, set[str]] = collections.defaultdict(set)
        word_occ: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
        inv = {"word": True, "pos": True, "mod2": True, "mod3": True}

        for inp, out in zip(g["input"], g["output"]):
            iw = inp.split(" ")
            ow = out.split(" ")
            prev_chars = 0
            prev_vowels = 0
            for j, (wi, wo) in enumerate(zip(iw, ow)):
                word_outputs[wi].add(wo)
                prev_lc = iw[j - 1][-1] if j > 0 else "^"
                occ_feats = {
                    "pos": j,
                    "pos_mod2": j % 2,
                    "pos_mod3": j % 3,
                    "pos_mod4": j % 4,
                    "prev_last_char": prev_lc,
                    "prev_char_count_mod2": prev_chars % 2,
                    "prev_char_count_mod3": prev_chars % 3,
                    "prev_char_count_mod4": prev_chars % 4,
                    "prev_vowel_count_mod2": prev_vowels % 2,
                    "prev_vowel_count_mod3": prev_vowels % 3,
                    "prev_vowel_count_mod4": prev_vowels % 4,
                }
                word_occ[wi].append((occ_feats, wo))

                keys = {
                    "exact_prefix": tuple(iw[: j + 1]),
                    "word_pos": (wi, j),
                    "word_pos_mod2": (wi, j % 2),
                    "word_pos_mod3": (wi, j % 3),
                    "word_pos_mod4": (wi, j % 4),
                    "word_any_pos": wi,
                }
                if j == 0:
                    keys["pos0_word"] = wi
                for k, key in keys.items():
                    m = maps[k]
                    if key in m:
                        stats[k][1] += 1
                        if m[key] == wo:
                            stats[k][0] += 1
                        else:
                            if k == "word_any_pos":
                                inv["word"] = False
                            elif k == "word_pos":
                                inv["pos"] = False
                            elif k == "word_pos_mod2":
                                inv["mod2"] = False
                            elif k == "word_pos_mod3":
                                inv["mod3"] = False
                    else:
                        m[key] = wo

                prev_chars += len(wi) + 1
                prev_vowels += sum(1 for ch in wi if ch in VOWELS)

        if inv["word"]:
            task_word_inv += 1
        if inv["pos"]:
            task_pos_inv += 1
        if inv["mod2"]:
            task_mod2_inv += 1
        if inv["mod3"]:
            task_mod3_inv += 1

        # Probe words that have >=2 distinct outputs within this task
        for wi, outs in word_outputs.items():
            if len(outs) < 2:
                continue
            occs = word_occ[wi]
            for feat_name in diff_probe:
                by_val = {}
                for feats, wo in occs:
                    v = feats[feat_name]
                    if v in by_val:
                        diff_probe[feat_name][1] += 1
                        if by_val[v] == wo:
                            diff_probe[feat_name][0] += 1
                    else:
                        by_val[v] = wo

    return {
        "n_tasks_sampled": int(n_tasks),
        "match_rates": {k: v[0] / max(1, v[1]) for k, v in stats.items()},
        "match_counts": {k: {"match": v[0], "total": v[1]} for k, v in stats.items()},
        "task_invariance_rates": {
            "word_any_pos": task_word_inv / n_tasks,
            "word_pos": task_pos_inv / n_tasks,
            "word_pos_mod2": task_mod2_inv / n_tasks,
            "word_pos_mod3": task_mod3_inv / n_tasks,
        },
        "context_dependent_word_disambiguation": {
            k: {"match": v[0], "total": v[1], "rate": v[0] / max(1, v[1])}
            for k, v in diff_probe.items()
        },
    }


def main() -> None:
    t0 = time.time()
    train, test, sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    train["wc"] = train["input"].str.split(" ").str.len()
    test["prefix"] = test["task_id"].str.extract(r"^([A-Z]+)")[0]
    test["wc"] = test["input"].str.split(" ").str.len()

    print("Running full-dataset taxonomy & drift checks...")
    tr_sup_all = train[train["row_idx"] < 8]
    te_sup_t = test[(test["role"] == "support") & (test["prefix"] == "T")]

    tr_sigs, tr_deltas, tr_misc = classify_tasks(tr_sup_all)
    te_sigs, te_deltas, te_misc = classify_tasks(te_sup_t)

    print("Running statefulness & transition probe on 3,000 train tasks...")
    state_info = probe_statefulness(train, n_tasks=3000)

    # Check query uniqueness and char coverage in 6 supports vs 13 supports
    q_unique_last = 0
    q_total_tasks = 0
    char_cov_6 = [0, 0]
    char_cov_8 = [0, 0]
    for _, g in train.iloc[: 3000 * 13].groupby("task_id", sort=False):
        q_total_tasks += 1
        q_rows = g[g["row_idx"] >= 8]
        q_lasts = [s.split(" ")[-1] for s in q_rows["input"]]
        if len(set(q_lasts)) == len(q_lasts):
            q_unique_last += 1
        chars_6 = set("".join(g[g["row_idx"] < 6]["input"]).replace(" ", ""))
        chars_8 = set("".join(g[g["row_idx"] < 8]["input"]).replace(" ", ""))
        for lw in q_lasts:
            for ch in lw:
                char_cov_6[1] += 1
                char_cov_8[1] += 1
                if ch in chars_6:
                    char_cov_6[0] += 1
                if ch in chars_8:
                    char_cov_8[0] += 1

    # Word count distributions
    wc_dists = {
        "train_support_0_7": train[train["row_idx"] < 8]["wc"].value_counts(normalize=True).sort_index().to_dict(),
        "train_query_8_12": train[train["row_idx"] >= 8]["wc"].value_counts(normalize=True).sort_index().to_dict(),
        "test_T_support": test[(test["prefix"] == "T") & (test["role"] == "support")]["wc"].value_counts(normalize=True).sort_index().to_dict(),
        "test_T_query": test[(test["prefix"] == "T") & (test["role"] == "query")]["wc"].value_counts(normalize=True).sort_index().to_dict(),
        "test_TR_query": test[(test["prefix"] == "TR") & (test["role"] == "query")]["wc"].value_counts(normalize=True).sort_index().to_dict(),
    }

    summary = {
        "counts": {
            "train_rows": int(len(train)),
            "train_tasks": int(train["task_id"].nunique()),
            "test_rows": int(len(test)),
            "test_tasks_T": int(test.loc[test["prefix"] == "T", "task_id"].nunique()),
            "test_tasks_TR": int(test.loc[test["prefix"] == "TR", "task_id"].nunique()),
            "test_queries_T": int(((test["prefix"] == "T") & (test["role"] == "query")).sum()),
            "test_queries_TR": int(((test["prefix"] == "TR") & (test["role"] == "query")).sum()),
            "submission_rows": int(len(sub)),
            "unique_input_words": int(len(set(w for s in train["input"] for w in s.split(" ")))),
        },
        "word_count_dists": {k: {str(kk): float(vv) for kk, vv in v.items()} for k, v in wc_dists.items()},
        "train_support_taxonomy": {"signatures": tr_sigs, "misc": tr_misc},
        "test_T_support_taxonomy": {"signatures": te_sigs, "misc": te_misc},
        "statefulness_probe": state_info,
        "query_properties_3k": {
            "all_5_query_last_words_distinct_task_rate": q_unique_last / max(1, q_total_tasks),
            "query_char_coverage_in_6_supports": char_cov_6[0] / max(1, char_cov_6[1]),
            "query_char_coverage_in_8_supports": char_cov_8[0] / max(1, char_cov_8[1]),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    summary_path = ARTIFACTS_EVIDENCE / "eda_summary_v1.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_meta_json(
        summary_path,
        run_id="eda_v1",
        shape=None,
        dtype="json",
        rows=None,
        fold="all",
        seed=None,
        producer="scripts/run_eda.py",
        status="evidence",
        note="Comprehensive EDA summary across all 30,600 train tasks and 1,000 test tasks.",
    )

    # ---- Figure 1: Word count distributions ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    xs_sup = [5, 6, 7, 8]
    w = 0.35
    axes[0].bar([x - w / 2 for x in xs_sup], [wc_dists["train_support_0_7"].get(x, 0) for x in xs_sup], width=w, label="Train rows 0..7", color="#2b6cb0")
    axes[0].bar([x + w / 2 for x in xs_sup], [wc_dists["test_T_support"].get(x, 0) for x in xs_sup], width=w, label="Test T* support", color="#ed8936")
    axes[0].set_title("Support Sentence Length (words)")
    axes[0].set_xlabel("Words per sentence")
    axes[0].set_ylabel("Proportion")
    axes[0].set_xticks(xs_sup)
    axes[0].legend()

    xs_q = [1, 2, 3, 4, 5, 6, 7]
    w2 = 0.25
    axes[1].bar([x - w2 for x in xs_q], [wc_dists["train_query_8_12"].get(x, 0) for x in xs_q], width=w2, label="Train rows 8..12", color="#2b6cb0")
    axes[1].bar(xs_q, [wc_dists["test_T_query"].get(x, 0) for x in xs_q], width=w2, label="Test T* query", color="#ed8936")
    axes[1].bar([x + w2 for x in xs_q], [wc_dists["test_TR_query"].get(x, 0) for x in xs_q], width=w2, label="Test TR* query", color="#38a169")
    axes[1].set_title("Query Sentence Length (words)")
    axes[1].set_xlabel("Words per sentence")
    axes[1].set_ylabel("Proportion")
    axes[1].set_xticks(xs_q)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_01_wordcount_and_split.png")
    plt.close(fig)

    # ---- Figure 2: Word length delta distribution (Train vs Test T* support) ----
    fig, ax = plt.subplots(figsize=(10, 4.4))
    deltas_to_plot = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
    tr_dr = [tr_misc["delta_rates"].get(str(d), 0.0) for d in deltas_to_plot]
    te_dr = [te_misc["delta_rates"].get(str(d), 0.0) for d in deltas_to_plot]
    x_idx = np.arange(len(deltas_to_plot))
    ax.bar(x_idx - 0.18, tr_dr, width=0.36, label="Train rows 0..7 (30,600 tasks)", color="#2b6cb0")
    ax.bar(x_idx + 0.18, te_dr, width=0.36, label="Test T* support (850 tasks)", color="#ed8936")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{d:+d}" if d != 0 else "0" for d in deltas_to_plot])
    ax.set_xlabel("len(output_word) - len(input_word)")
    ax.set_ylabel("Proportion of words")
    ax.set_title("Word Length Delta Distribution: Train vs Test T* Support")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_02_length_delta_drift.png")
    plt.close(fig)

    # ---- Figure 3: Statefulness & Determinism ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    m_keys = [
        ("exact_prefix", "Exact Prefix"),
        ("pos0_word", "Word @ Pos 0"),
        ("word_pos", "(Word, Pos)"),
        ("word_pos_mod4", "(Word, Pos%4)"),
        ("word_pos_mod3", "(Word, Pos%3)"),
        ("word_pos_mod2", "(Word, Pos%2)"),
        ("word_any_pos", "Word Any Pos"),
    ]
    labels = [lbl for _, lbl in m_keys]
    vals = [state_info["match_rates"][k] for k, _ in m_keys]
    y = np.arange(len(labels))
    axes[0].barh(y, vals, color="#3182ce")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Output Consistency Rate")
    axes[0].set_title("Determinism & Position/Modulus Match (3k Tasks)")
    for yi, v in zip(y, vals):
        axes[0].text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=9)

    dis_keys = [
        ("pos", "Exact Pos"),
        ("pos_mod2", "Pos % 2"),
        ("pos_mod3", "Pos % 3"),
        ("pos_mod4", "Pos % 4"),
        ("prev_last_char", "Prev Word Last Char"),
        ("prev_char_count_mod2", "Prev Chars % 2"),
        ("prev_char_count_mod3", "Prev Chars % 3"),
        ("prev_vowel_count_mod2", "Prev Vowels % 2"),
        ("prev_vowel_count_mod3", "Prev Vowels % 3"),
    ]
    d_lbls = [lbl for _, lbl in dis_keys]
    d_vals = [state_info["context_dependent_word_disambiguation"][k]["rate"] for k, _ in dis_keys]
    y2 = np.arange(len(d_lbls))
    axes[1].barh(y2, d_vals, color="#dd6b20")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(d_lbls)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 0.75)
    axes[1].set_xlabel("Exact Output Match Rate")
    axes[1].set_title("Disambiguation of Context-Dependent Words")
    for yi, v in zip(y2, d_vals):
        axes[1].text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_03_statefulness_and_determinism.png")
    plt.close(fig)

    # ---- Figure 4: Cipher Rule Taxonomy ----
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sig_names = list(tr_sigs.keys())
    pretty = {
        "always_len_eq": "Always Same Len",
        "fixed_suffix": "Fixed Suffix (+1..4)",
        "vowel_char_suffix": "LastVowel+Char Suffix",
        "first_char_const_suffix": "FirstChar+Char Suffix",
        "first_prefix_copy_suffix": "Prefix-Copy Suffix",
        "all_palindrome": "All Palindromes",
        "has_reduplication": "Leading Reduplication",
        "high_reverse_sim": "High Reverse Sim",
        "high_rotate_sim": "High Rotate Sim",
    }
    x = np.arange(len(sig_names))
    ax.bar(x - 0.18, [tr_sigs[k] for k in sig_names], width=0.36, label="Train (30,600 tasks)", color="#2b6cb0")
    ax.bar(x + 0.18, [te_sigs[k] for k in sig_names], width=0.36, label="Test T* (850 tasks)", color="#ed8936")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[k] for k in sig_names], rotation=22, ha="right")
    ax.set_ylabel("Fraction of Tasks")
    ax.set_title("Structural Cipher Signature Prevalence: Train vs Test T* Support")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_04_cipher_rule_taxonomy.png")
    plt.close(fig)

    print(f"EDA completed in {summary['elapsed_sec']}s")
    print("Train taxonomy:", {k: round(v, 4) for k, v in tr_sigs.items()})
    print("Test T* taxonomy:", {k: round(v, 4) for k, v in te_sigs.items()})
    print("Statefulness:", {k: round(v, 4) for k, v in state_info["match_rates"].items()})


if __name__ == "__main__":
    main()
