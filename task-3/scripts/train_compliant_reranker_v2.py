from __future__ import annotations

import argparse
import collections
import json
import math
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from train_reranker_v2_f0 import _build_task_support_feats, _char_sim, _cons_skel, _first_cons, _last_vowel, _vow_skel
from train_reranker_v3_f0 import _build_exact_delta_probs
from train_reranker_v4_multifold import (
    _build_align_models,
    _extract_top2_masked,
    _fit_eval_stack,
    _lev_sim,
    _rot_l,
    _score_bundle,
    _score_word_align,
)
from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    SUBMISSIONS_DIR,
    VOWELS,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)


def _beam_summary(items: list[tuple[str, float]], tta_div: float) -> dict:
    """Compute full-pool (not top-4 truncated) probability stats for one encoder's beams."""
    top1_w = items[0][0] if items else "a"
    top2_w = items[1][0] if len(items) > 1 else ("b" if top1_w == "a" else "a")
    tot = max(1e-9, sum(s for _, s in items))
    raw_1 = (items[0][1] / tta_div) if items else 0.0
    raw_2 = (items[1][1] / tta_div) if len(items) > 1 else 0.0
    sh_1 = (items[0][1] / tot) if items else 0.0
    sh_2 = (items[1][1] / tot) if len(items) > 1 else 0.0
    ent = -sum((s / tot) * math.log(max(1e-9, s / tot)) for _, s in items)
    return {
        "top1_w": top1_w,
        "top2_w": top2_w,
        "top1_p": raw_1,
        "top2_p": raw_2,
        "top1_share": sh_1,
        "top2_share": sh_2,
        "gap12_share": sh_1 - sh_2,
        "entropy": ent,
        "sum_all": tot,
    }


def _score_prefix_align(wf: str, wo: str, mp: dict[str, dict[str, float]], rev_suffix: bool = False) -> float:
    m = min(len(wf), len(wo))
    if m == 0 or not mp:
        return -3.26
    a = wf[-m:] if rev_suffix else wf[:m]
    b = wo[-m:] if rev_suffix else wo[:m]
    tot = 0.0
    for ci, co in zip(a, b):
        d = mp.get(ci)
        tot += -3.26 if d is None else d.get(co, d["_def"])
    return tot / float(m)


def _build_rich_align_models(df_sup: pd.DataFrame) -> dict[str, tuple]:
    """Learn FAQ #18 support-only prefix/suffix/affix, boundary, substring, and position stats."""
    out: dict[str, tuple] = {}
    for tid, g in df_sup.groupby("task_id", sort=False):
        pref_cnt = collections.defaultdict(collections.Counter)
        suff_cnt = collections.defaultdict(collections.Counter)
        rpref_cnt = collections.defaultdict(collections.Counter)
        rsuff_cnt = collections.defaultdict(collections.Counter)
        start_c: collections.Counter[str] = collections.Counter()
        end_c: collections.Counter[str] = collections.Counter()
        add_p1: collections.Counter[str] = collections.Counter()
        add_s1: collections.Counter[str] = collections.Counter()
        add_s2: collections.Counter[str] = collections.Counter()
        pos_delta: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
        sub_fwd = 0
        sub_rev = 0
        n_w = 0
        n_grow = 0

        for inp, out_s in zip(g["input"], g["output"]):
            for w_idx, (wi, wo) in enumerate(zip(inp.split(" "), out_s.split(" "))):
                if not wi or not wo:
                    continue
                n_w += 1
                start_c[wo[0]] += 1
                end_c[wo[-1]] += 1
                pos_b = min(w_idx, 7)
                pos_delta[pos_b][len(wo) - len(wi)] += 1
                if len(wo) > len(wi):
                    n_grow += 1
                    add_p1[wo[0]] += 1
                    add_s1[wo[-1]] += 1
                    if len(wo) >= 2:
                        add_s2[wo[-2:]] += 1
                if wi in wo:
                    sub_fwd += 1
                if wi[::-1] in wo:
                    sub_rev += 1
                m = min(len(wi), len(wo))
                wr = wi[::-1]
                for ci, co in zip(wi[:m], wo[:m]):
                    pref_cnt[ci][co] += 1
                for ci, co in zip(wi[-m:], wo[-m:]):
                    suff_cnt[ci][co] += 1
                for ci, co in zip(wr[:m], wo[:m]):
                    rpref_cnt[ci][co] += 1
                for ci, co in zip(wr[-m:], wo[-m:]):
                    rsuff_cnt[ci][co] += 1

        def _norm_map(raw_mp):
            d = {}
            for ci, cnt in raw_mp.items():
                denom = sum(cnt.values()) + 5.2
                sub = {co: math.log((v + 0.2) / denom) for co, v in cnt.items()}
                sub["_def"] = math.log(0.2 / denom)
                d[ci] = sub
            return d

        st_den = n_w + 13.0
        st_lp = {c: math.log((v + 0.5) / st_den) for c, v in start_c.items()}
        st_def = math.log(0.5 / st_den)
        en_lp = {c: math.log((v + 0.5) / st_den) for c, v in end_c.items()}
        en_def = math.log(0.5 / st_den)

        p_d_prob = {
            pb: {dl: cnt / sum(c_map.values()) for dl, cnt in c_map.items()}
            for pb, c_map in pos_delta.items()
        }
        out[tid] = (
            _norm_map(pref_cnt), _norm_map(suff_cnt), _norm_map(rpref_cnt), _norm_map(rsuff_cnt),
            st_lp, st_def, en_lp, en_def,
            add_p1, add_s1, add_s2, max(1, n_grow),
            sub_fwd / max(1, n_w), sub_rev / max(1, n_w), p_d_prob,
        )
    return out


def _fuse_beams_norm(
    fold_lists: list[list[list[list[str | float]]]],
    weights: list[float],
    max_keep: int,
) -> list[list[tuple[str, float]]]:
    """Fuse multi-fold beams with per-query sum normalization so fold scales match cleanly."""
    n = len(fold_lists[0])
    w_sum = max(1e-9, sum(weights))
    out: list[list[tuple[str, float]]] = []
    for i in range(n):
        agg: dict[str, float] = {}
        for bl, w in zip(fold_lists, weights):
            tot = max(1e-9, sum(float(sc) for _, sc in bl[i]))
            for word, sc in bl[i]:
                ws = str(word).strip()
                if ws:
                    agg[ws] = agg.get(ws, 0.0) + (w / w_sum) * (float(sc) / tot)
        items = sorted(agg.items(), key=lambda x: -x[1])[:max_keep]
        out.append(items)
    return out


def _build_r16_cand_df(
    tids: list[str],
    inputs: list[str],
    cmlm_beams: list[list[tuple[str, float]]],
    enc1_beams: list[list[tuple[str, float]]],
    cmlm_tta_div: float,
    enc1_tta_div: float,
    sup_feats: dict[str, dict],
    delta_probs: dict[str, tuple[dict[int, float], dict[tuple[int, int], float]]],
    align_models: dict[str, tuple],
    rich_models: dict[str, tuple],
    targets: list[str] | None = None,
    max_cmlm: int = 16,
    max_enc1: int = 8,
) -> tuple[pd.DataFrame, list[str]]:
    """Build FAQ #18 dual-encoder + length-agnostic support-alignment candidate dataframe."""
    rows = []
    feat_names = [
        "in_cmlm", "cmlm_rank", "cmlm_raw_p", "cmlm_share", "cmlm_log_share",
        "cmlm_ratio_top1", "cmlm_log_ratio_top1", "cmlm_diff_top1_share",
        "cmlm_top1_share", "cmlm_top2_share", "cmlm_gap12_share", "cmlm_entropy", "cmlm_n_beams",
        "in_enc1", "enc1_rank", "enc1_raw_p", "enc1_share", "enc1_log_share",
        "enc1_ratio_top1", "enc1_log_ratio_top1", "enc1_diff_top1_share",
        "enc1_top1_share", "enc1_gap12_share", "enc1_entropy",
        "in_both_enc", "dual_share_blend", "dual_share_max", "dual_share_diff", "recip_rank_blend",
        "top1_models_agree", "cand_is_cmlm1", "cand_is_enc1_1", "cand_in_enc1_top2",
        "lev_sim_cmlm_1", "lev_sim_cmlm_2", "lev_sim_enc1_1", "lev_sim_enc1_2",
        "lev_mbr_cmlm_sim", "lev_mbr_dual_sim", "len_diff_cmlm_1",
        "wc", "prev_len", "prev_vow_mod4", "prev_last_is_vow",
        "len_in", "len_cand", "len_delta", "len_ratio", "vow_cnt_diff",
        "sup_exact_delta_prob", "sup_cond_len_delta_prob", "sup_pos_delta_prob",
        "delta_diff_from_sup", "delta_eq_mode", "sup_mode_frac",
        "eq_in_last", "sim_in_fwd", "sim_in_rev", "lev_sim_in", "lev_sim_in_rev", "lev_sim_sorted_in",
        "cons_sim_in", "vow_sim_in", "lev_sim_cons_skel", "lev_sim_vow_skel",
        "same_cons_skel", "same_vow_skel", "same_cons_len", "same_vow_len", "same_first_ch",
        "cons_match_x_sup", "vow_match_x_sup", "pref1_match_x_sup", "fc_suffix_match", "lv_suffix_match",
        "is_pal_cand", "pal_mirror_sim", "pal_x_sup", "is_len_2nm1",
        "sup_mean_delta", "sup_std_delta", "sup_frac_eq", "sup_frac_p2", "sup_pal_rate",
        "sup_cons_keep", "sup_vow_keep", "sup_pref1_keep",
        "sup_char_logp_id", "sup_char_logp_rev", "sup_char_logp_rot", "sup_char_logp_best",
        "sup_pref_logp", "sup_suff_logp", "sup_rpref_logp", "sup_rsuff_logp", "sup_anylen_align_best",
        "cand_out_ch_logp", "cand_out_bg_logp", "cand_edge_logp",
        "cand_pref1_add_rate", "cand_suff1_add_rate", "cand_suff2_add_rate",
        "cand_sub_fwd_x_sup", "cand_sub_rev_x_sup",
        "cand_redup2_x_sup", "cand_redup3_x_sup",
    ]

    for i, (tid, inp) in enumerate(zip(tids, inputs)):
        words = inp.split(" ")
        wc = len(words)
        in_last = words[-1]
        in_sorted = "".join(sorted(in_last))
        in_vow_cnt = sum(1 for ch in in_last if ch in VOWELS)
        in_cs = _cons_skel(in_last)
        in_vs = _vow_skel(in_last)
        in_fc = _first_cons(in_last)
        in_lv = _last_vowel(in_last)
        len_in = len(in_last)
        prev_w = words[-2] if wc >= 2 else ""
        prev_len = len(prev_w)
        prev_vow_m4 = sum(1 for ch in prev_w if ch in VOWELS) % 4 if prev_w else 0
        prev_lv = int(bool(prev_w) and prev_w[-1] in VOWELS)

        sf = sup_feats[tid]
        d_prob, ld_prob = delta_probs[tid]
        norm_maps, ch_logp, ch_def, bg_logp, bg_def, rd2, rd3 = align_models[tid]
        (p_mp, s_mp, rp_mp, rs_mp, st_lp, st_def, en_lp, en_def,
         add_p1, add_s1, add_s2, n_grow, s_fwd_r, s_rev_r, p_d_prob) = rich_models[tid]
        tgt = targets[i] if targets is not None else None

        c_items = sorted([(str(w), float(s)) for w, s in cmlm_beams[i] if str(w)], key=lambda x: -x[1])[:max_cmlm]
        if not c_items:
            c_items = [("a", 0.5), ("b", 0.1)]
        e_items = sorted([(str(w), float(s)) for w, s in enc1_beams[i] if str(w)], key=lambda x: -x[1])[:max_enc1]
        if not e_items:
            e_items = [("a", 0.5), ("b", 0.1)]

        cbm = _beam_summary(c_items, cmlm_tta_div)
        ebm = _beam_summary(e_items, enc1_tta_div)
        c_dict = {w: (rk, sc) for rk, (w, sc) in enumerate(c_items, start=1)}
        e_dict = {w: (rk, sc) for rk, (w, sc) in enumerate(e_items, start=1)}

        pool_words = [w for w, _ in c_items]
        for w, _ in e_items[:4]:
            if w not in c_dict:
                pool_words.append(w)

        dual_pool: dict[str, float] = {}
        for w, sc in c_items:
            dual_pool[w] = dual_pool.get(w, 0.0) + 0.75 * (sc / cbm["sum_all"])
        for w, sc in e_items:
            dual_pool[w] = dual_pool.get(w, 0.0) + 0.25 * (sc / ebm["sum_all"])

        top1_agree = int(cbm["top1_w"] == ebm["top1_w"])
        pos_bucket = min(wc - 1, 7)
        pos_d_map = p_d_prob.get(pos_bucket, d_prob)
        c1_len = len(cbm["top1_w"])

        for c in pool_words:
            in_c = c in c_dict
            in_e = c in e_dict
            c_rk, c_raw_s = c_dict[c] if in_c else (max_cmlm + 2, 0.0)
            e_rk, e_raw_s = e_dict[c] if in_e else (max_enc1 + 2, 0.0)
            c_raw_p = c_raw_s / cmlm_tta_div
            e_raw_p = e_raw_s / enc1_tta_div
            c_sh = c_raw_s / cbm["sum_all"]
            e_sh = e_raw_s / ebm["sum_all"]
            c_rt1 = c_sh / max(1e-9, cbm["top1_share"])
            e_rt1 = e_sh / max(1e-9, ebm["top1_share"])

            lc = len(c)
            ld = lc - len_in
            c_cs = _cons_skel(c)
            c_vs = _vow_skel(c)
            same_cs = int(c_cs == in_cs)
            same_vs = int(c_vs == in_vs)
            same_f = int(bool(c) and bool(in_last) and c[0] == in_last[0])
            fc_m = float(sf["fc_rate"]) if (sf["fc_ch"] and lc >= 3 and c.endswith(in_fc + sf["fc_ch"])) else 0.0
            lv_m = float(sf["lv_rate"]) if (sf["lv_ch"] and lc >= 3 and c.endswith(in_lv + sf["lv_ch"])) else 0.0
            is_pal = int(lc >= 3 and c == c[::-1])
            pal_sim = sum(1 for a, b in zip(c, c[::-1]) if a == b) / float(max(1, lc))

            forms = (in_last, in_last[::-1], _rot_l(in_last, 1), _rot_l(in_last, 2), in_last[-1:] + in_last[:-1])
            s_id = _score_word_align(forms[0], c, norm_maps[0][1]) if norm_maps[0][0] > 0 else -3.26
            s_rev = _score_word_align(forms[1], c, norm_maps[1][1]) if norm_maps[1][0] > 0 else -3.26
            s_rot = max(_score_word_align(forms[k], c, norm_maps[k][1]) if norm_maps[k][0] > 0 else -3.26 for k in (2, 3, 4))

            sp_lp = _score_prefix_align(in_last, c, p_mp, rev_suffix=False)
            ss_lp = _score_prefix_align(in_last, c, s_mp, rev_suffix=True)
            srp_lp = _score_prefix_align(in_last[::-1], c, rp_mp, rev_suffix=False)
            srs_lp = _score_prefix_align(in_last[::-1], c, rs_mp, rev_suffix=True)

            bg_lp = sum(bg_logp.get(a + b, bg_def) for a, b in zip(c, c[1:])) / (lc - 1) if lc >= 2 else bg_def
            edge_lp = 0.5 * (st_lp.get(c[0], st_def) + en_lp.get(c[-1], en_def))

            lev_mbr_c = sum((bs / cbm["sum_all"]) * _lev_sim(c, bw) for bw, bs in c_items)
            lev_mbr_d = sum(dw * _lev_sim(c, bw) for bw, dw in dual_pool.items())

            rows.append({
                "q_idx": i, "tid": tid, "cand": c, "label": int(c == tgt) if tgt is not None else 0,
                "in_cmlm": int(in_c), "cmlm_rank": c_rk, "cmlm_raw_p": c_raw_p, "cmlm_share": c_sh,
                "cmlm_log_share": math.log(max(1e-6, c_sh)),
                "cmlm_ratio_top1": c_rt1, "cmlm_log_ratio_top1": math.log(c_rt1 + 1e-5),
                "cmlm_diff_top1_share": cbm["top1_share"] - c_sh,
                "cmlm_top1_share": cbm["top1_share"], "cmlm_top2_share": cbm["top2_share"],
                "cmlm_gap12_share": cbm["gap12_share"], "cmlm_entropy": cbm["entropy"], "cmlm_n_beams": len(c_items),
                "in_enc1": int(in_e), "enc1_rank": e_rk, "enc1_raw_p": e_raw_p, "enc1_share": e_sh,
                "enc1_log_share": math.log(max(1e-6, e_sh)),
                "enc1_ratio_top1": e_rt1, "enc1_log_ratio_top1": math.log(e_rt1 + 1e-5),
                "enc1_diff_top1_share": ebm["top1_share"] - e_sh,
                "enc1_top1_share": ebm["top1_share"], "enc1_gap12_share": ebm["gap12_share"], "enc1_entropy": ebm["entropy"],
                "in_both_enc": int(in_c and in_e),
                "dual_share_blend": 0.75 * c_sh + 0.25 * e_sh,
                "dual_share_max": max(c_sh, e_sh), "dual_share_diff": c_sh - e_sh,
                "recip_rank_blend": (1.0 / c_rk if in_c else 0.0) + 0.5 * (1.0 / e_rk if in_e else 0.0),
                "top1_models_agree": top1_agree,
                "cand_is_cmlm1": int(c == cbm["top1_w"]),
                "cand_is_enc1_1": int(c == ebm["top1_w"]),
                "cand_in_enc1_top2": int(in_e and e_rk <= 2),
                "lev_sim_cmlm_1": _lev_sim(c, cbm["top1_w"]),
                "lev_sim_cmlm_2": _lev_sim(c, cbm["top2_w"]),
                "lev_sim_enc1_1": _lev_sim(c, ebm["top1_w"]),
                "lev_sim_enc1_2": _lev_sim(c, ebm["top2_w"]),
                "lev_mbr_cmlm_sim": lev_mbr_c, "lev_mbr_dual_sim": lev_mbr_d, "len_diff_cmlm_1": lc - c1_len,
                "wc": wc, "prev_len": prev_len, "prev_vow_mod4": prev_vow_m4, "prev_last_is_vow": prev_lv,
                "len_in": len_in, "len_cand": lc, "len_delta": ld, "len_ratio": lc / max(1.0, float(len_in)),
                "vow_cnt_diff": sum(1 for ch in c if ch in VOWELS) - in_vow_cnt,
                "sup_exact_delta_prob": d_prob.get(ld, 0.0),
                "sup_cond_len_delta_prob": ld_prob.get((len_in, ld), -0.1),
                "sup_pos_delta_prob": pos_d_map.get(ld, 0.0),
                "delta_diff_from_sup": abs(ld - sf["sup_mean_delta"]),
                "delta_eq_mode": int(ld == round(sf["sup_mode_delta"])), "sup_mode_frac": sf["sup_mode_frac"],
                "eq_in_last": int(c == in_last),
                "sim_in_fwd": _char_sim(c, in_last), "sim_in_rev": _char_sim(c, in_last[::-1]),
                "lev_sim_in": _lev_sim(c, in_last), "lev_sim_in_rev": _lev_sim(c, in_last[::-1]),
                "lev_sim_sorted_in": _lev_sim("".join(sorted(c)), in_sorted),
                "cons_sim_in": _char_sim(c_cs, in_cs), "vow_sim_in": _char_sim(c_vs, in_vs),
                "lev_sim_cons_skel": _lev_sim(c_cs, in_cs), "lev_sim_vow_skel": _lev_sim(c_vs, in_vs),
                "same_cons_skel": same_cs, "same_vow_skel": same_vs,
                "same_cons_len": int(len(c_cs) == len(in_cs)), "same_vow_len": int(len(c_vs) == len(in_vs)),
                "same_first_ch": same_f,
                "cons_match_x_sup": same_cs * sf["sup_cons_keep"],
                "vow_match_x_sup": same_vs * sf["sup_vow_keep"],
                "pref1_match_x_sup": same_f * sf["sup_pref1_keep"],
                "fc_suffix_match": fc_m, "lv_suffix_match": lv_m,
                "is_pal_cand": is_pal, "pal_mirror_sim": pal_sim, "pal_x_sup": pal_sim * sf["sup_pal_rate"],
                "is_len_2nm1": int(lc == 2 * len_in - 1),
                "sup_mean_delta": sf["sup_mean_delta"], "sup_std_delta": sf["sup_std_delta"],
                "sup_frac_eq": sf["sup_frac_eq"], "sup_frac_p2": sf["sup_frac_p2"], "sup_pal_rate": sf["sup_pal_rate"],
                "sup_cons_keep": sf["sup_cons_keep"], "sup_vow_keep": sf["sup_vow_keep"], "sup_pref1_keep": sf["sup_pref1_keep"],
                "sup_char_logp_id": s_id, "sup_char_logp_rev": s_rev, "sup_char_logp_rot": s_rot,
                "sup_char_logp_best": max(s_id, s_rev, s_rot),
                "sup_pref_logp": sp_lp, "sup_suff_logp": ss_lp, "sup_rpref_logp": srp_lp, "sup_rsuff_logp": srs_lp,
                "sup_anylen_align_best": max(sp_lp, ss_lp, srp_lp, srs_lp),
                "cand_out_ch_logp": sum(ch_logp.get(ch, ch_def) for ch in c) / max(1, lc),
                "cand_out_bg_logp": bg_lp, "cand_edge_logp": edge_lp,
                "cand_pref1_add_rate": add_p1.get(c[0], 0) / float(n_grow),
                "cand_suff1_add_rate": add_s1.get(c[-1], 0) / float(n_grow),
                "cand_suff2_add_rate": (add_s2.get(c[-2:], 0) / float(n_grow)) if lc >= 2 else 0.0,
                "cand_sub_fwd_x_sup": float(in_last in c) * s_fwd_r,
                "cand_sub_rev_x_sup": float(in_last[::-1] in c) * s_rev_r,
                "cand_redup2_x_sup": float(lc >= 4 and c[:2] == c[2:4]) * rd2,
                "cand_redup3_x_sup": float(lc >= 6 and c[:3] == c[3:6]) * rd3,
            })

    df = pd.DataFrame(rows)
    rel_cols = (
        "dual_share_blend", "cmlm_share", "enc1_share", "lev_mbr_dual_sim",
        "sup_char_logp_best", "sup_anylen_align_best", "cand_out_ch_logp",
        "cand_out_bg_logp", "sup_exact_delta_prob",
    )
    grp = df.groupby("q_idx")
    rel_data = {}
    for col in rel_cols:
        rcol = f"{col}_rel_diff"
        rel_data[rcol] = df[col] - grp[col].transform("max")
        feat_names.append(rcol)

    df = pd.concat([df, pd.DataFrame(rel_data, index=df.index)], axis=1)
    df = df.astype({col: np.float32 for col in feat_names}, copy=False)
    return df, feat_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 2, 3])
    parser.add_argument("--cmlm-weights", nargs="+", type=float, default=[0.96, 1.03, 1.01])
    parser.add_argument("--enc1-folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--enc1-weights", nargs="+", type=float, default=[0.80, 0.88, 1.25, 1.35, 1.00])
    parser.add_argument("--max-cmlm", type=int, default=16)
    parser.add_argument("--max-enc1", type=int, default=8)
    parser.add_argument("--run-id", default="r16_20261203_dual_enc_reranker")
    parser.add_argument("--sub-name", default="sub_19_r16_20261203_dual_enc_reranker.csv")
    parser.add_argument("--smoke", action="store_true", help="Fast end-to-end check on 400 Fold-0 tasks")
    args = parser.parse_args()

    t0 = time.time()
    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")

    assert len(args.cmlm_weights) == len(args.folds)
    assert len(args.enc1_weights) == len(args.enc1_folds)

    q_parts, sup_parts, cmlm_all, enc1_all, fold_ids = [], [], [], [], []
    for f in args.folds:
        tids_f = sorted(folds_df.loc[folds_df["fold"] == f, "task_id"].tolist())
        if args.smoke:
            tids_f = tids_f[:350]
        qf = train[(train["task_id"].isin(tids_f)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
        q_parts.append(qf)
        sup_parts.append(train[(train["task_id"].isin(tids_f)) & (train["row_idx"] < 6)])
        cb = json.loads((ARTIFACTS_ACTIVE / f"oof_enc_cmlm_v1_f{f}_beams.json").read_text(encoding="utf-8"))
        eb = json.loads((ARTIFACTS_ACTIVE / f"oof_enc_only_v1_f{f}_beams.json").read_text(encoding="utf-8"))
        n_q_f = len(qf)
        cmlm_all.extend([[(str(w), float(s)) for w, s in row] for row in cb[:n_q_f]])
        enc1_all.extend([[(str(w), float(s)) for w, s in row] for row in eb[:n_q_f]])
        fold_ids.append(f)
        if args.smoke:
            break

    q_df = pd.concat(q_parts, ignore_index=True)
    sup_df = pd.concat(sup_parts, ignore_index=True)
    targets = q_df["output"].str.split(" ").str[-1].tolist()
    cmlm_solo_preds = [(b[0][0] if b else "a", b[1][0] if len(b) > 1 else "b") for b in cmlm_all]
    m_base = accuracy_at_k(targets, [p[0] for p in cmlm_solo_preds], [p[1] for p in cmlm_solo_preds])
    print(f"CMLM solo OOF over folds {fold_ids} (n={len(targets)}): Acc@1={m_base['acc_at_1']:.5f} | Acc@2={m_base['acc_at_2']:.5f}", flush=True)

    cand_df, feat_names = _build_r16_cand_df(
        q_df["task_id"].tolist(), q_df["input"].tolist(),
        cmlm_all, enc1_all, 2.0, 1.0,
        _build_task_support_feats(sup_df), _build_exact_delta_probs(sup_df),
        _build_align_models(sup_df), _build_rich_align_models(sup_df),
        targets=targets, max_cmlm=args.max_cmlm, max_enc1=args.max_enc1,
    )
    print(f"Built OOF cand_df shape={cand_df.shape} with {len(feat_names)} #18 features in {time.time()-t0:.1f}s", flush=True)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    uniq_tids = np.array(sorted(q_df["task_id"].unique().tolist()))
    tid_to_nest = {tid: nf for nf, (_, va) in enumerate(kf.split(uniq_tids)) for tid in uniq_tids[va]}
    cand_df["nest_fold"] = cand_df["tid"].map(tid_to_nest)

    res = _fit_eval_stack(cand_df, feat_names, targets, None, len(q_df), seed_offset=300)
    print(f"Dual-encoder r16 ({res['best_name']}) ALL-OOF CV: Acc@1={res['best_metrics']['acc_at_1']:.5f} | Acc@2={res['best_metrics']['acc_at_2']:.5f}", flush=True)

    best_div = 0.0
    best_div_m = res["best_metrics"]
    p1_oof, p2_oof = res["preds"]
    for da in (0.04, 0.08):
        p1_d, p2_d = _extract_top2_masked(cand_df, res["oof_scores"]["best"], len(q_df), ban_echo=True, div_alpha=da)
        md = accuracy_at_k(targets, p1_d, p2_d)
        print(f"  div_alpha={da:.2f}: Acc@2={md['acc_at_2']:.5f} (delta={md['acc_at_2']-res['best_metrics']['acc_at_2']:+.5f})", flush=True)
        if md["acc_at_2"] >= best_div_m["acc_at_2"] + 0.0002:
            best_div = da
            best_div_m = md
            p1_oof, p2_oof = p1_d, p2_d

    if args.smoke:
        print("SMOKE PASSED CLEANLY!", flush=True)
        return

    per_fold_metrics = {}
    off = 0
    for f, qf in zip(fold_ids, q_parts):
        m_len = len(qf)
        mf = accuracy_at_k(targets[off : off + m_len], p1_oof[off : off + m_len], p2_oof[off : off + m_len])
        mfb = accuracy_at_k(targets[off : off + m_len], [p[0] for p in cmlm_solo_preds[off : off + m_len]], [p[1] for p in cmlm_solo_preds[off : off + m_len]])
        per_fold_metrics[f"f{f}"] = {"rerank": mf, "cmlm_solo": mfb}
        print(f"  [Fold {f}] cmlm_solo={mfb['acc_at_2']:.5f} -> r16={mf['acc_at_2']:.5f} (delta={mf['acc_at_2']-mfb['acc_at_2']:+.5f})", flush=True)
        oof_f = np.array(list(zip(p1_oof[off : off + m_len], p2_oof[off : off + m_len])), dtype="<U64")
        op = ARTIFACTS_ACTIVE / f"oof_{args.run_id}_f{f}.npy"
        np.save(op, oof_f)
        write_meta_json(op, run_id=args.run_id, shape=list(oof_f.shape), dtype=str(oof_f.dtype), rows=m_len, fold=f, seed=42, producer="scripts/train_compliant_reranker_v2.py", status="active", note=f"Compliant #18 dual-encoder r16 Fold-{f} OOF.")
        off += m_len

    # Fuse multi-fold test beams with scale-normalized weights
    cmlm_test_raw = [json.loads((ARTIFACTS_ACTIVE / f"test_enc_cmlm_v1_f{k}_beams.json").read_text(encoding="utf-8")) for k in args.folds]
    enc1_test_raw = [json.loads((ARTIFACTS_ACTIVE / f"test_enc_only_v1_f{k}_beams.json").read_text(encoding="utf-8")) for k in args.enc1_folds]
    fused_cmlm_test = _fuse_beams_norm(cmlm_test_raw, args.cmlm_weights, args.max_cmlm)
    fused_enc1_test = _fuse_beams_norm(enc1_test_raw, args.enc1_weights, args.max_enc1)

    n_test = len(sample_sub)
    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_df = pd.concat([test_sup_t, train[train["task_id"].isin(test_tr_tids)]], ignore_index=True)

    t_cand, _ = _build_r16_cand_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(),
        fused_cmlm_test, fused_enc1_test, 1.0, 1.0,
        _build_task_support_feats(test_sup_df), _build_exact_delta_probs(test_sup_df),
        _build_align_models(test_sup_df), _build_rich_align_models(test_sup_df),
        targets=None, max_cmlm=args.max_cmlm, max_enc1=args.max_enc1,
    )
    t_scores = _score_bundle(res, t_cand, feat_names)
    p1_t, p2_t = _extract_top2_masked(t_cand, t_scores, n_test, ban_echo=True, div_alpha=best_div)

    bundle = {
        "models": res["models"], "zstats": res["zstats"], "mode": res["best_name"],
        "feat_names": feat_names, "div_alpha": best_div,
        "cmlm_weights": args.cmlm_weights, "enc1_weights": args.enc1_weights,
    }
    mp = ARTIFACTS_ACTIVE / f"model_{args.run_id}.joblib"
    joblib.dump(bundle, mp)
    write_meta_json(mp, run_id=args.run_id, shape=None, dtype="joblib", rows=len(cand_df), fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker_v2.py", status="active", note="FAQ #18-compliant dual-encoder 4-family r16 stack.")

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    tp = ARTIFACTS_ACTIVE / f"test_{args.run_id}.npy"
    np.save(tp, test_arr)
    write_meta_json(tp, run_id=args.run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=n_test, fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker_v2.py", status="active", note="Compliant #18 dual-encoder r16 test predictions.")

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sp = SUBMISSIONS_DIR / args.sub_name
    sub_out.to_csv(sp, index=False)

    metrics = {
        "run_id": args.run_id, "elapsed_sec": round(time.time() - t0, 2),
        "oof_folds": fold_ids, "cmlm_weights": args.cmlm_weights,
        "enc1_folds": args.enc1_folds, "enc1_weights": args.enc1_weights,
        "selected_mode": res["best_name"], "div_alpha": best_div,
        "overall_cv": best_div_m, "cmlm_solo_overall": m_base,
        "per_fold": per_fold_metrics, "n_features": len(feat_names),
    }
    met_p = ARTIFACTS_ACTIVE / f"metrics_{args.run_id}.json"
    met_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(met_p, run_id=args.run_id, shape=None, dtype="json", rows=len(targets), fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker_v2.py", status="active", note="Compliant #18 dual-encoder r16 metrics.")
    print(f"Saved {sp} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
