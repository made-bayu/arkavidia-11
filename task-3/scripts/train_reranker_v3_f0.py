from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from train_reranker_v2_f0 import (
    MODEL_REGISTRY,
    _build_task_support_feats,
    _char_sim,
    _cons_skel,
    _extract_top2,
    _first_cons,
    _last_vowel,
    _vow_skel,
)
from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    SUBMISSIONS_DIR,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)


def _beam_stats(beams: list[list[str | float]], tta_div: float) -> tuple[list[tuple[str, float]], dict]:
    items = [(str(w), float(s)) for w, s in beams if str(w)]
    if not items:
        items = [("a", 0.01)]
    items.sort(key=lambda x: -x[1])
    raw_sum = sum(s for _, s in items)
    top1_w, top1_s = items[0]
    top2_w, top2_s = items[1] if len(items) > 1 else ("b" if top1_w == "a" else "a", 0.0)
    probs_norm = [s / max(1e-9, raw_sum) for _, s in items]
    entropy = -sum(p * math.log(max(1e-12, p)) for p in probs_norm)
    meta = {
        "top1_w": top1_w,
        "top2_w": top2_w,
        "top1_p": top1_s / tta_div,
        "top2_p": top2_s / tta_div,
        "sum_p": raw_sum / tta_div,
        "gap12_p": (top1_s - top2_s) / tta_div,
        "top1_share": probs_norm[0],
        "top2_share": probs_norm[1] if len(probs_norm) > 1 else 0.0,
        "gap12_share": probs_norm[0] - (probs_norm[1] if len(probs_norm) > 1 else 0.0),
        "entropy": entropy,
        "n_beams": len(items),
        "raw_sum": raw_sum,
    }
    return items[:4], meta


def _build_exact_delta_probs(df_sup: pd.DataFrame) -> dict[str, tuple[dict[int, float], dict[tuple[int, int], float]]]:
    res: dict[str, tuple[dict[int, float], dict[tuple[int, int], float]]] = {}
    for tid, g in df_sup.groupby("task_id", sort=False):
        d_cnt: collections.Counter[int] = collections.Counter()
        ld_cnt: collections.Counter[tuple[int, int]] = collections.Counter()
        in_len_cnt: collections.Counter[int] = collections.Counter()
        n_w = 0
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                d = len(wo) - len(wi)
                d_cnt[d] += 1
                ld_cnt[(len(wi), d)] += 1
                in_len_cnt[len(wi)] += 1
                n_w += 1
        d_prob = {k: v / max(1, n_w) for k, v in d_cnt.items()}
        ld_prob = {k: v / max(1, in_len_cnt[k[0]]) for k, v in ld_cnt.items()}
        res[tid] = (d_prob, ld_prob)
    return res


def _build_v3_candidate_df(
    tids: list[str],
    inputs: list[str],
    prior_names: list[str],
    prior_weights: list[float],
    prior_arrays: list[np.ndarray],
    p01_beams: list[list[list[str | float]]],
    p01_tta_div: float,
    sup_feats: dict[str, dict],
    delta_probs: dict[str, tuple[dict[int, float], dict[tuple[int, int], float]]],
    targets: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    feat_names: list[str] = []
    for m in prior_names:
        feat_names.extend([f"in_{m}_p1", f"in_{m}_p2", f"sim_{m}_p1", f"sim_{m}_p2"])
    feat_names.extend([
        "p01_in_1", "p01_in_2", "p01_in_3", "p01_in_4", "p01_rank",
        "p01_raw_p", "p01_share", "p01_logp",
        "p01_top1_p", "p01_top2_p", "p01_sum_p", "p01_gap12_p",
        "p01_top1_share", "p01_gap12_share", "p01_entropy", "p01_n_beams",
        "p01_diff_top1_p", "p01_diff_top1_share",
        "p01_sim_1", "p01_sim_2", "len_diff_p01_1",
        "p01_sim_r08_p1", "p01_eq_r08_p1", "agree_p01_1_sym", "agree_p01_top2_r08",
        "n_p1_votes", "n_p2_votes", "n_total_votes", "w_prior_votes", "w_all_votes",
        "sym_p1_votes", "sym_any_votes", "non_p01_support", "p01_uncert_x_prior",
        "mbr_prior_sim", "mbr_all_sim", "n_unique_cands",
        "wc", "len_in", "len_cand", "len_delta", "len_ratio",
        "sup_exact_delta_prob", "sup_cond_len_delta_prob",
        "delta_diff_from_sup", "delta_eq_mode", "sup_mode_frac",
        "eq_in_last", "sim_in_fwd", "sim_in_rev", "cons_sim_in", "vow_sim_in",
        "same_cons_skel", "same_vow_skel", "same_cons_len", "same_vow_len", "same_first_ch",
        "cons_match_x_sup", "vow_match_x_sup", "pref1_match_x_sup",
        "fc_suffix_match", "lv_suffix_match", "is_pal_cand", "pal_x_sup",
        "sup_mean_delta", "sup_std_delta", "sup_frac_eq", "sup_frac_p2", "sup_pal_rate",
        "sup_cons_keep", "sup_vow_keep", "sup_pref1_keep",
    ])

    r08_idx = prior_names.index("r08") if "r08" in prior_names else -1
    sym_idxs = [prior_names.index(k) for k in ("r01", "r02", "r05", "r08") if k in prior_names]
    n = len(inputs)
    m_count = len(prior_names)

    for i in range(n):
        tid = tids[i]
        words = inputs[i].split(" ")
        wc = len(words)
        in_last = words[-1]
        in_cs = _cons_skel(in_last)
        in_vs = _vow_skel(in_last)
        in_fc = _first_cons(in_last)
        in_lv = _last_vowel(in_last)
        len_in = len(in_last)
        sf = sup_feats[tid]
        tgt = targets[i] if targets is not None else None

        preds_i = [(str(arr[i, 0]), str(arr[i, 1])) for arr in prior_arrays]
        p01_top4, bm = _beam_stats(p01_beams[i], p01_tta_div)
        p01_map: dict[str, tuple[int, float]] = {}
        for rk, (bw, bs) in enumerate(p01_top4, start=1):
            if bw not in p01_map:
                p01_map[bw] = (rk, bs)

        cands: list[str] = []
        seen: set[str] = set()
        for bw, _ in p01_top4:
            if bw and bw not in seen:
                seen.add(bw)
                cands.append(bw)
        for a, b in preds_i:
            for c in (a, b):
                if c and c not in seen:
                    seen.add(c)
                    cands.append(c)

        r08_p1 = preds_i[r08_idx][0] if r08_idx >= 0 else ""
        sim_p01_r08 = _char_sim(bm["top1_w"], r08_p1) if r08_p1 else 0.0
        eq_p01_r08 = int(bm["top1_w"] == r08_p1) if r08_p1 else 0
        n_uniq = len(cands)

        for c in cands:
            ld = len(c) - len_in
            row: dict[str, object] = {
                "q_idx": i,
                "tid": tid,
                "cand": c,
                "label": int(c == tgt) if tgt is not None else 0,
            }
            p1v = p2v = 0
            w_prior = 0.0
            mbr_p = 0.0
            wsum_p = 0.0
            for j in range(m_count):
                m = prior_names[j]
                mw = prior_weights[j]
                a, b = preds_i[j]
                in1 = int(c == a)
                in2 = int(c == b)
                row[f"in_{m}_p1"] = in1
                row[f"in_{m}_p2"] = in2
                s1 = _char_sim(c, a)
                s2 = _char_sim(c, b)
                row[f"sim_{m}_p1"] = s1
                row[f"sim_{m}_p2"] = s2
                p1v += in1
                p2v += in2
                w_prior += mw * (1.0 * in1 + 0.52 * in2)
                mbr_p += mw * (1.0 * s1 + 0.45 * s2)
                wsum_p += 1.45 * mw

            sym_p1 = sum(int(c == preds_i[j][0]) for j in sym_idxs)
            sym_any = sum(int(c == preds_i[j][0] or c == preds_i[j][1]) for j in sym_idxs)

            rk, raw_s = p01_map.get(c, (5, 0.0))
            raw_p = raw_s / p01_tta_div
            share = raw_s / max(1e-9, bm["raw_sum"])
            s_p01_1 = _char_sim(c, bm["top1_w"])
            s_p01_2 = _char_sim(c, bm["top2_w"])

            p01_vote = 6.5 * raw_p + 2.2 * float(rk == 1) + 1.0 * float(rk == 2) + 0.35 * float(rk == 3)
            mbr_all = (mbr_p + 6.0 * s_p01_1 + 2.2 * s_p01_2) / (wsum_p + 8.2)

            same_cs = int(_cons_skel(c) == in_cs)
            same_vs = int(_vow_skel(c) == in_vs)
            c_cs = _cons_skel(c)
            c_vs = _vow_skel(c)
            same_f = int(bool(c) and bool(in_last) and c[0] == in_last[0])
            fc_m = float(sf["fc_rate"]) if (sf["fc_ch"] and len(c) >= 3 and c.endswith(in_fc + sf["fc_ch"])) else 0.0
            lv_m = float(sf["lv_rate"]) if (sf["lv_ch"] and len(c) >= 3 and c.endswith(in_lv + sf["lv_ch"])) else 0.0
            is_pal = int(len(c) >= 3 and c == c[::-1])
            d_prob, ld_prob = delta_probs[tid]
            r08_hit = int(r08_idx >= 0 and (c == preds_i[r08_idx][0] or c == preds_i[r08_idx][1]))

            row.update({
                "p01_in_1": int(rk == 1),
                "p01_in_2": int(rk == 2),
                "p01_in_3": int(rk == 3),
                "p01_in_4": int(rk == 4),
                "p01_rank": rk,
                "p01_raw_p": raw_p,
                "p01_share": share,
                "p01_logp": math.log(max(1e-6, raw_p)),
                "p01_top1_p": bm["top1_p"],
                "p01_top2_p": bm["top2_p"],
                "p01_sum_p": bm["sum_p"],
                "p01_gap12_p": bm["gap12_p"],
                "p01_top1_share": bm["top1_share"],
                "p01_gap12_share": bm["gap12_share"],
                "p01_entropy": bm["entropy"],
                "p01_n_beams": bm["n_beams"],
                "p01_diff_top1_p": bm["top1_p"] - raw_p,
                "p01_diff_top1_share": bm["top1_share"] - share,
                "p01_sim_1": s_p01_1,
                "p01_sim_2": s_p01_2,
                "len_diff_p01_1": len(c) - len(bm["top1_w"]),
                "p01_sim_r08_p1": sim_p01_r08,
                "p01_eq_r08_p1": eq_p01_r08,
                "agree_p01_1_sym": int(rk == 1 and sym_any > 0),
                "agree_p01_top2_r08": int(rk <= 2 and r08_hit > 0),
                "n_p1_votes": p1v + int(rk == 1),
                "n_p2_votes": p2v + int(rk == 2),
                "n_total_votes": p1v + p2v + int(rk <= 2),
                "w_prior_votes": w_prior,
                "w_all_votes": w_prior + p01_vote,
                "sym_p1_votes": sym_p1,
                "sym_any_votes": sym_any,
                "non_p01_support": int((p1v + p2v) > 0),
                "p01_uncert_x_prior": (1.0 - bm["top1_p"]) * w_prior,
                "mbr_prior_sim": mbr_p / max(1e-6, wsum_p),
                "mbr_all_sim": mbr_all,
                "n_unique_cands": n_uniq,
                "wc": wc,
                "len_in": len_in,
                "len_cand": len(c),
                "len_delta": ld,
                "len_ratio": len(c) / max(1.0, float(len_in)),
                "sup_exact_delta_prob": d_prob.get(ld, 0.0),
                "sup_cond_len_delta_prob": ld_prob.get((len_in, ld), -0.1),
                "delta_diff_from_sup": abs(ld - sf["sup_mean_delta"]),
                "delta_eq_mode": int(ld == round(sf["sup_mode_delta"])),
                "sup_mode_frac": sf["sup_mode_frac"],
                "eq_in_last": int(c == in_last),
                "sim_in_fwd": _char_sim(c, in_last),
                "sim_in_rev": _char_sim(c, in_last[::-1]),
                "cons_sim_in": _char_sim(c_cs, in_cs),
                "vow_sim_in": _char_sim(c_vs, in_vs),
                "same_cons_skel": same_cs,
                "same_vow_skel": same_vs,
                "same_cons_len": int(len(c_cs) == len(in_cs)),
                "same_vow_len": int(len(c_vs) == len(in_vs)),
                "same_first_ch": same_f,
                "cons_match_x_sup": same_cs * sf["sup_cons_keep"],
                "vow_match_x_sup": same_vs * sf["sup_vow_keep"],
                "pref1_match_x_sup": same_f * sf["sup_pref1_keep"],
                "fc_suffix_match": fc_m,
                "lv_suffix_match": lv_m,
                "is_pal_cand": is_pal,
                "pal_x_sup": is_pal * sf["sup_pal_rate"],
                "sup_mean_delta": sf["sup_mean_delta"],
                "sup_std_delta": sf["sup_std_delta"],
                "sup_frac_eq": sf["sup_frac_eq"],
                "sup_frac_p2": sf["sup_frac_p2"],
                "sup_pal_rate": sf["sup_pal_rate"],
                "sup_cons_keep": sf["sup_cons_keep"],
                "sup_vow_keep": sf["sup_vow_keep"],
                "sup_pref1_keep": sf["sup_pref1_keep"],
            })
            rows.append(row)

    df = pd.DataFrame(rows)
    for col in ("w_prior_votes", "w_all_votes", "mbr_all_sim", "sup_exact_delta_prob"):
        q_max = df.groupby("q_idx")[col].transform("max")
        df[f"{col}_rel_diff"] = df[col] - q_max
        feat_names.append(f"{col}_rel_diff")
    return df, feat_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priors", nargs="+", default=["r01", "r02", "r04", "r04b", "r05", "r08"])
    parser.add_argument("--p01-oof-beams", default=str(ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f0_beams.json"))
    parser.add_argument("--p01-oof-tta", type=float, default=3.0)
    parser.add_argument("--p01-test-beams", default="")
    parser.add_argument("--p01-test-tta", type=float, default=3.0)
    parser.add_argument("--run-id", default="r11_20261201_lgbm_reranker_v4")
    parser.add_argument("--sub-prefix", default="sub_12")
    parser.add_argument("--oof-only", action="store_true")
    args = parser.parse_args()

    prior_names = args.priors
    prior_weights = [MODEL_REGISTRY[m][2] for m in prior_names]
    oof_arrays = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][0]) for m in prior_names]
    p01_oof_beams = json.loads(Path(args.p01_oof_beams).read_text(encoding="utf-8"))

    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    f0_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())

    q0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
    sup0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] < 6)]
    f0_sup_feats = _build_task_support_feats(sup0)
    f0_delta_probs = _build_exact_delta_probs(sup0)
    targets = q0["output"].str.split(" ").str[-1].tolist()

    oof_p01_f0 = np.load(ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f0.npy")
    m_p01 = accuracy_at_k(targets, oof_p01_f0[:, 0], oof_p01_f0[:, 1])
    print(f"Verified p01_v2 Fold 0 solo: Acc@1={m_p01['acc_at_1']:.5f} | Acc@2={m_p01['acc_at_2']:.5f}")

    cand_f0, feat_names = _build_v3_candidate_df(
        q0["task_id"].tolist(),
        q0["input"].tolist(),
        prior_names,
        prior_weights,
        oof_arrays,
        p01_oof_beams,
        args.p01_oof_tta,
        f0_sup_feats,
        f0_delta_probs,
        targets=targets,
    )
    pool_hit = cand_f0.groupby("q_idx")["label"].max().mean()
    print(f"Candidates DF: {cand_f0.shape} | feats={len(feat_names)} | pos={cand_f0['label'].mean():.4f} | pool_ceiling={pool_hit:.5f}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    f0_arr_tids = np.array(f0_tids)
    tid_to_nest = {tid: nf for nf, (_, va_idx) in enumerate(kf.split(f0_arr_tids)) for tid in f0_arr_tids[va_idx]}
    cand_f0["nest_fold"] = cand_f0["tid"].map(tid_to_nest)

    lgb_params = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "n_estimators": 600,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 8,
    }
    rank_params = {
        "objective": "lambdarank",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "n_estimators": 600,
        "random_state": 43,
        "verbose": -1,
        "n_jobs": 8,
    }

    scores_bin = np.zeros(len(cand_f0), dtype=np.float64)
    scores_rnk = np.zeros(len(cand_f0), dtype=np.float64)
    for nf in range(5):
        tr_m = cand_f0["nest_fold"] != nf
        va_m = cand_f0["nest_fold"] == nf
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(cand_f0.loc[tr_m, feat_names], cand_f0.loc[tr_m, "label"])
        scores_bin[va_m] = clf.predict_proba(cand_f0.loc[va_m, feat_names])[:, 1]

        tr_df = cand_f0.loc[tr_m]
        grps = tr_df.groupby("q_idx", sort=False).size().to_numpy()
        rnk = lgb.LGBMRanker(**rank_params)
        rnk.fit(tr_df[feat_names], tr_df["label"], group=grps)
        scores_rnk[va_m] = rnk.predict(cand_f0.loc[va_m, feat_names])

    sc_bin_z = (scores_bin - scores_bin.mean()) / max(1e-8, scores_bin.std())
    sc_rnk_z = (scores_rnk - scores_rnk.mean()) / max(1e-8, scores_rnk.std())

    mode_results = []
    for name, sc_arr in [
        ("binary", scores_bin),
        ("rank", scores_rnk),
        ("blend_50", 0.5 * sc_bin_z + 0.5 * sc_rnk_z),
        ("blend_70_bin", 0.7 * sc_bin_z + 0.3 * sc_rnk_z),
        ("blend_30_bin", 0.3 * sc_bin_z + 0.7 * sc_rnk_z),
    ]:
        p1, p2 = _extract_top2(cand_f0, sc_arr, len(q0))
        m = accuracy_at_k(targets, p1, p2)
        mode_results.append((name, m, sc_arr, p1, p2))
        print(f"  [{name:13s}] Acc@1={m['acc_at_1']:.5f} | Acc@2={m['acc_at_2']:.5f} (vs p01 {m['acc_at_2']-m_p01['acc_at_2']:+.5f})")

    best_name, m_best, best_sc, p1_nest, p2_nest = max(mode_results, key=lambda x: x[1]["acc_at_2"])
    # Check win/loss vs p01 solo
    p01_hit = [t in (a, b) for t, (a, b) in zip(targets, oof_p01_f0)]
    rr_hit = [t in (a, b) for t, a, b in zip(targets, p1_nest, p2_nest)]
    gained = sum(r and not p for r, p in zip(rr_hit, p01_hit))
    lost = sum(p and not r for r, p in zip(rr_hit, p01_hit))
    print(f"Selected [{best_name}] Fold 0 Nested: Acc@1={m_best['acc_at_1']:.5f} | Acc@2={m_best['acc_at_2']:.5f} | gained=+{gained} lost=-{lost} net=+{gained-lost}")

    # Subgroup check
    wc_arr = q0["input"].str.split().str.len().to_numpy()
    for lbl, mask in [("wc==1", wc_arr == 1), ("wc>=2", wc_arr >= 2)]:
        idx = np.where(mask)[0]
        m_sub = accuracy_at_k([targets[k] for k in idx], [p1_nest[k] for k in idx], [p2_nest[k] for k in idx])
        m_p_sub = accuracy_at_k([targets[k] for k in idx], oof_p01_f0[idx, 0], oof_p01_f0[idx, 1])
        print(f"  [{lbl:5s} n={len(idx)}] rerank={m_sub['acc_at_2']:.5f} vs p01={m_p_sub['acc_at_2']:.5f} ({m_sub['acc_at_2']-m_p_sub['acc_at_2']:+.5f})")

    full_clf = lgb.LGBMClassifier(**lgb_params)
    full_clf.fit(cand_f0[feat_names], cand_f0["label"])
    imp = sorted(zip(feat_names, full_clf.feature_importances_), key=lambda x: -x[1])[:15]
    print("Top 15 Binary importances:", [(k, int(v)) for k, v in imp])

    if args.oof_only or not args.p01_test_beams or not Path(args.p01_test_beams).exists():
        print("OOF benchmark complete (--oof-only or no test beams provided). Exiting cleanly.")
        return

    full_grps = cand_f0.groupby("q_idx", sort=False).size().to_numpy()
    full_rnk = lgb.LGBMRanker(**rank_params)
    full_rnk.fit(cand_f0[feat_names], cand_f0["label"], group=full_grps)

    test_arrays = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][1]) for m in prior_names]
    p01_test_beams = json.loads(Path(args.p01_test_beams).read_text(encoding="utf-8"))
    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_tr = train[train["task_id"].isin(test_tr_tids)]
    test_sup_df = pd.concat([test_sup_t, test_sup_tr], ignore_index=True)
    test_sup_feats = _build_task_support_feats(test_sup_df)
    test_delta_probs = _build_exact_delta_probs(test_sup_df)

    cand_test, _ = _build_v3_candidate_df(
        test_q["task_id"].tolist(),
        test_q["input"].tolist(),
        prior_names,
        prior_weights,
        test_arrays,
        p01_test_beams,
        args.p01_test_tta,
        test_sup_feats,
        test_delta_probs,
        targets=None,
    )
    tb = full_clf.predict_proba(cand_test[feat_names])[:, 1]
    tr = full_rnk.predict(cand_test[feat_names])
    tb_z = (tb - scores_bin.mean()) / max(1e-8, scores_bin.std())
    tr_z = (tr - scores_rnk.mean()) / max(1e-8, scores_rnk.std())
    if best_name == "binary":
        test_scores = tb
    elif best_name == "rank":
        test_scores = tr
    elif best_name == "blend_50":
        test_scores = 0.5 * tb_z + 0.5 * tr_z
    elif best_name == "blend_70_bin":
        test_scores = 0.7 * tb_z + 0.3 * tr_z
    else:
        test_scores = 0.3 * tb_z + 0.7 * tr_z

    p1_t, p2_t = _extract_top2(cand_test, test_scores, len(sample_sub))
    run_id = args.run_id
    bundle = {
        "mode": best_name,
        "clf": full_clf,
        "rnk": full_rnk,
        "feat_names": feat_names,
        "bin_mean": float(scores_bin.mean()),
        "bin_std": float(scores_bin.std()),
        "rnk_mean": float(scores_rnk.mean()),
        "rnk_std": float(scores_rnk.std()),
        "priors": prior_names,
    }
    model_path = ARTIFACTS_ACTIVE / f"model_{run_id}_f0.joblib"
    joblib.dump(bundle, model_path)
    write_meta_json(
        model_path, run_id=run_id, shape=None, dtype="joblib", rows=len(cand_f0), fold=0, seed=42,
        producer="scripts/train_reranker_v3_f0.py", status="active", note=f"Reranker v3 (v4) over {prior_names} + p01_v2."
    )

    oof_arr = np.array(list(zip(p1_nest, p2_nest)), dtype="<U64")
    oof_path = ARTIFACTS_ACTIVE / f"oof_{run_id}_f0.npy"
    np.save(oof_path, oof_arr)
    write_meta_json(
        oof_path, run_id=run_id, shape=list(oof_arr.shape), dtype=str(oof_arr.dtype), rows=len(oof_arr),
        fold=0, seed=42, producer="scripts/train_reranker_v3_f0.py", status="active", note="Nested-CV Fold 0 reranker v3 OOF."
    )

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    test_path = ARTIFACTS_ACTIVE / f"test_{run_id}.npy"
    np.save(test_path, test_arr)
    write_meta_json(
        test_path, run_id=run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=len(test_arr),
        fold=0, seed=42, producer="scripts/train_reranker_v3_f0.py", status="active", note="Reranker v3 test predictions."
    )

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sub_name = f"{args.sub_prefix}_{run_id}.csv"
    sub_path = SUBMISSIONS_DIR / sub_name
    sub_out.to_csv(sub_path, index=False)

    metrics = {
        "run_id": run_id,
        "priors": prior_names,
        "selected_mode": best_name,
        "nested_cv_fold0": m_best,
        "p01_v2_solo_fold0": m_p01,
        "pool_ceiling": float(pool_hit),
        "gained_over_p01": gained,
        "lost_vs_p01": lost,
    }
    metrics_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(
        metrics_path, run_id=run_id, shape=None, dtype="json", rows=None,
        fold=0, seed=42, producer="scripts/train_reranker_v3_f0.py", status="active", note="Nested-CV reranker v3 metrics."
    )
    print(f"Saved {sub_path} and metrics.")


if __name__ == "__main__":
    main()
