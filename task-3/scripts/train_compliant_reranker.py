from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from train_reranker_v2_f0 import _build_task_support_feats, _char_sim, _cons_skel, _first_cons, _last_vowel, _vow_skel
from train_reranker_v3_f0 import _beam_stats, _build_exact_delta_probs
from train_reranker_v4_multifold import (
    _build_align_models,
    _extract_top2_masked,
    _fit_eval_stack,
    _lev_sim,
    _rot_l,
    _score_bundle,
    _score_word_align,
)
from utils import ARTIFACTS_ACTIVE, ARTIFACTS_EVIDENCE, SUBMISSIONS_DIR, VOWELS, accuracy_at_k, load_raw_data, write_meta_json


def _build_compliant_cand_df(
    tids: list[str],
    inputs: list[str],
    enc_beams: list[list[list[str | float]]],
    enc_tta_div: float,
    sup_feats: dict[str, dict],
    delta_probs: dict[str, tuple[dict[int, float], dict[tuple[int, int], float]]],
    align_models: dict[str, tuple],
    targets: list[str] | None = None,
    max_beams: int = 8,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly #18-compliant candidate features solely from Encoder beams and automatic EDA stats."""
    rows = []
    feat_names = [
        "enc_rank", "enc_raw_p", "enc_share", "enc_logp", "enc_ratio_top1", "enc_log_ratio_top1",
        "enc_top1_p", "enc_top2_p", "enc_sum_p", "enc_gap12_p", "enc_top1_share", "enc_gap12_share",
        "enc_entropy", "enc_n_beams", "enc_diff_top1_p", "enc_diff_top1_share",
        "enc_sim_1", "enc_sim_2", "lev_sim_enc_1", "lev_sim_enc_2", "lev_mbr_enc_sim",
        "wc", "len_in", "len_cand", "len_delta", "len_ratio", "vow_cnt_diff",
        "sup_exact_delta_prob", "sup_cond_len_delta_prob", "delta_diff_from_sup", "delta_eq_mode", "sup_mode_frac",
        "eq_in_last", "sim_in_fwd", "sim_in_rev", "lev_sim_in", "lev_sim_in_rev", "lev_sim_sorted_in",
        "cons_sim_in", "vow_sim_in", "same_cons_skel", "same_vow_skel", "same_cons_len", "same_vow_len", "same_first_ch",
        "cons_match_x_sup", "vow_match_x_sup", "pref1_match_x_sup", "fc_suffix_match", "lv_suffix_match",
        "is_pal_cand", "pal_x_sup", "sup_mean_delta", "sup_std_delta", "sup_frac_eq", "sup_frac_p2", "sup_pal_rate",
        "sup_cons_keep", "sup_vow_keep", "sup_pref1_keep",
        "sup_char_logp_id", "sup_char_logp_rev", "sup_char_logp_rot", "sup_char_logp_best",
        "cand_out_ch_logp", "cand_out_bg_logp", "cand_redup2_x_sup", "cand_redup3_x_sup",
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
        sf = sup_feats[tid]
        d_prob, ld_prob = delta_probs[tid]
        norm_maps, ch_logp, ch_def, bg_logp, bg_def, rd2, rd3 = align_models[tid]
        tgt = targets[i] if targets is not None else None

        items = [(str(w), float(s)) for w, s in enc_beams[i] if str(w)]
        if not items:
            items = [("a", 0.5), ("b", 0.1)]
        items.sort(key=lambda x: -x[1])
        _, bm = _beam_stats(items[:4], enc_tta_div)
        top_cands = items[:max_beams]
        sum_all = max(1e-9, sum(s for _, s in top_cands))
        top1_p = max(1e-9, bm["top1_p"])

        for rk, (c, raw_s) in enumerate(top_cands, start=1):
            raw_p = raw_s / enc_tta_div
            share = raw_s / sum_all
            ld = len(c) - len_in
            lc = len(c)
            s_e1 = _char_sim(c, bm["top1_w"])
            s_e2 = _char_sim(c, bm["top2_w"])
            ls1 = _lev_sim(c, bm["top1_w"])
            ls2 = _lev_sim(c, bm["top2_w"])
            lev_mbr = sum((bs / sum_all) * _lev_sim(c, bw) for bw, bs in top_cands)

            c_cs = _cons_skel(c)
            c_vs = _vow_skel(c)
            same_cs = int(c_cs == in_cs)
            same_vs = int(c_vs == in_vs)
            same_f = int(bool(c) and bool(in_last) and c[0] == in_last[0])
            fc_m = float(sf["fc_rate"]) if (sf["fc_ch"] and lc >= 3 and c.endswith(in_fc + sf["fc_ch"])) else 0.0
            lv_m = float(sf["lv_rate"]) if (sf["lv_ch"] and lc >= 3 and c.endswith(in_lv + sf["lv_ch"])) else 0.0
            is_pal = int(lc >= 3 and c == c[::-1])

            forms = (in_last, in_last[::-1], _rot_l(in_last, 1), _rot_l(in_last, 2), in_last[-1:] + in_last[:-1])
            s_id = _score_word_align(forms[0], c, norm_maps[0][1]) if norm_maps[0][0] > 0 else -3.26
            s_rev = _score_word_align(forms[1], c, norm_maps[1][1]) if norm_maps[1][0] > 0 else -3.26
            s_rot = max(_score_word_align(forms[k], c, norm_maps[k][1]) if norm_maps[k][0] > 0 else -3.26 for k in (2, 3, 4))
            bg_lp = sum(bg_logp.get(a + b, bg_def) for a, b in zip(c, c[1:])) / (lc - 1) if lc >= 2 else bg_def

            rows.append({
                "q_idx": i, "tid": tid, "cand": c, "label": int(c == tgt) if tgt is not None else 0,
                "enc_rank": rk, "enc_raw_p": raw_p, "enc_share": share, "enc_logp": math.log(max(1e-6, raw_p)),
                "enc_ratio_top1": raw_p / top1_p, "enc_log_ratio_top1": math.log((raw_p + 1e-5) / (top1_p + 1e-5)),
                "enc_top1_p": bm["top1_p"], "enc_top2_p": bm["top2_p"], "enc_sum_p": bm["sum_p"],
                "enc_gap12_p": bm["gap12_p"], "enc_top1_share": bm["top1_share"], "enc_gap12_share": bm["gap12_share"],
                "enc_entropy": bm["entropy"], "enc_n_beams": len(top_cands),
                "enc_diff_top1_p": bm["top1_p"] - raw_p, "enc_diff_top1_share": bm["top1_share"] - share,
                "enc_sim_1": s_e1, "enc_sim_2": s_e2, "lev_sim_enc_1": ls1, "lev_sim_enc_2": ls2, "lev_mbr_enc_sim": lev_mbr,
                "wc": wc, "len_in": len_in, "len_cand": lc, "len_delta": ld, "len_ratio": lc / max(1.0, float(len_in)),
                "vow_cnt_diff": sum(1 for ch in c if ch in VOWELS) - in_vow_cnt,
                "sup_exact_delta_prob": d_prob.get(ld, 0.0), "sup_cond_len_delta_prob": ld_prob.get((len_in, ld), -0.1),
                "delta_diff_from_sup": abs(ld - sf["sup_mean_delta"]), "delta_eq_mode": int(ld == round(sf["sup_mode_delta"])),
                "sup_mode_frac": sf["sup_mode_frac"], "eq_in_last": int(c == in_last),
                "sim_in_fwd": _char_sim(c, in_last), "sim_in_rev": _char_sim(c, in_last[::-1]),
                "lev_sim_in": _lev_sim(c, in_last), "lev_sim_in_rev": _lev_sim(c, in_last[::-1]),
                "lev_sim_sorted_in": _lev_sim("".join(sorted(c)), in_sorted),
                "cons_sim_in": _char_sim(c_cs, in_cs), "vow_sim_in": _char_sim(c_vs, in_vs),
                "same_cons_skel": same_cs, "same_vow_skel": same_vs,
                "same_cons_len": int(len(c_cs) == len(in_cs)), "same_vow_len": int(len(c_vs) == len(in_vs)), "same_first_ch": same_f,
                "cons_match_x_sup": same_cs * sf["sup_cons_keep"], "vow_match_x_sup": same_vs * sf["sup_vow_keep"],
                "pref1_match_x_sup": same_f * sf["sup_pref1_keep"], "fc_suffix_match": fc_m, "lv_suffix_match": lv_m,
                "is_pal_cand": is_pal, "pal_x_sup": is_pal * sf["sup_pal_rate"],
                "sup_mean_delta": sf["sup_mean_delta"], "sup_std_delta": sf["sup_std_delta"],
                "sup_frac_eq": sf["sup_frac_eq"], "sup_frac_p2": sf["sup_frac_p2"], "sup_pal_rate": sf["sup_pal_rate"],
                "sup_cons_keep": sf["sup_cons_keep"], "sup_vow_keep": sf["sup_vow_keep"], "sup_pref1_keep": sf["sup_pref1_keep"],
                "sup_char_logp_id": s_id, "sup_char_logp_rev": s_rev, "sup_char_logp_rot": s_rot,
                "sup_char_logp_best": max(s_id, s_rev, s_rot),
                "cand_out_ch_logp": sum(ch_logp.get(ch, ch_def) for ch in c) / max(1, lc),
                "cand_out_bg_logp": bg_lp,
                "cand_redup2_x_sup": float(lc >= 4 and c[:2] == c[2:4]) * rd2,
                "cand_redup3_x_sup": float(lc >= 6 and c[:3] == c[3:6]) * rd3,
            })

    df = pd.DataFrame(rows)
    for col in ("enc_raw_p", "lev_mbr_enc_sim", "sup_char_logp_best", "cand_out_ch_logp", "sup_exact_delta_prob"):
        q_max = df.groupby("q_idx")[col].transform("max")
        rcol = f"{col}_rel_diff"
        df[rcol] = df[col] - q_max
        feat_names.append(rcol)
    return df, feat_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--fold-weights", nargs="+", type=float, default=[0.90, 0.90, 0.95, 1.35, 0.95])
    parser.add_argument("--enc-prefix", default="enc_only_v1")
    parser.add_argument("--max-beams", type=int, default=8)
    parser.add_argument("--oof-tta", type=float, default=1.0)
    parser.add_argument("--test-tta", type=float, default=5.0)
    parser.add_argument("--run-id", default="r13_20261202_compliant_enc_reranker")
    parser.add_argument("--sub-name", default="sub_16_r13_20261202_compliant_enc_reranker.csv")
    parser.add_argument("--fused-sub-name", default="")
    parser.add_argument("--fuse-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")

    fw = args.fold_weights
    assert len(fw) == len(args.folds)
    w_sum = sum(fw)

    # Fuse multi-fold encoder test beams cleanly
    f_test_beams = [json.loads((ARTIFACTS_ACTIVE / f"test_{args.enc_prefix}_f{k}_beams.json").read_text(encoding="utf-8")) for k in args.folds]
    n_test = len(sample_sub)
    fused_test_beams = []
    fused_preds = []
    for i in range(n_test):
        agg: dict[str, float] = {}
        for bl, w in zip(f_test_beams, fw):
            for word, sc in bl[i]:
                ws = str(word).strip()
                if ws:
                    agg[ws] = agg.get(ws, 0.0) + w * (float(sc) / args.test_tta) / w_sum
        items = sorted(agg.items(), key=lambda x: -x[1])
        p1 = items[0][0] if items else "a"
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        fused_preds.append((p1, p2))
        fused_test_beams.append([(w, float(s)) for w, s in items[: args.max_beams]])

    fused_sub = sample_sub[["row_id"]].copy()
    fused_sub["pred_1"] = [p[0] for p in fused_preds]
    fused_sub["pred_2"] = [p[1] for p in fused_preds]
    fn_fused = args.fused_sub_name or (f"sub_{args.enc_prefix}_{len(args.folds)}fold_wt.csv" if args.enc_prefix != "enc_only_v1" else f"sub_enc_only_{len(args.folds)}fold_wt.csv")
    fused_csv = SUBMISSIONS_DIR / fn_fused
    fused_sub.to_csv(fused_csv, index=False)
    print(f"Saved pure encoder {len(args.folds)}-fold weighted CSV: {fused_csv}", flush=True)
    if args.fuse_only:
        return

    # Load all available Encoder OOF beams among args.folds
    q_parts, sup_parts, beam_all, enc_arr_parts, fold_ids = [], [], [], [], []
    for f in args.folds:
        bp = ARTIFACTS_ACTIVE / f"oof_{args.enc_prefix}_f{f}_beams.json"
        if not bp.exists():
            continue
        tids_f = sorted(folds_df.loc[folds_df["fold"] == f, "task_id"].tolist())
        qf = train[(train["task_id"].isin(tids_f)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
        q_parts.append(qf)
        sup_parts.append(train[(train["task_id"].isin(tids_f)) & (train["row_idx"] < 6)])
        beam_all.extend(json.loads(bp.read_text(encoding="utf-8")))
        enc_arr_parts.append(np.load(ARTIFACTS_ACTIVE / f"oof_{args.enc_prefix}_f{f}.npy"))
        fold_ids.append(f)

    assert q_parts, "No Encoder OOF beam files found in artifacts/active/!"
    q_df = pd.concat(q_parts, ignore_index=True)
    sup_df = pd.concat(sup_parts, ignore_index=True)
    targets = q_df["output"].str.split(" ").str[-1].tolist()
    enc_arr = np.concatenate(enc_arr_parts, axis=0)
    m_base = accuracy_at_k(targets, enc_arr[:, 0], enc_arr[:, 1])
    print(f"Encoder solo OOF over folds {fold_ids} (n={len(targets)}): Acc@1={m_base['acc_at_1']:.5f} | Acc@2={m_base['acc_at_2']:.5f}")

    sup_feats = _build_task_support_feats(sup_df)
    delta_probs = _build_exact_delta_probs(sup_df)
    align_models = _build_align_models(sup_df)
    cand_df, feat_names = _build_compliant_cand_df(
        q_df["task_id"].tolist(), q_df["input"].tolist(), beam_all, args.oof_tta,
        sup_feats, delta_probs, align_models, targets=targets, max_beams=args.max_beams
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    uniq_tids = np.array(sorted(q_df["task_id"].unique().tolist()))
    tid_to_nest = {tid: nf for nf, (_, va) in enumerate(kf.split(uniq_tids)) for tid in uniq_tids[va]}
    cand_df["nest_fold"] = cand_df["tid"].map(tid_to_nest)

    res = _fit_eval_stack(cand_df, feat_names, targets, None, len(q_df), seed_offset=200)
    print(f"Compliant reranker ({res['best_name']}) ALL-OOF CV: Acc@1={res['best_metrics']['acc_at_1']:.5f} | Acc@2={res['best_metrics']['acc_at_2']:.5f}", flush=True)
    p1_oof, p2_oof = res["preds"]
    per_fold_metrics = {}
    off = 0
    for f, qf in zip(fold_ids, q_parts):
        m_len = len(qf)
        mf = accuracy_at_k(targets[off : off + m_len], p1_oof[off : off + m_len], p2_oof[off : off + m_len])
        mfb = accuracy_at_k(targets[off : off + m_len], enc_arr[off : off + m_len, 0], enc_arr[off : off + m_len, 1])
        per_fold_metrics[f"f{f}"] = {"rerank": mf, "encoder_solo": mfb}
        print(f"  [Fold {f}] encoder_solo={mfb['acc_at_2']:.5f} -> rerank={mf['acc_at_2']:.5f} (delta={mf['acc_at_2']-mfb['acc_at_2']:+.5f})", flush=True)
        oof_f = np.array(list(zip(p1_oof[off : off + m_len], p2_oof[off : off + m_len])), dtype="<U64")
        op = ARTIFACTS_ACTIVE / f"oof_{args.run_id}_f{f}.npy"
        np.save(op, oof_f)
        write_meta_json(op, run_id=args.run_id, shape=list(oof_f.shape), dtype=str(oof_f.dtype), rows=m_len, fold=f, seed=42, producer="scripts/train_compliant_reranker.py", status="active", note=f"Compliant #18 reranker Fold-{f} OOF.")
        off += m_len

    # Score fused test beams
    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_df = pd.concat([test_sup_t, train[train["task_id"].isin(test_tr_tids)]], ignore_index=True)
    t_cand, _ = _build_compliant_cand_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(), fused_test_beams, 1.0,
        _build_task_support_feats(test_sup_df), _build_exact_delta_probs(test_sup_df), _build_align_models(test_sup_df), targets=None, max_beams=args.max_beams
    )
    t_scores = _score_bundle(res, t_cand, feat_names)
    p1_t, p2_t = _extract_top2_masked(t_cand, t_scores, n_test, ban_echo=True, div_alpha=0.0)

    bundle = {"models": res["models"], "zstats": res["zstats"], "mode": res["best_name"], "feat_names": feat_names, "fold_weights": fw}
    mp = ARTIFACTS_ACTIVE / f"model_{args.run_id}.joblib"
    joblib.dump(bundle, mp)
    write_meta_json(mp, run_id=args.run_id, shape=None, dtype="joblib", rows=len(cand_df), fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker.py", status="active", note="FAQ #18-compliant 4-family stack over Encoder-Only beams.")

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    tp = ARTIFACTS_ACTIVE / f"test_{args.run_id}.npy"
    np.save(tp, test_arr)
    write_meta_json(tp, run_id=args.run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=n_test, fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker.py", status="active", note="Compliant #18 reranker test predictions.")

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sp = SUBMISSIONS_DIR / args.sub_name
    sub_out.to_csv(sp, index=False)

    metrics = {
        "run_id": args.run_id, "elapsed_sec": round(time.time() - t0, 2),
        "oof_folds": fold_ids, "fold_weights": fw, "selected_mode": res["best_name"],
        "overall_cv": res["best_metrics"], "encoder_solo_overall": m_base, "per_fold": per_fold_metrics,
    }
    met_p = ARTIFACTS_ACTIVE / f"metrics_{args.run_id}.json"
    met_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(met_p, run_id=args.run_id, shape=None, dtype="json", rows=len(targets), fold=f"folds_{''.join(map(str, fold_ids))}", seed=42, producer="scripts/train_compliant_reranker.py", status="active", note="Compliant #18 reranker metrics.")
    print(f"Saved {sp} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
