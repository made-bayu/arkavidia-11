from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    SUBMISSIONS_DIR,
    VOWELS,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)

MODEL_REGISTRY = {
    "r01": ("oof_r01_20261130_transducer_baseline_f0.npy", "test_r01_20261130_transducer_baseline.npy", 1.0),
    "r02": ("oof_r02_20261130_transducer_v2_f0.npy", "test_r02_20261130_transducer_v2.npy", 1.6),
    "r04": ("oof_r04_20261130_ic_multiquery_f0.npy", "test_r04_20261130_ic_multiquery_f0.npy", 0.9),
    "r04b": ("oof_r04b_20261130_ic_multiquery_resume_f0.npy", "test_r04b_20261130_ic_multiquery_resume_f0.npy", 1.15),
    "r05": ("oof_r05_20261130_r02_refiner_f0.npy", "test_r05_20261130_r02_refiner_f0.npy", 1.7),
    "r08": ("oof_r08_20261130_transducer_v3_f0.npy", "test_r08_20261130_transducer_v3.npy", 2.4),
}


def _char_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    m = min(len(a), len(b))
    d = max(len(a), len(b), 1)
    return sum(1 for x, y in zip(a[:m], b[:m]) if x == y) / d


def _cons_skel(w: str) -> str:
    return "".join(c for c in w if c not in VOWELS)


def _vow_skel(w: str) -> str:
    return "".join(c for c in w if c in VOWELS)


def _first_cons(w: str) -> str:
    for c in w:
        if c not in VOWELS:
            return c
    return w[0] if w else "a"


def _last_vowel(w: str) -> str:
    for c in reversed(w):
        if c in VOWELS:
            return c
    return w[-1] if w else "a"


def _build_task_support_feats(df_sup: pd.DataFrame) -> dict[str, dict]:
    feats: dict[str, dict] = {}
    for tid, g in df_sup.groupby("task_id", sort=False):
        deltas = []
        pal_cnt = 0
        cons_keep = 0
        vow_keep = 0
        pref1_keep = 0
        suff2_fc_modes: collections.Counter = collections.Counter()
        suff2_lv_modes: collections.Counter = collections.Counter()
        n_w = 0
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                deltas.append(len(wo) - len(wi))
                if len(wo) >= 3 and wo == wo[::-1]:
                    pal_cnt += 1
                if _cons_skel(wi) == _cons_skel(wo):
                    cons_keep += 1
                if _vow_skel(wi) == _vow_skel(wo):
                    vow_keep += 1
                if wi and wo and wi[0] == wo[0]:
                    pref1_keep += 1
                if len(wo) >= 3 and wi and wo[-2] == _first_cons(wi):
                    suff2_fc_modes[wo[-1]] += 1
                if len(wo) >= 3 and wi and wo[-2] == _last_vowel(wi):
                    suff2_lv_modes[wo[-1]] += 1
                n_w += 1
        d_arr = np.array(deltas, dtype=np.float32)
        d_cnt = collections.Counter(deltas)
        mode_delta, mode_cnt = d_cnt.most_common(1)[0]
        fc_ch, fc_cnt = suff2_fc_modes.most_common(1)[0] if suff2_fc_modes else ("", 0)
        lv_ch, lv_cnt = suff2_lv_modes.most_common(1)[0] if suff2_lv_modes else ("", 0)
        feats[tid] = {
            "sup_mean_delta": float(d_arr.mean()),
            "sup_std_delta": float(d_arr.std()),
            "sup_mode_delta": float(mode_delta),
            "sup_mode_frac": float(mode_cnt / max(1, n_w)),
            "sup_frac_eq": float((d_arr == 0).mean()),
            "sup_frac_p2": float((d_arr == 2).mean()),
            "sup_pal_rate": float(pal_cnt / max(1, n_w)),
            "sup_cons_keep": float(cons_keep / max(1, n_w)),
            "sup_vow_keep": float(vow_keep / max(1, n_w)),
            "sup_pref1_keep": float(pref1_keep / max(1, n_w)),
            "fc_ch": fc_ch,
            "fc_rate": float(fc_cnt / max(1, n_w)),
            "lv_ch": lv_ch,
            "lv_rate": float(lv_cnt / max(1, n_w)),
        }
    return feats


def _build_candidate_df(
    tids: list[str],
    inputs: list[str],
    model_names: list[str],
    model_weights: list[float],
    arrays: list[np.ndarray],
    sup_feats: dict[str, dict],
    targets: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    feat_names = []
    for m in model_names:
        feat_names.extend([f"in_{m}_p1", f"in_{m}_p2", f"sim_{m}_p1", f"sim_{m}_p2"])
    feat_names.extend([
        "n_p1_votes", "n_p2_votes", "n_total_votes", "w_votes",
        "mbr_weighted_sim", "n_unique_cands",
        "wc", "len_in", "len_cand", "len_delta",
        "delta_diff_from_sup", "delta_eq_mode", "sup_mode_frac",
        "eq_in_last", "same_cons_skel", "same_vow_skel", "same_first_ch",
        "cons_match_x_sup", "vow_match_x_sup", "pref1_match_x_sup",
        "fc_suffix_match", "lv_suffix_match",
        "sup_mean_delta", "sup_std_delta", "sup_frac_eq", "sup_frac_p2", "sup_pal_rate",
        "sup_cons_keep", "sup_vow_keep", "sup_pref1_keep",
    ])

    n = len(inputs)
    m_count = len(model_names)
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

        preds_i = [(str(arr[i, 0]), str(arr[i, 1])) for arr in arrays]
        cands = []
        seen = set()
        for a, b in preds_i:
            for c in (a, b):
                if c and c not in seen:
                    seen.add(c)
                    cands.append(c)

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
            wv = 0.0
            mbr = 0.0
            wsum = 0.0
            for j in range(m_count):
                m = model_names[j]
                mw = model_weights[j]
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
                wv += mw * (1.0 * in1 + 0.52 * in2)
                mbr += mw * (1.0 * s1 + 0.45 * s2)
                wsum += 1.45 * mw

            same_cs = int(_cons_skel(c) == in_cs)
            same_vs = int(_vow_skel(c) == in_vs)
            same_f = int(bool(c) and bool(in_last) and c[0] == in_last[0])
            fc_m = float(sf["fc_rate"]) if (sf["fc_ch"] and len(c) >= 3 and c.endswith(in_fc + sf["fc_ch"])) else 0.0
            lv_m = float(sf["lv_rate"]) if (sf["lv_ch"] and len(c) >= 3 and c.endswith(in_lv + sf["lv_ch"])) else 0.0

            row.update({
                "n_p1_votes": p1v,
                "n_p2_votes": p2v,
                "n_total_votes": p1v + p2v,
                "w_votes": wv,
                "mbr_weighted_sim": mbr / max(1e-6, wsum),
                "n_unique_cands": n_uniq,
                "wc": wc,
                "len_in": len_in,
                "len_cand": len(c),
                "len_delta": ld,
                "delta_diff_from_sup": abs(ld - sf["sup_mean_delta"]),
                "delta_eq_mode": int(ld == round(sf["sup_mode_delta"])),
                "sup_mode_frac": sf["sup_mode_frac"],
                "eq_in_last": int(c == in_last),
                "same_cons_skel": same_cs,
                "same_vow_skel": same_vs,
                "same_first_ch": same_f,
                "cons_match_x_sup": same_cs * sf["sup_cons_keep"],
                "vow_match_x_sup": same_vs * sf["sup_vow_keep"],
                "pref1_match_x_sup": same_f * sf["sup_pref1_keep"],
                "fc_suffix_match": fc_m,
                "lv_suffix_match": lv_m,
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
    return pd.DataFrame(rows), feat_names


def _extract_top2(df_cand: pd.DataFrame, scores: np.ndarray, n_q: int) -> tuple[list[str], list[str]]:
    tmp = pd.DataFrame(
        {"q_idx": df_cand["q_idx"].values, "cand": df_cand["cand"].values, "sc": scores}
    ).sort_values(["q_idx", "sc"], ascending=[True, False])
    p1 = ["a"] * n_q
    p2 = ["a"] * n_q
    for q_idx, grp in tmp.groupby("q_idx", sort=False):
        cs = grp["cand"].tolist()
        p1[int(q_idx)] = cs[0]
        p2[int(q_idx)] = cs[1] if len(cs) > 1 else cs[0]
    return p1, p2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["r01", "r02", "r04", "r05", "r08"])
    parser.add_argument("--run-id", default="r09_20261130_lgbm_reranker_v2")
    parser.add_argument("--sub-prefix", default="sub_10")
    args = parser.parse_args()

    model_names = args.models
    model_weights = [MODEL_REGISTRY[m][2] for m in model_names]
    oof_arrays = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][0]) for m in model_names]
    test_arrays = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][1]) for m in model_names]

    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    f0_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())

    q0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
    sup0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] < 6)]
    f0_sup_feats = _build_task_support_feats(sup0)
    targets = q0["output"].str.split(" ").str[-1].tolist()

    cand_f0, feat_names = _build_candidate_df(
        q0["task_id"].tolist(), q0["input"].tolist(), model_names, model_weights, oof_arrays, f0_sup_feats, targets=targets
    )
    print(f"Models: {model_names} | Fold 0 candidates: {cand_f0.shape}, pos rate: {cand_f0['label'].mean():.4f}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    f0_arr_tids = np.array(f0_tids)
    tid_to_nest = {tid: nf for nf, (_, va_idx) in enumerate(kf.split(f0_arr_tids)) for tid in f0_arr_tids[va_idx]}
    cand_f0["nest_fold"] = cand_f0["tid"].map(tid_to_nest)

    lgb_params = {
        "objective": "binary",
        "learning_rate": 0.035,
        "num_leaves": 47,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "n_estimators": 450,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 8,
    }
    rank_params = {
        "objective": "lambdarank",
        "learning_rate": 0.035,
        "num_leaves": 47,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "n_estimators": 450,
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

    # Z-score ranker per query or globally and check binary vs ranker vs 50/50 blend
    sc_bin_z = (scores_bin - scores_bin.mean()) / max(1e-8, scores_bin.std())
    sc_rnk_z = (scores_rnk - scores_rnk.mean()) / max(1e-8, scores_rnk.std())
    for name, sc_arr in [("LGBM Binary", scores_bin), ("LGBM LambdaRank", scores_rnk), ("50/50 Blend", 0.5 * sc_bin_z + 0.5 * sc_rnk_z)]:
        p1, p2 = _extract_top2(cand_f0, sc_arr, len(q0))
        m = accuracy_at_k(targets, p1, p2)
        print(f"  [{name:15s}] Acc@1={m['acc_at_1']:.5f} | Acc@2={m['acc_at_2']:.5f}")

    # Pick winning reranker mode via nested CV
    m_bin = accuracy_at_k(targets, *_extract_top2(cand_f0, scores_bin, len(q0)))
    m_rnk = accuracy_at_k(targets, *_extract_top2(cand_f0, scores_rnk, len(q0)))
    m_bld = accuracy_at_k(targets, *_extract_top2(cand_f0, 0.5 * sc_bin_z + 0.5 * sc_rnk_z, len(q0)))
    cands_mode = [("binary", m_bin, scores_bin), ("rank", m_rnk, scores_rnk), ("blend", m_bld, 0.5 * sc_bin_z + 0.5 * sc_rnk_z)]
    best_mode_name, m_best, best_scores = max(cands_mode, key=lambda x: x[1]["acc_at_2"])
    p1_nest, p2_nest = _extract_top2(cand_f0, best_scores, len(q0))
    print(f"Selected mode: {best_mode_name} -> Fold 0 Nested Acc@1={m_best['acc_at_1']:.5f} | Acc@2={m_best['acc_at_2']:.5f}")

    oof_r08 = np.load(ARTIFACTS_ACTIVE / "oof_r08_20261130_transducer_v3_f0.npy")
    m_r08 = accuracy_at_k(targets, oof_r08[:, 0], oof_r08[:, 1])
    print(f"Single r08 Fold 0:              Acc@1={m_r08['acc_at_1']:.5f} | Acc@2={m_r08['acc_at_2']:.5f}")
    print(f"Gain over r08 single:           {m_best['acc_at_2'] - m_r08['acc_at_2']:+.5f}")

    full_clf = lgb.LGBMClassifier(**lgb_params)
    full_clf.fit(cand_f0[feat_names], cand_f0["label"])
    full_grps = cand_f0.groupby("q_idx", sort=False).size().to_numpy()
    full_rnk = lgb.LGBMRanker(**rank_params)
    full_rnk.fit(cand_f0[feat_names], cand_f0["label"], group=full_grps)

    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_tr = train[train["task_id"].isin(test_tr_tids)]
    test_sup_feats = {**_build_task_support_feats(test_sup_t), **_build_task_support_feats(test_sup_tr)}

    cand_test, _ = _build_candidate_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(), model_names, model_weights, test_arrays, test_sup_feats, targets=None
    )
    tb = full_clf.predict_proba(cand_test[feat_names])[:, 1]
    tr = full_rnk.predict(cand_test[feat_names])
    if best_mode_name == "binary":
        test_scores = tb
    elif best_mode_name == "rank":
        test_scores = tr
    else:
        tb_z = (tb - scores_bin.mean()) / max(1e-8, scores_bin.std())
        tr_z = (tr - scores_rnk.mean()) / max(1e-8, scores_rnk.std())
        test_scores = 0.5 * tb_z + 0.5 * tr_z

    p1_t, p2_t = _extract_top2(cand_test, test_scores, len(sample_sub))
    run_id = args.run_id
    bundle = {
        "mode": best_mode_name,
        "clf": full_clf,
        "rnk": full_rnk,
        "feat_names": feat_names,
        "bin_mean": float(scores_bin.mean()),
        "bin_std": float(scores_bin.std()),
        "rnk_mean": float(scores_rnk.mean()),
        "rnk_std": float(scores_rnk.std()),
        "models": model_names,
    }
    model_path = ARTIFACTS_ACTIVE / f"model_{run_id}_f0.joblib"
    joblib.dump(bundle, model_path)
    write_meta_json(
        model_path, run_id=run_id, shape=None, dtype="joblib", rows=len(cand_f0), fold=0, seed=42,
        producer="scripts/train_reranker_v2_f0.py", status="active", note=f"Reranker v2 over {model_names}."
    )

    oof_arr = np.array(list(zip(p1_nest, p2_nest)), dtype="<U64")
    oof_path = ARTIFACTS_ACTIVE / f"oof_{run_id}_f0.npy"
    np.save(oof_path, oof_arr)
    write_meta_json(
        oof_path, run_id=run_id, shape=list(oof_arr.shape), dtype=str(oof_arr.dtype), rows=len(oof_arr),
        fold=0, seed=42, producer="scripts/train_reranker_v2_f0.py", status="active", note="Nested-CV Fold 0 reranker v2 OOF."
    )

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    test_path = ARTIFACTS_ACTIVE / f"test_{run_id}.npy"
    np.save(test_path, test_arr)
    write_meta_json(
        test_path, run_id=run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=len(test_arr),
        fold=0, seed=42, producer="scripts/train_reranker_v2_f0.py", status="active", note="Reranker v2 test predictions."
    )

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sub_name = f"{args.sub_prefix}_{run_id}.csv"
    sub_path = SUBMISSIONS_DIR / sub_name
    sub_out.to_csv(sub_path, index=False)

    metrics = {
        "run_id": run_id,
        "models": model_names,
        "selected_mode": best_mode_name,
        "nested_cv_fold0": m_best,
        "binary_fold0": m_bin,
        "rank_fold0": m_rnk,
        "blend_fold0": m_bld,
        "single_r08_fold0": m_r08,
    }
    metrics_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(
        metrics_path, run_id=run_id, shape=None, dtype="json", rows=None,
        fold=0, seed=42, producer="scripts/train_reranker_v2_f0.py", status="active", note="Nested-CV reranker v2 metrics."
    )
    print(f"Saved {sub_path} and metrics.")


if __name__ == "__main__":
    main()
