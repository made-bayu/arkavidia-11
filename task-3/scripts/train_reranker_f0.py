from __future__ import annotations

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
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)

MODEL_FILES = [
    ("r01", "oof_r01_20261130_transducer_baseline_f0.npy", "test_r01_20261130_transducer_baseline.npy"),
    ("r02", "oof_r02_20261130_transducer_v2_f0.npy", "test_r02_20261130_transducer_v2.npy"),
    ("r04", "oof_r04_20261130_ic_multiquery_f0.npy", "test_r04_20261130_ic_multiquery_f0.npy"),
    ("r05", "oof_r05_20261130_r02_refiner_f0.npy", "test_r05_20261130_r02_refiner_f0.npy"),
]


def _char_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    m = min(len(a), len(b))
    d = max(len(a), len(b), 1)
    return sum(1 for x, y in zip(a[:m], b[:m]) if x == y) / d


def _build_task_support_feats(df_sup: pd.DataFrame) -> dict[str, dict[str, float]]:
    feats: dict[str, dict[str, float]] = {}
    for tid, g in df_sup.groupby("task_id", sort=False):
        deltas = []
        pal_cnt = 0
        n_w = 0
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                deltas.append(len(wo) - len(wi))
                if len(wo) >= 3 and wo == wo[::-1]:
                    pal_cnt += 1
                n_w += 1
        d_arr = np.array(deltas, dtype=np.float32)
        feats[tid] = {
            "sup_mean_delta": float(d_arr.mean()),
            "sup_std_delta": float(d_arr.std()),
            "sup_frac_eq": float((d_arr == 0).mean()),
            "sup_frac_p2": float((d_arr == 2).mean()),
            "sup_pal_rate": float(pal_cnt / max(1, n_w)),
        }
    return feats


def _build_candidate_df(
    tids: list[str],
    inputs: list[str],
    arrays: list[np.ndarray],
    sup_feats: dict[str, dict[str, float]],
    targets: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    feat_names = [
        "in_r01_p1", "in_r01_p2",
        "in_r02_p1", "in_r02_p2",
        "in_r04_p1", "in_r04_p2",
        "in_r05_p1", "in_r05_p2",
        "n_p1_votes", "n_p2_votes", "n_total_votes",
        "sim_r01_p1", "sim_r02_p1", "sim_r04_p1", "sim_r05_p1",
        "wc", "len_in", "len_cand", "len_delta",
        "delta_diff_from_sup", "eq_in_last",
        "sup_mean_delta", "sup_std_delta", "sup_frac_eq", "sup_frac_p2", "sup_pal_rate",
    ]
    n = len(inputs)
    for i in range(n):
        tid = tids[i]
        inp = inputs[i]
        words = inp.split(" ")
        wc = len(words)
        in_last = words[-1]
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

        for c in cands:
            r01_a, r01_b = preds_i[0]
            r02_a, r02_b = preds_i[1]
            r04_a, r04_b = preds_i[2]
            r05_a, r05_b = preds_i[3]

            p1v = int(c == r01_a) + int(c == r02_a) + int(c == r04_a) + int(c == r05_a)
            p2v = int(c == r01_b) + int(c == r02_b) + int(c == r04_b) + int(c == r05_b)
            ld = len(c) - len_in
            row = {
                "q_idx": i,
                "tid": tid,
                "cand": c,
                "label": int(c == tgt) if tgt is not None else 0,
                "in_r01_p1": int(c == r01_a),
                "in_r01_p2": int(c == r01_b),
                "in_r02_p1": int(c == r02_a),
                "in_r02_p2": int(c == r02_b),
                "in_r04_p1": int(c == r04_a),
                "in_r04_p2": int(c == r04_b),
                "in_r05_p1": int(c == r05_a),
                "in_r05_p2": int(c == r05_b),
                "n_p1_votes": p1v,
                "n_p2_votes": p2v,
                "n_total_votes": p1v + p2v,
                "sim_r01_p1": _char_sim(c, r01_a),
                "sim_r02_p1": _char_sim(c, r02_a),
                "sim_r04_p1": _char_sim(c, r04_a),
                "sim_r05_p1": _char_sim(c, r05_a),
                "wc": wc,
                "len_in": len_in,
                "len_cand": len(c),
                "len_delta": ld,
                "delta_diff_from_sup": abs(ld - sf["sup_mean_delta"]),
                "eq_in_last": int(c == in_last),
                "sup_mean_delta": sf["sup_mean_delta"],
                "sup_std_delta": sf["sup_std_delta"],
                "sup_frac_eq": sf["sup_frac_eq"],
                "sup_frac_p2": sf["sup_frac_p2"],
                "sup_pal_rate": sf["sup_pal_rate"],
            }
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
    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    f0_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())

    q0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
    sup0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] < 6)]
    f0_sup_feats = _build_task_support_feats(sup0)

    oof_arrays = [np.load(ARTIFACTS_ACTIVE / f[1]) for f in MODEL_FILES]
    test_arrays = [np.load(ARTIFACTS_ACTIVE / f[2]) for f in MODEL_FILES]
    targets = q0["output"].str.split(" ").str[-1].tolist()

    cand_f0, feat_names = _build_candidate_df(
        q0["task_id"].tolist(), q0["input"].tolist(), oof_arrays, f0_sup_feats, targets=targets
    )
    print(f"Fold 0 candidate table: {cand_f0.shape}, positive rate: {cand_f0['label'].mean():.4f}")

    # Strict 5-fold nested CV grouped by task_id inside Fold 0!
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    f0_arr_tids = np.array(f0_tids)
    nested_scores = np.zeros(len(cand_f0), dtype=np.float64)
    tid_to_nest = {}
    for nf, (_, va_idx) in enumerate(kf.split(f0_arr_tids)):
        for tid in f0_arr_tids[va_idx]:
            tid_to_nest[tid] = nf
    cand_f0["nest_fold"] = cand_f0["tid"].map(tid_to_nest)

    lgb_params = {
        "objective": "binary",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "n_estimators": 350,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 8,
    }

    for nf in range(5):
        tr_m = cand_f0["nest_fold"] != nf
        va_m = cand_f0["nest_fold"] == nf
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(cand_f0.loc[tr_m, feat_names], cand_f0.loc[tr_m, "label"])
        nested_scores[va_m] = clf.predict_proba(cand_f0.loc[va_m, feat_names])[:, 1]

    p1_nest, p2_nest = _extract_top2(cand_f0, nested_scores, len(q0))
    m_nest = accuracy_at_k(targets, p1_nest, p2_nest)
    print(f"[Nested-CV LGBM Reranker on Fold 0] Acc@1={m_nest['acc_at_1']:.5f} | Acc@2={m_nest['acc_at_2']:.5f}")

    # Compare with r06 best_heavy
    oof_r06 = np.load(ARTIFACTS_ACTIVE / "oof_r06_20261130_hybrid_ensemble_f0.npy")
    m_r06 = accuracy_at_k(targets, oof_r06[:, 0], oof_r06[:, 1])
    print(f"[r06 best_heavy]                      Acc@1={m_r06['acc_at_1']:.5f} | Acc@2={m_r06['acc_at_2']:.5f}")

    if m_nest["acc_at_2"] <= m_r06["acc_at_2"] + 0.0005:
        print("Nested LGBM reranker did not beat r06 meaningfully; keeping r06 as best Fold 0 ensemble.")
        return

    # Refit on all Fold 0 candidates and predict test
    full_clf = lgb.LGBMClassifier(**lgb_params)
    full_clf.fit(cand_f0[feat_names], cand_f0["label"])

    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_tr = train[train["task_id"].isin(test_tr_tids)]
    test_sup_feats = {**_build_task_support_feats(test_sup_t), **_build_task_support_feats(test_sup_tr)}

    cand_test, _ = _build_candidate_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(), test_arrays, test_sup_feats, targets=None
    )
    test_scores = full_clf.predict_proba(cand_test[feat_names])[:, 1]
    p1_t, p2_t = _extract_top2(cand_test, test_scores, len(sample_sub))

    run_id = "r07_20261130_lgbm_reranker"
    model_path = ARTIFACTS_ACTIVE / f"model_{run_id}_f0.joblib"
    joblib.dump(full_clf, model_path)
    write_meta_json(
        model_path, run_id=run_id, shape=None, dtype="joblib", rows=len(cand_f0), fold=0, seed=42,
        producer="scripts/train_reranker_f0.py", status="active", note="LightGBM candidate reranker over r01,r02,r04,r05."
    )

    oof_arr = np.array(list(zip(p1_nest, p2_nest)), dtype="<U64")
    oof_path = ARTIFACTS_ACTIVE / f"oof_{run_id}_f0.npy"
    np.save(oof_path, oof_arr)
    write_meta_json(
        oof_path, run_id=run_id, shape=list(oof_arr.shape), dtype=str(oof_arr.dtype), rows=len(oof_arr),
        fold=0, seed=42, producer="scripts/train_reranker_f0.py", status="active", note="Nested-CV Fold 0 OOF reranker preds."
    )

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    test_path = ARTIFACTS_ACTIVE / f"test_{run_id}.npy"
    np.save(test_path, test_arr)
    write_meta_json(
        test_path, run_id=run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=len(test_arr),
        fold=0, seed=42, producer="scripts/train_reranker_f0.py", status="active", note="Test predictions from Fold 0 reranker."
    )

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sub_path = SUBMISSIONS_DIR / f"sub_07_{run_id}.csv"
    sub_out.to_csv(sub_path, index=False)

    metrics = {"run_id": run_id, "nested_cv_fold0": m_nest, "r06_fold0": m_r06}
    m_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(
        m_path, run_id=run_id, shape=None, dtype="json", rows=None, fold=0, seed=42,
        producer="scripts/train_reranker_f0.py", status="active", note="Nested-CV reranker metrics."
    )
    print(f"Saved {sub_path} (Nested Fold 0 Acc@2={m_nest['acc_at_2']:.5f})")


if __name__ == "__main__":
    main()
