from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import KFold

from train_reranker_v2_f0 import MODEL_REGISTRY, _build_task_support_feats, _extract_top2
from train_reranker_v3_f0 import _beam_stats, _build_exact_delta_probs, _build_v3_candidate_df
from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    SUBMISSIONS_DIR,
    VOWELS,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)


@functools.lru_cache(maxsize=250_000)
def _lev_sim(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in [0, 1]."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            m = prev[j] + 1
            ins = curr[j - 1] + 1
            sub = prev[j - 1] + cost
            if ins < m:
                m = ins
            if sub < m:
                m = sub
            curr[j] = m
        prev = curr
    return 1.0 - (prev[lb] / max(la, lb))


def _rot_l(w: str, k: int) -> str:
    return (w[k:] + w[:k]) if len(w) > k else w


def _build_align_models(df_sup: pd.DataFrame) -> dict[str, tuple]:
    """Fit support-only per-task char mappings across 5 alignments plus output phonotactics."""
    models: dict[str, tuple] = {}
    for tid, g in df_sup.groupby("task_id", sort=False):
        maps = [collections.defaultdict(collections.Counter) for _ in range(5)]
        out_chars: collections.Counter[str] = collections.Counter()
        out_bigrams: collections.Counter[str] = collections.Counter()
        tot_out_ch = 0
        tot_out_bg = 0
        redup2 = 0
        redup3 = 0
        n_w = 0
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                n_w += 1
                for ch in wo:
                    out_chars[ch] += 1
                    tot_out_ch += 1
                for a, b in zip(wo, wo[1:]):
                    out_bigrams[a + b] += 1
                    tot_out_bg += 1
                if len(wo) >= 4 and wo[:2] == wo[2:4]:
                    redup2 += 1
                if len(wo) >= 6 and wo[:3] == wo[3:6]:
                    redup3 += 1
                if len(wi) == len(wo) and wi:
                    forms = (wi, wi[::-1], _rot_l(wi, 1), _rot_l(wi, 2), wi[-1:] + wi[:-1])
                    for m_idx, wf in enumerate(forms):
                        for ci, co in zip(wf, wo):
                            maps[m_idx][ci][co] += 1

        norm_maps = []
        for mp in maps:
            d = {}
            tot_pairs = sum(sum(cnt.values()) for cnt in mp.values())
            for ci, cnt in mp.items():
                s = sum(cnt.values())
                denom = s + 5.2
                sub_d = {co: math.log((v + 0.2) / denom) for co, v in cnt.items()}
                sub_d["_def"] = math.log(0.2 / denom)
                d[ci] = sub_d
            norm_maps.append((tot_pairs, d))

        ch_denom = tot_out_ch + 13.0
        ch_logp = {c: math.log((v + 0.5) / ch_denom) for c, v in out_chars.items()}
        ch_def = math.log(0.5 / ch_denom)
        bg_denom = tot_out_bg + 20.0
        bg_logp = {bg: math.log((v + 0.2) / bg_denom) for bg, v in out_bigrams.items()}
        bg_def = math.log(0.2 / bg_denom)
        models[tid] = (norm_maps, ch_logp, ch_def, bg_logp, bg_def, redup2 / max(1, n_w), redup3 / max(1, n_w))
    return models


def _score_word_align(wf: str, wo: str, align_dict: dict[str, dict[str, float]]) -> float:
    if not wf or len(wf) != len(wo) or not align_dict:
        return -3.26
    s = 0.0
    for ci, co in zip(wf, wo):
        sub_d = align_dict.get(ci)
        if sub_d is None:
            s += -3.26
        else:
            s += sub_d.get(co, sub_d["_def"])
    return s / max(1, len(wo))


def _augment_v4_features(
    cand_df: pd.DataFrame,
    base_feats: list[str],
    inputs: list[str],
    prior_arrays: list[np.ndarray],
    prior_weights: list[float],
    p01_beams: list[list[list[str | float]]],
    p01_tta_div: float,
    align_models: dict[str, tuple],
) -> list[str]:
    """Add Levenshtein MBR, per-task char alignment log-probs, phonotactics, and scale-invariant ratios."""
    n_q = len(inputs)
    in_lasts = [s.split(" ")[-1] for s in inputs]
    in_sorted = ["".join(sorted(w)) for w in in_lasts]
    in_vow_cnt = [sum(1 for c in w if c in VOWELS) for w in in_lasts]

    q_top4 = []
    q_sum_p = []
    q_top1_p = []
    for i in range(n_q):
        top4, bm = _beam_stats(p01_beams[i], p01_tta_div)
        q_top4.append(top4)
        q_sum_p.append(max(1e-9, bm["sum_p"]))
        q_top1_p.append(max(1e-9, bm["top1_p"]))

    wsum_p = sum(1.45 * w for w in prior_weights)
    m_count = len(prior_arrays)

    extra: dict[str, list[float]] = collections.defaultdict(list)
    new_names = [
        "p01_ratio_top1", "p01_log_ratio_top1", "p01_norm_top4_share",
        "lev_sim_in", "lev_sim_in_rev", "lev_sim_sorted_in", "vow_cnt_diff",
        "lev_sim_p01_1", "lev_sim_p01_2", "lev_mbr_prior_sim", "lev_mbr_all_sim",
        "sup_char_logp_id", "sup_char_logp_rev", "sup_char_logp_rot", "sup_char_logp_best",
        "cand_out_ch_logp", "cand_out_bg_logp", "cand_redup2_x_sup", "cand_redup3_x_sup",
    ]

    q_idxs = cand_df["q_idx"].to_numpy()
    tids = cand_df["tid"].tolist()
    cands = cand_df["cand"].tolist()

    for q_idx, tid, c in zip(q_idxs, tids, cands):
        i = int(q_idx)
        in_w = in_lasts[i]
        lc = len(c)

        # Normalized p01 beam ratios
        top4 = q_top4[i]
        raw_s = 0.0
        for bw, bs in top4:
            if bw == c:
                raw_s = bs / p01_tta_div
                break
        extra["p01_ratio_top1"].append(raw_s / q_top1_p[i])
        extra["p01_log_ratio_top1"].append(math.log((raw_s + 1e-5) / (q_top1_p[i] + 1e-5)))
        extra["p01_norm_top4_share"].append(raw_s / q_sum_p[i])

        # Structural Levenshtein similarities
        extra["lev_sim_in"].append(_lev_sim(c, in_w))
        extra["lev_sim_in_rev"].append(_lev_sim(c, in_w[::-1]))
        extra["lev_sim_sorted_in"].append(_lev_sim("".join(sorted(c)), in_sorted[i]))
        extra["vow_cnt_diff"].append(sum(1 for ch in c if ch in VOWELS) - in_vow_cnt[i])

        p01_1 = top4[0][0]
        p01_2 = top4[1][0] if len(top4) > 1 else p01_1
        ls1 = _lev_sim(c, p01_1)
        ls2 = _lev_sim(c, p01_2)
        extra["lev_sim_p01_1"].append(ls1)
        extra["lev_sim_p01_2"].append(ls2)

        mbr_p = 0.0
        for j in range(m_count):
            mw = prior_weights[j]
            a = str(prior_arrays[j][i, 0])
            b = str(prior_arrays[j][i, 1])
            mbr_p += mw * (1.0 * _lev_sim(c, a) + 0.45 * _lev_sim(c, b))
        extra["lev_mbr_prior_sim"].append(mbr_p / max(1e-6, wsum_p))
        extra["lev_mbr_all_sim"].append((mbr_p + 6.0 * ls1 + 2.2 * ls2) / (wsum_p + 8.2))

        # Per-task char alignment log-probs
        norm_maps, ch_logp, ch_def, bg_logp, bg_def, rd2, rd3 = align_models[tid]
        forms = (in_w, in_w[::-1], _rot_l(in_w, 1), _rot_l(in_w, 2), in_w[-1:] + in_w[:-1])
        s_id = _score_word_align(forms[0], c, norm_maps[0][1]) if norm_maps[0][0] > 0 else -3.26
        s_rev = _score_word_align(forms[1], c, norm_maps[1][1]) if norm_maps[1][0] > 0 else -3.26
        s_rot = max(
            _score_word_align(forms[k], c, norm_maps[k][1]) if norm_maps[k][0] > 0 else -3.26
            for k in (2, 3, 4)
        )
        s_best = max(s_id, s_rev, s_rot)
        extra["sup_char_logp_id"].append(s_id)
        extra["sup_char_logp_rev"].append(s_rev)
        extra["sup_char_logp_rot"].append(s_rot)
        extra["sup_char_logp_best"].append(s_best)

        extra["cand_out_ch_logp"].append(sum(ch_logp.get(ch, ch_def) for ch in c) / max(1, lc))
        if lc >= 2:
            extra["cand_out_bg_logp"].append(sum(bg_logp.get(a + b, bg_def) for a, b in zip(c, c[1:])) / (lc - 1))
        else:
            extra["cand_out_bg_logp"].append(bg_def)
        is_rd2 = 1.0 if (lc >= 4 and c[:2] == c[2:4]) else 0.0
        is_rd3 = 1.0 if (lc >= 6 and c[:3] == c[3:6]) else 0.0
        extra["cand_redup2_x_sup"].append(is_rd2 * rd2)
        extra["cand_redup3_x_sup"].append(is_rd3 * rd3)

    for k in new_names:
        cand_df[k] = np.asarray(extra[k], dtype=np.float32)

    rel_cols = ["lev_mbr_all_sim", "sup_char_logp_best", "cand_out_ch_logp", "p01_ratio_top1"]
    for col in rel_cols:
        q_max = cand_df.groupby("q_idx")[col].transform("max")
        rcol = f"{col}_rel_diff"
        cand_df[rcol] = cand_df[col] - q_max
        new_names.append(rcol)

    return base_feats + new_names


def _extract_top2_masked(
    df_cand: pd.DataFrame,
    scores: np.ndarray,
    n_q: int,
    ban_echo: bool = True,
    div_alpha: float = 0.0,
) -> tuple[list[str], list[str]]:
    """Extract top-2 distinct non-echo predictions per query with optional length/edit diversity."""
    sc_adj = np.asarray(scores, dtype=np.float64).copy()
    if ban_echo and "eq_in_last" in df_cand.columns:
        sc_adj = np.where(df_cand["eq_in_last"].to_numpy() > 0.5, sc_adj - 100.0, sc_adj)

    tmp = pd.DataFrame({
        "q_idx": df_cand["q_idx"].to_numpy(),
        "cand": df_cand["cand"].to_numpy(),
        "sc": sc_adj,
        "len": df_cand["len_cand"].to_numpy() if "len_cand" in df_cand.columns else 0,
    }).sort_values(["q_idx", "sc"], ascending=[True, False])

    p1 = ["a"] * n_q
    p2 = ["b"] * n_q
    q_arr = tmp["q_idx"].to_numpy()
    c_arr = tmp["cand"].to_numpy()
    s_arr = tmp["sc"].to_numpy()
    l_arr = tmp["len"].to_numpy()

    start = 0
    m = len(q_arr)
    while start < m:
        qi = int(q_arr[start])
        end = start + 1
        while end < m and int(q_arr[end]) == qi:
            end += 1
        c1 = str(c_arr[start])
        l1 = int(l_arr[start])
        p1[qi] = c1
        if end - start == 1:
            p2[qi] = "b" if c1 == "a" else "a"
        elif div_alpha == 0.0:
            p2[qi] = str(c_arr[start + 1])
        else:
            best_j = start + 1
            best_val = -1e9
            for j in range(start + 1, end):
                cj = str(c_arr[j])
                val = float(s_arr[j]) + div_alpha * (1.0 - _lev_sim(c1, cj)) + 0.25 * div_alpha * float(int(l_arr[j]) != l1)
                if val > best_val:
                    best_val = val
                    best_j = j
            p2[qi] = str(c_arr[best_j])
        start = end
    return p1, p2


def _zscore(x: np.ndarray, mean: float | None = None, std: float | None = None) -> tuple[np.ndarray, float, float]:
    mu = float(np.mean(x)) if mean is None else mean
    sd = float(max(1e-8, np.std(x))) if std is None else std
    return (x - mu) / sd, mu, sd


def _fit_eval_stack(
    df: pd.DataFrame,
    feat_names: list[str],
    targets: list[str],
    fold_split: np.ndarray | None,
    n_q: int,
    seed_offset: int = 0,
) -> dict:
    """Run strict 5-fold grouped nested CV on df across LightGBM, CatBoost, and XGBoost."""
    lgb_bin_p = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_lambda": 2.0,
        "n_estimators": 650,
        "random_state": 42 + seed_offset,
        "verbose": -1,
        "n_jobs": 8,
    }
    lgb_rnk_p = {
        "objective": "lambdarank",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_lambda": 2.0,
        "n_estimators": 650,
        "random_state": 43 + seed_offset,
        "verbose": -1,
        "n_jobs": 8,
    }
    xgb_p = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "learning_rate": 0.035,
        "max_depth": 6,
        "min_child_weight": 20,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_lambda": 3.0,
        "n_estimators": 550,
        "tree_method": "hist",
        "random_state": 44 + seed_offset,
        "n_jobs": 8,
    }
    cat_p = {
        "loss_function": "Logloss",
        "iterations": 900,
        "learning_rate": 0.045,
        "depth": 6,
        "l2_leaf_reg": 4.0,
        "random_seed": 45 + seed_offset,
        "thread_count": 8,
        "verbose": False,
    }

    s_lgb_b = np.zeros(len(df), dtype=np.float64)
    s_lgb_r = np.zeros(len(df), dtype=np.float64)
    s_xgb_b = np.zeros(len(df), dtype=np.float64)
    s_cat_b = np.zeros(len(df), dtype=np.float64)

    X_all = df[feat_names]
    y_all = df["label"].to_numpy()
    n_folds = int(df["nest_fold"].max()) + 1

    for nf in range(n_folds):
        t0 = time.time()
        tr_m = (df["nest_fold"] != nf).to_numpy()
        va_m = (df["nest_fold"] == nf).to_numpy()
        X_tr, y_tr = X_all.loc[tr_m], y_all[tr_m]
        X_va = X_all.loc[va_m]

        clf = lgb.LGBMClassifier(**lgb_bin_p)
        clf.fit(X_tr, y_tr)
        s_lgb_b[va_m] = clf.predict_proba(X_va)[:, 1]

        grps = df.loc[tr_m].groupby("q_idx", sort=False).size().to_numpy()
        rnk = lgb.LGBMRanker(**lgb_rnk_p)
        rnk.fit(X_tr, y_tr, group=grps)
        s_lgb_r[va_m] = rnk.predict(X_va)

        xb = xgb.XGBClassifier(**xgb_p)
        xb.fit(X_tr, y_tr)
        s_xgb_b[va_m] = xb.predict_proba(X_va)[:, 1]

        cb = CatBoostClassifier(**cat_p)
        cb.fit(X_tr, y_tr)
        s_cat_b[va_m] = cb.predict_proba(X_va)[:, 1]
        print(f"  nest_fold {nf} done in {time.time()-t0:.1f}s", flush=True)

    zb, mb, sb = _zscore(s_lgb_b)
    zr, mr, sr = _zscore(s_lgb_r)
    zx, mx, sx = _zscore(s_xgb_b)
    zc, mc, sc = _zscore(s_cat_b)

    candidates = [
        ("lgb_bin", s_lgb_b),
        ("lgb_rnk", s_lgb_r),
        ("xgb_bin", s_xgb_b),
        ("cat_bin", s_cat_b),
        ("lgb_50", 0.5 * zb + 0.5 * zr),
        ("eq_4way", 0.25 * zb + 0.25 * zr + 0.25 * zx + 0.25 * zc),
        ("bin3_rnk", 0.30 * zb + 0.25 * zx + 0.25 * zc + 0.20 * zr),
        ("heavy_tree", 0.35 * zb + 0.25 * zc + 0.25 * zx + 0.15 * zr),
    ]

    best_tuple = None
    for name, arr in candidates:
        p1, p2 = _extract_top2_masked(df, arr, n_q, ban_echo=True, div_alpha=0.0)
        m_all = accuracy_at_k(targets, p1, p2)
        msg = f"  [{name:11s}] all={m_all['acc_at_2']:.5f} (Acc@1={m_all['acc_at_1']:.5f})"
        if fold_split is not None:
            m0 = accuracy_at_k([t for t, f in zip(targets, fold_split) if f == 0], [p for p, f in zip(p1, fold_split) if f == 0], [p for p, f in zip(p2, fold_split) if f == 0])
            m1 = accuracy_at_k([t for t, f in zip(targets, fold_split) if f == 1], [p for p, f in zip(p1, fold_split) if f == 1], [p for p, f in zip(p2, fold_split) if f == 1])
            msg += f" | f0={m0['acc_at_2']:.5f} f1={m1['acc_at_2']:.5f}"
        print(msg, flush=True)
        if best_tuple is None or m_all["acc_at_2"] > best_tuple[1]["acc_at_2"]:
            best_tuple = (name, m_all, arr, p1, p2)

    print("Fitting full-fold final models...", flush=True)
    full_clf = lgb.LGBMClassifier(**lgb_bin_p).fit(X_all, y_all)
    full_grps = df.groupby("q_idx", sort=False).size().to_numpy()
    full_rnk = lgb.LGBMRanker(**lgb_rnk_p).fit(X_all, y_all, group=full_grps)
    full_xgb = xgb.XGBClassifier(**xgb_p).fit(X_all, y_all)
    full_cat = CatBoostClassifier(**cat_p).fit(X_all, y_all)

    imp = sorted(zip(feat_names, full_clf.feature_importances_), key=lambda x: -x[1])[:15]
    print("Top 15 Binary importances:", [(k, int(v)) for k, v in imp], flush=True)

    return {
        "best_name": best_tuple[0],
        "best_metrics": best_tuple[1],
        "oof_scores": {
            "lgb_bin": s_lgb_b, "lgb_rnk": s_lgb_r, "xgb_bin": s_xgb_b, "cat_bin": s_cat_b,
            "best": best_tuple[2],
        },
        "zstats": {"bin": (mb, sb), "rnk": (mr, sr), "xgb": (mx, sx), "cat": (mc, sc)},
        "models": {"clf": full_clf, "rnk": full_rnk, "xgb": full_xgb, "cat": full_cat},
        "preds": (best_tuple[3], best_tuple[4]),
    }


def _score_bundle(res: dict, cand_df: pd.DataFrame, feat_names: list[str], mode: str | None = None) -> np.ndarray:
    m = mode or res["best_name"]
    X = cand_df[feat_names]
    sb = res["models"]["clf"].predict_proba(X)[:, 1]
    sr = res["models"]["rnk"].predict(X)
    sx = res["models"]["xgb"].predict_proba(X)[:, 1]
    sc = res["models"]["cat"].predict_proba(X)[:, 1]
    zs = res["zstats"]
    zb = (sb - zs["bin"][0]) / zs["bin"][1]
    zr = (sr - zs["rnk"][0]) / zs["rnk"][1]
    zx = (sx - zs["xgb"][0]) / zs["xgb"][1]
    zc = (sc - zs["cat"][0]) / zs["cat"][1]
    table = {
        "lgb_bin": sb,
        "lgb_rnk": sr,
        "xgb_bin": sx,
        "cat_bin": sc,
        "lgb_50": 0.5 * zb + 0.5 * zr,
        "eq_4way": 0.25 * zb + 0.25 * zr + 0.25 * zx + 0.25 * zc,
        "bin3_rnk": 0.30 * zb + 0.25 * zx + 0.25 * zc + 0.20 * zr,
        "heavy_tree": 0.35 * zb + 0.25 * zc + 0.25 * zx + 0.15 * zr,
    }
    return table[m]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="r12_20261201_multifold_reranker_v5")
    parser.add_argument("--sub-prefix", default="sub_14")
    parser.add_argument("--fold-weights", nargs="+", type=float, default=[1.05, 1.0, 0.70, 1.05, 0.90])
    parser.add_argument("--oof-only", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    tid_fold = dict(zip(folds_df["task_id"], folds_df["fold"]))

    # Load Fold 0 and Fold 1 queries & supports
    q_parts = []
    sup_parts = []
    for f in (0, 1):
        tids_f = sorted(folds_df.loc[folds_df["fold"] == f, "task_id"].tolist())
        qf = train[(train["task_id"].isin(tids_f)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"]).reset_index(drop=True)
        qf["cv_fold"] = f
        q_parts.append(qf)
        sup_parts.append(train[(train["task_id"].isin(tids_f)) & (train["row_idx"] < 6)])
    q01_df = pd.concat(q_parts, ignore_index=True)
    sup01_df = pd.concat(sup_parts, ignore_index=True)
    targets_01 = q01_df["output"].str.split(" ").str[-1].tolist()
    fold_split_01 = q01_df["cv_fold"].to_numpy()

    sup_feats_01 = _build_task_support_feats(sup01_df)
    delta_probs_01 = _build_exact_delta_probs(sup01_df)
    align_models_01 = _build_align_models(sup01_df)

    # Priors common to Fold 0 & Fold 1: r01, r02, r08
    sym_priors = ["r01", "r02", "r08"]
    sym_weights = [MODEL_REGISTRY[m][2] for m in sym_priors]
    sym_oof_01 = []
    for m in sym_priors:
        f0_name = MODEL_REGISTRY[m][0]
        f1_name = f0_name.replace("_f0.npy", "_f1.npy")
        arr0 = np.load(ARTIFACTS_ACTIVE / f0_name)
        arr1 = np.load(ARTIFACTS_ACTIVE / f1_name)
        sym_oof_01.append(np.concatenate([arr0, arr1], axis=0))

    p01_b_f0 = json.loads((ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f0_beams.json").read_text(encoding="utf-8"))
    p01_b_f1 = json.loads((ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f1_beams.json").read_text(encoding="utf-8"))
    p01_b_01 = p01_b_f0 + p01_b_f1

    p01_arr_01 = np.concatenate([
        np.load(ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f0.npy"),
        np.load(ARTIFACTS_ACTIVE / "oof_p01_v2_aligned_cot_f1.npy"),
    ], axis=0)
    m_p01_0 = accuracy_at_k(targets_01[:30600], p01_arr_01[:30600, 0], p01_arr_01[:30600, 1])
    m_p01_1 = accuracy_at_k(targets_01[30600:], p01_arr_01[30600:, 0], p01_arr_01[30600:, 1])
    print(f"Base p01_v2 solo | f0={m_p01_0['acc_at_2']:.5f} f1={m_p01_1['acc_at_2']:.5f} mean={(m_p01_0['acc_at_2']+m_p01_1['acc_at_2'])/2:.5f}", flush=True)

    cand_61k, base_feats_61k = _build_v3_candidate_df(
        q01_df["task_id"].tolist(), q01_df["input"].tolist(),
        sym_priors, sym_weights, sym_oof_01, p01_b_01, 3.0,
        sup_feats_01, delta_probs_01, targets=targets_01,
    )
    feats_61k = _augment_v4_features(
        cand_61k, base_feats_61k, q01_df["input"].tolist(), sym_oof_01, sym_weights, p01_b_01, 3.0, align_models_01
    )
    pool_61k = cand_61k.groupby("q_idx")["label"].max().mean()
    print(f"cand_61k DF: {cand_61k.shape} | feats={len(feats_61k)} | pool_ceiling={pool_61k:.5f}", flush=True)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tids_01_uniq = np.array(sorted(q01_df["task_id"].unique().tolist()))
    tid_to_nest_01 = {tid: nf for nf, (_, va) in enumerate(kf.split(tids_01_uniq)) for tid in tids_01_uniq[va]}
    cand_61k["nest_fold"] = cand_61k["tid"].map(tid_to_nest_01)

    print("\n=== Stage A: Multi-Fold 61.2k Stack (p01 + r01, r02, r08) ===", flush=True)
    res_61k = _fit_eval_stack(cand_61k, feats_61k, targets_01, fold_split_01, len(q01_df), seed_offset=0)

    # Check diversity parameter out-of-fold on Stage A
    p1_nodiv, p2_nodiv = _extract_top2_masked(cand_61k, res_61k["oof_scores"]["best"], len(q01_df), ban_echo=True, div_alpha=0.0)
    m_nodiv = accuracy_at_k(targets_01, p1_nodiv, p2_nodiv)
    best_div = 0.0
    best_div_m = m_nodiv
    for da in (0.05, 0.10, 0.20, 0.35):
        p1_d, p2_d = _extract_top2_masked(cand_61k, res_61k["oof_scores"]["best"], len(q01_df), ban_echo=True, div_alpha=da)
        md = accuracy_at_k(targets_01, p1_d, p2_d)
        print(f"  [pair div_alpha={da:.2f}] all={md['acc_at_2']:.5f} (delta={md['acc_at_2']-m_nodiv['acc_at_2']:+.5f})", flush=True)
        if md["acc_at_2"] > best_div_m["acc_at_2"] + 1e-4:
            best_div = da
            best_div_m = md
    print(f"Chosen pair div_alpha={best_div:.2f}", flush=True)

    # Stage B: Fold 0 full-6-prior stack (r01, r02, r04, r04b, r05, r08 + p01) + blend check with Stage A on Fold 0
    print("\n=== Stage B: Fold 0 All-6-Prior Stack (r01..r08 + p01) ===", flush=True)
    all6_priors = ["r01", "r02", "r04", "r04b", "r05", "r08"]
    all6_weights = [MODEL_REGISTRY[m][2] for m in all6_priors]
    all6_oof_f0 = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][0]) for m in all6_priors]
    q0_df = q_parts[0]
    targets_0 = targets_01[:30600]
    cand_f0_all6, base_feats_f0 = _build_v3_candidate_df(
        q0_df["task_id"].tolist(), q0_df["input"].tolist(),
        all6_priors, all6_weights, all6_oof_f0, p01_b_f0, 3.0,
        sup_feats_01, delta_probs_01, targets=targets_0,
    )
    feats_f0_all6 = _augment_v4_features(
        cand_f0_all6, base_feats_f0, q0_df["input"].tolist(), all6_oof_f0, all6_weights, p01_b_f0, 3.0, align_models_01
    )
    f0_tids_uniq = np.array(sorted(q0_df["task_id"].unique().tolist()))
    tid_to_nest_f0 = {tid: nf for nf, (_, va) in enumerate(kf.split(f0_tids_uniq)) for tid in f0_tids_uniq[va]}
    cand_f0_all6["nest_fold"] = cand_f0_all6["tid"].map(tid_to_nest_f0)
    res_f0_all6 = _fit_eval_stack(cand_f0_all6, feats_f0_all6, targets_0, None, len(q0_df), seed_offset=100)

    # Check blend of Stage A (trained without Fold 0's all6 leaks? Wait: Stage A OOF on Fold 0 is 5-fold nested out-of-fold!) + Stage B on Fold 0!
    cand_61k_f0 = cand_61k[cand_61k["q_idx"] < 30600].copy()
    cand_61k_f0["sc_a"] = res_61k["oof_scores"]["best"][cand_61k["q_idx"].to_numpy() < 30600]
    sc_b_f0 = res_f0_all6["oof_scores"]["best"]
    sc_b_z = (sc_b_f0 - sc_b_f0.mean()) / max(1e-8, sc_b_f0.std())
    sc_a_z = (cand_61k_f0["sc_a"].to_numpy() - res_61k["oof_scores"]["best"].mean()) / max(1e-8, res_61k["oof_scores"]["best"].std())
    map_a = dict(zip(zip(cand_61k_f0["q_idx"].to_numpy(), cand_61k_f0["cand"].tolist()), sc_a_z))
    aligned_a_on_f0 = np.array([map_a.get((int(qi), c), -5.0) for qi, c in zip(cand_f0_all6["q_idx"], cand_f0_all6["cand"])])

    best_blend_w = 1.0  # weight on Stage B
    best_blend_m = res_f0_all6["best_metrics"]
    for wb in (0.0, 0.25, 0.35, 0.50, 0.65, 0.75, 1.0):
        sc_bl = wb * sc_b_z + (1.0 - wb) * aligned_a_on_f0
        p1_bl, p2_bl = _extract_top2_masked(cand_f0_all6, sc_bl, len(q0_df), ban_echo=True, div_alpha=best_div)
        m_bl = accuracy_at_k(targets_0, p1_bl, p2_bl)
        print(f"  [Fold0 blend w_all6={wb:.2f}] Acc@1={m_bl['acc_at_1']:.5f} | Acc@2={m_bl['acc_at_2']:.5f}", flush=True)
        if m_bl["acc_at_2"] > best_blend_m["acc_at_2"]:
            best_blend_w = wb
            best_blend_m = m_bl

    sc_final_f0 = best_blend_w * sc_b_z + (1.0 - best_blend_w) * aligned_a_on_f0
    p1_f0_fin, p2_f0_fin = _extract_top2_masked(cand_f0_all6, sc_final_f0, len(q0_df), ban_echo=True, div_alpha=best_div)
    m_f0_fin = accuracy_at_k(targets_0, p1_f0_fin, p2_f0_fin)
    p1_f1_fin, p2_f1_fin = _extract_top2_masked(
        cand_61k[cand_61k["q_idx"] >= 30600].assign(q_idx=lambda d: d["q_idx"] - 30600),
        res_61k["oof_scores"]["best"][cand_61k["q_idx"].to_numpy() >= 30600],
        30600, ban_echo=True, div_alpha=best_div,
    )
    m_f1_fin = accuracy_at_k(targets_01[30600:], p1_f1_fin, p2_f1_fin)
    print(f"\nFINAL CV SUMMARY | Fold 0={m_f0_fin['acc_at_2']:.5f} (r11 baseline 0.74438, p01 {m_p01_0['acc_at_2']:.5f}) | Fold 1={m_f1_fin['acc_at_2']:.5f} (p01 {m_p01_1['acc_at_2']:.5f}) | Mean={(m_f0_fin['acc_at_2']+m_f1_fin['acc_at_2'])/2:.5f} | w_all6={best_blend_w:.2f}", flush=True)

    if args.oof_only:
        print(f"Finished --oof-only in {time.time()-t_start:.1f}s")
        return

    # Build weighted 5-fold fused test beams + top-6 candidate beams cleanly while matching top-4 stats
    fw = args.fold_weights
    w_sum = sum(fw)
    f_test_beams = [json.loads((ARTIFACTS_ACTIVE / f"test_p01_v2_aligned_cot_f{k}_beams.json").read_text(encoding="utf-8")) for k in range(5)]
    fused_test_beams = []
    for i in range(len(sample_sub)):
        agg: dict[str, float] = {}
        for k, bl in enumerate(f_test_beams):
            for word, sc in bl[i]:
                ws = str(word).strip()
                if ws:
                    agg[ws] = agg.get(ws, 0.0) + fw[k] * (float(sc) / 3.0) / w_sum
        items = sorted(agg.items(), key=lambda x: -x[1])
        fused_test_beams.append([(w, float(s)) for w, s in items[:4]])

    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_tr = train[train["task_id"].isin(test_tr_tids)]
    test_sup_df = pd.concat([test_sup_t, test_sup_tr], ignore_index=True)
    test_sup_feats = _build_task_support_feats(test_sup_df)
    test_delta_probs = _build_exact_delta_probs(test_sup_df)
    test_align_models = _build_align_models(test_sup_df)

    all6_test = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][1]) for m in all6_priors]
    cand_test_b, bfeats_tb = _build_v3_candidate_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(),
        all6_priors, all6_weights, all6_test, fused_test_beams, 1.0,
        test_sup_feats, test_delta_probs, targets=None,
    )
    feats_tb = _augment_v4_features(
        cand_test_b, bfeats_tb, test_q["input"].tolist(), all6_test, all6_weights, fused_test_beams, 1.0, test_align_models
    )

    sym_test = [np.load(ARTIFACTS_ACTIVE / MODEL_REGISTRY[m][1]) for m in sym_priors]
    cand_test_a, bfeats_ta = _build_v3_candidate_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(),
        sym_priors, sym_weights, sym_test, fused_test_beams, 1.0,
        test_sup_feats, test_delta_probs, targets=None,
    )
    feats_ta = _augment_v4_features(
        cand_test_a, bfeats_ta, test_q["input"].tolist(), sym_test, sym_weights, fused_test_beams, 1.0, test_align_models
    )

    sc_t_a = _score_bundle(res_61k, cand_test_a, feats_61k)
    sc_t_b = _score_bundle(res_f0_all6, cand_test_b, feats_f0_all6)
    sc_t_az = (sc_t_a - res_61k["oof_scores"]["best"].mean()) / max(1e-8, res_61k["oof_scores"]["best"].std())
    sc_t_bz = (sc_t_b - sc_b_f0.mean()) / max(1e-8, sc_b_f0.std())

    map_ta = dict(zip(zip(cand_test_a["q_idx"].to_numpy(), cand_test_a["cand"].tolist()), sc_t_az))
    aligned_ta = np.array([map_ta.get((int(qi), c), -5.0) for qi, c in zip(cand_test_b["q_idx"], cand_test_b["cand"])])
    sc_t_fin = best_blend_w * sc_t_bz + (1.0 - best_blend_w) * aligned_ta
    p1_t, p2_t = _extract_top2_masked(cand_test_b, sc_t_fin, len(sample_sub), ban_echo=True, div_alpha=best_div)

    run_id = args.run_id
    bundle = {
        "res_61k_models": res_61k["models"], "res_61k_z": res_61k["zstats"], "res_61k_mode": res_61k["best_name"], "feats_61k": feats_61k,
        "res_f0_models": res_f0_all6["models"], "res_f0_z": res_f0_all6["zstats"], "res_f0_mode": res_f0_all6["best_name"], "feats_f0": feats_f0_all6,
        "w_all6": best_blend_w, "div_alpha": best_div, "fold_weights": fw,
        "oof_a_mean": float(res_61k["oof_scores"]["best"].mean()), "oof_a_std": float(max(1e-8, res_61k["oof_scores"]["best"].std())),
        "oof_b_mean": float(sc_b_f0.mean()), "oof_b_std": float(max(1e-8, sc_b_f0.std())),
    }
    model_path = ARTIFACTS_ACTIVE / f"model_{run_id}_f01.joblib"
    joblib.dump(bundle, model_path)
    write_meta_json(
        model_path, run_id=run_id, shape=None, dtype="joblib", rows=len(cand_61k), fold="f0_f1", seed=42,
        producer="scripts/train_reranker_v4_multifold.py", status="active",
        note=f"Multi-fold 4-family stack (61.2k f0+f1 + f0 all6) w_all6={best_blend_w:.2f}",
    )

    oof0_arr = np.array(list(zip(p1_f0_fin, p2_f0_fin)), dtype="<U64")
    oof0_p = ARTIFACTS_ACTIVE / f"oof_{run_id}_f0.npy"
    np.save(oof0_p, oof0_arr)
    write_meta_json(oof0_p, run_id=run_id, shape=list(oof0_arr.shape), dtype=str(oof0_arr.dtype), rows=len(oof0_arr), fold=0, seed=42, producer="scripts/train_reranker_v4_multifold.py", status="active", note="Reranker v5 Fold 0 nested OOF.")

    oof1_arr = np.array(list(zip(p1_f1_fin, p2_f1_fin)), dtype="<U64")
    oof1_p = ARTIFACTS_ACTIVE / f"oof_{run_id}_f1.npy"
    np.save(oof1_p, oof1_arr)
    write_meta_json(oof1_p, run_id=run_id, shape=list(oof1_arr.shape), dtype=str(oof1_arr.dtype), rows=len(oof1_arr), fold=1, seed=42, producer="scripts/train_reranker_v4_multifold.py", status="active", note="Reranker v5 Fold 1 nested OOF.")

    test_arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    test_p = ARTIFACTS_ACTIVE / f"test_{run_id}.npy"
    np.save(test_p, test_arr)
    write_meta_json(test_p, run_id=run_id, shape=list(test_arr.shape), dtype=str(test_arr.dtype), rows=len(test_arr), fold="f0_f1", seed=42, producer="scripts/train_reranker_v4_multifold.py", status="active", note="Reranker v5 weighted 5-fold test predictions.")

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sub_path = SUBMISSIONS_DIR / f"{args.sub_prefix}_{run_id}.csv"
    sub_out.to_csv(sub_path, index=False)

    metrics = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t_start, 2),
        "fold_weights": fw,
        "stage_a_mode": res_61k["best_name"],
        "stage_b_mode": res_f0_all6["best_name"],
        "w_all6": best_blend_w,
        "div_alpha": best_div,
        "fold0_cv": m_f0_fin,
        "fold1_cv": m_f1_fin,
        "two_fold_mean_acc2": (m_f0_fin["acc_at_2"] + m_f1_fin["acc_at_2"]) / 2.0,
        "p01_v2_fold0_solo": m_p01_0,
        "p01_v2_fold1_solo": m_p01_1,
        "pool_ceiling_61k": float(pool_61k),
    }
    m_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(m_path, run_id=run_id, shape=None, dtype="json", rows=None, fold="f0_f1", seed=42, producer="scripts/train_reranker_v4_multifold.py", status="active", note="Multi-fold v5 reranker metrics.")
    print(f"Saved {sub_path} and metrics in {time.time()-t_start:.1f}s.")


if __name__ == "__main__":
    main()
