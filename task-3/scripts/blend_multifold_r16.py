from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from train_compliant_reranker_v2 import _build_r16_cand_df, _build_rich_align_models, _fuse_beams_norm
from train_reranker_v2_f0 import _build_task_support_feats
from train_reranker_v3_f0 import _build_exact_delta_probs
from train_reranker_v4_multifold import _build_align_models, _extract_top2_masked, _score_bundle
from utils import ARTIFACTS_ACTIVE, SUBMISSIONS_DIR, load_raw_data, write_meta_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 2, 3, 4])
    parser.add_argument("--cmlm-weights", nargs="+", type=float, default=[0.96, 1.03, 1.01, 1.00])
    parser.add_argument("--enc1-folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--enc1-weights", nargs="+", type=float, default=[0.80, 0.88, 1.25, 1.35, 1.00])
    parser.add_argument("--max-cmlm", type=int, default=16)
    parser.add_argument("--max-enc1", type=int, default=8)
    parser.add_argument("--model-joblib", default="model_r16_20261203_dual_enc_reranker.joblib")
    parser.add_argument("--sub-name", default="sub_20_r16_4fold_cmlm_test.csv")
    parser.add_argument("--pure-sub-name", default="sub_enc_cmlm_v1_4fold_wt.csv")
    args = parser.parse_args()

    t0 = time.time()
    assert len(args.folds) == len(args.cmlm_weights)
    assert len(args.enc1_folds) == len(args.enc1_weights)

    train, test, sample_sub = load_raw_data()
    bundle = joblib.load(ARTIFACTS_ACTIVE / args.model_joblib)

    cmlm_raw = [json.loads((ARTIFACTS_ACTIVE / f"test_enc_cmlm_v1_f{k}_beams.json").read_text(encoding="utf-8")) for k in args.folds]
    enc1_raw = [json.loads((ARTIFACTS_ACTIVE / f"test_enc_only_v1_f{k}_beams.json").read_text(encoding="utf-8")) for k in args.enc1_folds]

    fused_cmlm = _fuse_beams_norm(cmlm_raw, args.cmlm_weights, args.max_cmlm)
    fused_enc1 = _fuse_beams_norm(enc1_raw, args.enc1_weights, args.max_enc1)

    n_test = len(sample_sub)
    test_q = test[test["role"] == "query"].set_index("row_id").loc[sample_sub["row_id"]].reset_index()
    in_last = test_q["input"].str.split(" ").str[-1].tolist()

    # Pure CMLM weighted fusion CSV
    pure_p1, pure_p2 = [], []
    for i, il in enumerate(in_last):
        items = [(w, sc) for w, sc in fused_cmlm[i] if w and w != il]
        p1 = items[0][0] if items else "a"
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        if p2 == p1:
            p2 = "b" if p1 == "a" else "a"
        pure_p1.append(p1)
        pure_p2.append(p2)
    pure_df = sample_sub[["row_id"]].copy()
    pure_df["pred_1"] = pure_p1
    pure_df["pred_2"] = pure_p2
    pure_path = SUBMISSIONS_DIR / args.pure_sub_name
    pure_df.to_csv(pure_path, index=False)
    print(f"Saved pure {len(args.folds)}-fold CMLM CSV: {pure_path}")

    # Score with trained r16 stack
    test_sup_t = test[test["role"] == "support"]
    test_tr_tids = set(test_q.loc[test_q["task_id"].str.startswith("TR"), "task_id"].unique())
    test_sup_df = pd.concat([test_sup_t, train[train["task_id"].isin(test_tr_tids)]], ignore_index=True)

    t_cand, _ = _build_r16_cand_df(
        test_q["task_id"].tolist(), test_q["input"].tolist(),
        fused_cmlm, fused_enc1, 1.0, 1.0,
        _build_task_support_feats(test_sup_df), _build_exact_delta_probs(test_sup_df),
        _build_align_models(test_sup_df), _build_rich_align_models(test_sup_df),
        targets=None, max_cmlm=args.max_cmlm, max_enc1=args.max_enc1,
    )
    res = {"models": bundle["models"], "zstats": bundle["zstats"], "best_name": bundle["mode"]}
    t_scores = _score_bundle(res, t_cand, bundle["feat_names"])
    p1_t, p2_t = _extract_top2_masked(t_cand, t_scores, n_test, ban_echo=True, div_alpha=float(bundle.get("div_alpha", 0.0)))

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = p1_t
    sub_out["pred_2"] = p2_t
    sp = SUBMISSIONS_DIR / args.sub_name
    sub_out.to_csv(sp, index=False)

    tag = f"test_r16_{len(args.folds)}fold_cmlm"
    arr = np.array(list(zip(p1_t, p2_t)), dtype="<U64")
    tp = ARTIFACTS_ACTIVE / f"{tag}.npy"
    np.save(tp, arr)
    write_meta_json(tp, run_id="r16_20261203_dual_enc_reranker", shape=list(arr.shape), dtype=str(arr.dtype), rows=n_test, fold=f"folds_{''.join(map(str, args.folds))}", seed=42, producer="scripts/blend_multifold_r16.py", status="active", note=f"{len(args.folds)}-fold CMLM + 5-fold enc_only test predictions via r16.")
    print(f"Saved {sp} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
