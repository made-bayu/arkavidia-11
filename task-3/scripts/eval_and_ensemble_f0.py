from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    SUBMISSIONS_DIR,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)

MODEL_SPECS = [
    ("r01", "oof_r01_20261130_transducer_baseline_f0.npy", "test_r01_20261130_transducer_baseline.npy"),
    ("r02", "oof_r02_20261130_transducer_v2_f0.npy", "test_r02_20261130_transducer_v2.npy"),
    ("r04", "oof_r04_20261130_ic_multiquery_f0.npy", "test_r04_20261130_ic_multiquery_f0.npy"),
    ("r05", "oof_r05_20261130_r02_refiner_f0.npy", "test_r05_20261130_r02_refiner_f0.npy"),
]


def _pick_top2_weighted(arrays: list[np.ndarray], weights: list[tuple[float, float]]) -> tuple[list[str], list[str]]:
    n = len(arrays[0])
    p1_out: list[str] = []
    p2_out: list[str] = []
    for i in range(n):
        scores: dict[str, float] = {}
        for arr, (w1, w2) in zip(arrays, weights):
            a = str(arr[i, 0]).strip()
            b = str(arr[i, 1]).strip()
            if a:
                scores[a] = scores.get(a, 0.0) + w1
            if b and b != a:
                scores[b] = scores.get(b, 0.0) + w2
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        g1 = ranked[0][0] if ranked else "a"
        g2 = ranked[1][0] if len(ranked) > 1 else g1
        p1_out.append(g1)
        p2_out.append(g2)
    return p1_out, p2_out


def main() -> None:
    train, _, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    f0_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())
    q0 = train[(train["task_id"].isin(f0_tids)) & (train["row_idx"] >= 8)].sort_values(["task_id", "row_idx"])
    targets = q0["output"].str.split(" ").str[-1].tolist()

    available = []
    for name, oof_fn, test_fn in MODEL_SPECS:
        op = ARTIFACTS_ACTIVE / oof_fn
        tp = ARTIFACTS_ACTIVE / test_fn
        if op.exists() and tp.exists():
            oof_arr = np.load(op)
            test_arr = np.load(tp)
            assert len(oof_arr) == len(targets), f"{name} OOF len mismatch: {len(oof_arr)} vs {len(targets)}"
            assert len(test_arr) == len(sample_sub), f"{name} test len mismatch: {len(test_arr)}"
            m = accuracy_at_k(targets, oof_arr[:, 0], oof_arr[:, 1])
            available.append((name, oof_arr, test_arr, m))
            print(f"[{name}] Fold 0 (n={m['n']}): Acc@1={m['acc_at_1']:.5f} | Acc@2={m['acc_at_2']:.5f}")

    if len(available) < 2:
        print("Need >= 2 models for ensemble.")
        return

    # Sort available models by Fold 0 Acc@2 descending
    available.sort(key=lambda x: x[3]["acc_at_2"], reverse=True)
    best_name, best_oof, best_test, best_m = available[0]
    print(f"\nBest single model on Fold 0: {best_name} (Acc@2={best_m['acc_at_2']:.5f})")

    # Search clean, simple weighting schemes (no overfitting!)
    oofs = [x[1] for x in available]
    tests = [x[2] for x in available]
    names = [x[0] for x in available]

    candidates = []
    # 1) Direct top-1 hedging between top-2 models: pred_1 = best_p1, pred_2 = second_p1 (fallback best_p2)
    if len(available) >= 2:
        p1_h = [str(x) for x in oofs[0][:, 0]]
        p2_h = [str(b) if str(b) != str(a) else str(c) for a, b, c in zip(oofs[0][:, 0], oofs[1][:, 0], oofs[0][:, 1])]
        mh = accuracy_at_k(targets, p1_h, p2_h)
        candidates.append(("hedge_top2_p1", mh, ("hedge", (0, 1))))

    # 2) Diverse vote grid over top-3 models (or all available)
    weight_presets = [
        ("equal_p1_p2", [(1.0, 0.55) for _ in available]),
        ("best_heavy", [(1.6 if i == 0 else (1.1 if i == 1 else 0.8), 0.7 if i == 0 else 0.45) for i in range(len(available))]),
        ("top3_p1_focused", [(1.5 if i == 0 else (1.15 if i == 1 else (0.9 if i == 2 else 0.3)), 0.55 if i == 0 else 0.35) for i in range(len(available))]),
        ("neural_plus_sym", [(1.4 if n in ("r03", "r04") else (0.95 if n == "r02" else 0.3), 0.6 if n in ("r03", "r04") else 0.4) for n in names]),
    ]
    for label, ws in weight_presets:
        p1, p2 = _pick_top2_weighted(oofs, ws)
        m = accuracy_at_k(targets, p1, p2)
        candidates.append((label, m, ("weights", ws)))

    for label, m, _ in candidates:
        print(f"  Ensemble [{label:18s}]: Acc@1={m['acc_at_1']:.5f} | Acc@2={m['acc_at_2']:.5f} (vs best {m['acc_at_2']-best_m['acc_at_2']:+.5f})")

    candidates.sort(key=lambda x: x[1]["acc_at_2"], reverse=True)
    win_label, win_m, win_cfg = candidates[0]

    if win_m["acc_at_2"] <= best_m["acc_at_2"]:
        print(f"\nNo ensemble beat {best_name}; keeping {best_name} as best submission.")
        return

    if win_cfg[0] == "hedge":
        oof_p1 = [str(x) for x in oofs[0][:, 0]]
        oof_p2 = [str(b) if str(b) != str(a) else str(c) for a, b, c in zip(oofs[0][:, 0], oofs[1][:, 0], oofs[0][:, 1])]
        test_p1 = [str(x) for x in tests[0][:, 0]]
        test_p2 = [str(b) if str(b) != str(a) else str(c) for a, b, c in zip(tests[0][:, 0], tests[1][:, 0], tests[0][:, 1])]
    else:
        ws = win_cfg[1]
        oof_p1, oof_p2 = _pick_top2_weighted(oofs, ws)
        test_p1, test_p2 = _pick_top2_weighted(tests, ws)

    run_id = "r06_20261130_hybrid_ensemble"
    oof_arr = np.array(list(zip(oof_p1, oof_p2)), dtype="<U64")
    oof_path = ARTIFACTS_ACTIVE / f"oof_{run_id}_f0.npy"
    np.save(oof_path, oof_arr)
    write_meta_json(
        oof_path,
        run_id=run_id,
        shape=list(oof_arr.shape),
        dtype=str(oof_arr.dtype),
        rows=len(oof_arr),
        fold=0,
        seed=42,
        producer="scripts/eval_and_ensemble_f0.py",
        status="active",
        note=f"Fold 0 ensemble ({win_label}) over {names}.",
    )

    test_arr = np.array(list(zip(test_p1, test_p2)), dtype="<U64")
    test_path = ARTIFACTS_ACTIVE / f"test_{run_id}.npy"
    np.save(test_path, test_arr)
    write_meta_json(
        test_path,
        run_id=run_id,
        shape=list(test_arr.shape),
        dtype=str(test_arr.dtype),
        rows=len(test_arr),
        fold=0,
        seed=42,
        producer="scripts/eval_and_ensemble_f0.py",
        status="active",
        note=f"Test ensemble ({win_label}) over {names}.",
    )

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = test_p1
    sub_out["pred_2"] = test_p2
    sub_path = SUBMISSIONS_DIR / f"sub_06_{run_id}.csv"
    sub_out.to_csv(sub_path, index=False)

    metrics = {
        "run_id": run_id,
        "models_used": names,
        "winning_strategy": win_label,
        "fold0_acc_at_1": win_m["acc_at_1"],
        "fold0_acc_at_2": win_m["acc_at_2"],
        "best_single_model": best_name,
        "best_single_fold0_acc_at_2": best_m["acc_at_2"],
        "gain_over_best_single": win_m["acc_at_2"] - best_m["acc_at_2"],
        "single_models": {x[0]: x[3] for x in available},
    }
    m_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_meta_json(
        m_path,
        run_id=run_id,
        shape=None,
        dtype="json",
        rows=None,
        fold=0,
        seed=42,
        producer="scripts/eval_and_ensemble_f0.py",
        status="active",
        note=f"Fold 0 ensemble metrics ({win_label}).",
    )
    print(f"\nSaved ensemble submission: {sub_path} (Fold 0 Acc@2={win_m['acc_at_2']:.5f})")


if __name__ == "__main__":
    main()
