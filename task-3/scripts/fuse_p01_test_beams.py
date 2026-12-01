from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils import ARTIFACTS_ACTIVE, SUBMISSIONS_DIR, load_raw_data, write_meta_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--tta-per-fold", type=float, default=3.0)
    parser.add_argument("--run-id", default="p01_v2_aligned_cot_5fold")
    parser.add_argument("--sub-name", default="sub_12_p01_v2_aligned_cot_5fold.csv")
    args = parser.parse_args()

    folds = args.folds
    weights = args.weights if args.weights is not None else [1.0] * len(folds)
    assert len(folds) == len(weights)
    w_sum = sum(weights)

    beam_lists = []
    for k in folds:
        bp = ARTIFACTS_ACTIVE / f"test_p01_v2_aligned_cot_f{k}_beams.json"
        assert bp.exists(), f"Missing {bp}"
        beam_lists.append(json.loads(bp.read_text(encoding="utf-8")))

    _, test, sample_sub = load_raw_data()
    n = len(sample_sub)
    for k, bl in zip(folds, beam_lists):
        assert len(bl) == n, f"Fold {k} len {len(bl)} != {n}"

    fused_beams: list[list[tuple[str, float]]] = []
    preds: list[tuple[str, str]] = []
    for i in range(n):
        agg: dict[str, float] = {}
        for bl, w in zip(beam_lists, weights):
            for word, sc in bl[i]:
                ws = str(word).strip()
                if ws:
                    agg[ws] = agg.get(ws, 0.0) + w * (float(sc) / args.tta_per_fold) / w_sum
        items = sorted(agg.items(), key=lambda x: -x[1])
        p1 = items[0][0] if items else "a"
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        if p2 == p1:
            p2 = "b" if p1 == "a" else "a"
        preds.append((p1, p2))
        fused_beams.append([(w, float(s)) for w, s in items[:4]])

    top1_mean = sum(b[0][1] for b in fused_beams) / n
    print(f"Fused {len(folds)} folds ({folds}, weights={weights}) over {n} queries | mean top1_p={top1_mean:.4f}")

    arr = np.array(preds, dtype="<U64")
    arr_path = ARTIFACTS_ACTIVE / f"test_{args.run_id}.npy"
    np.save(arr_path, arr)
    write_meta_json(
        arr_path, run_id=args.run_id, shape=list(arr.shape), dtype=str(arr.dtype), rows=n,
        fold=f"folds_{''.join(map(str, folds))}", seed=42,
        producer=f"scripts/fuse_p01_test_beams.py --folds {' '.join(map(str, folds))}",
        status="active", note=f"Fused {len(folds)}-fold p01_v2 TTA-3 test predictions."
    )

    beams_path = ARTIFACTS_ACTIVE / f"test_{args.run_id}_beams.json"
    beams_path.write_text(json.dumps(fused_beams), encoding="utf-8")
    write_meta_json(
        beams_path, run_id=args.run_id, shape=f"{n}xtop4", dtype="json", rows=n,
        fold=f"folds_{''.join(map(str, folds))}", seed=42,
        producer=f"scripts/fuse_p01_test_beams.py --folds {' '.join(map(str, folds))}",
        status="active", note=f"Fused {len(folds)}-fold p01_v2 normalized top-4 beams."
    )

    sub = pd.DataFrame({
        "row_id": sample_sub["row_id"].values,
        "pred_1": [p[0] for p in preds],
        "pred_2": [p[1] for p in preds],
    })
    sub_path = SUBMISSIONS_DIR / args.sub_name
    sub.to_csv(sub_path, index=False)
    print(f"Saved {sub_path}: shape={sub.shape}")


if __name__ == "__main__":
    main()
