from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import pandas as pd

from utils import ARTIFACTS_ACTIVE, SUBMISSIONS_DIR, load_raw_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub", default="sub_01_r01_20261130_transducer_baseline.csv")
    parser.add_argument("--model", default="model_r01_20261130_transducer_baseline.joblib")
    args = parser.parse_args()

    sub_path = Path(args.sub)
    if not sub_path.is_absolute():
        sub_path = SUBMISSIONS_DIR / args.sub

    train, test, sample_sub = load_raw_data()
    sub = pd.read_csv(sub_path, keep_default_na=False)

    assert list(sub.columns) == ["row_id", "pred_1", "pred_2"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == len(sample_sub) == 4700, f"Bad row count: {len(sub)}"
    assert (sub["row_id"].values == sample_sub["row_id"].values).all(), "row_id order/set mismatch!"
    assert not sub.isna().any().any(), "NaNs found in submission!"

    pat = re.compile(r"^[a-z]+$")
    bad_p1 = [x for x in sub["pred_1"] if not pat.match(x)]
    bad_p2 = [x for x in sub["pred_2"] if not pat.match(x)]
    assert not bad_p1, f"Invalid pred_1 examples: {bad_p1[:5]}"
    assert not bad_p2, f"Invalid pred_2 examples: {bad_p2[:5]}"

    test_q = test[test["role"] == "query"].set_index("row_id")
    raw_last = [test_q.loc[rid, "input"].split(" ")[-1] for rid in sub["row_id"]]
    diff_rate = float((sub["pred_1"] != sub["pred_2"]).mean())
    raw_copy_rate = float((sub["pred_1"] == pd.Series(raw_last)).mean())

    print(f"Verified file: {sub_path}")
    print(f"Submission shape: {sub.shape}")
    print(f"pred_1 != pred_2 rate: {diff_rate:.4f}")
    print(f"pred_1 == raw_last_word rate: {raw_copy_rate:.4f}")

    if args.model and args.model.lower() != "none":
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = ARTIFACTS_ACTIVE / args.model
        model = joblib.load(model_path)
        train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)

        t_q = test[(test["role"] == "query") & (~test["task_id"].str.startswith("TR"))].head(100)
        tr_q = test[(test["role"] == "query") & (test["task_id"].str.startswith("TR"))].head(100)
        slice_q = pd.concat([t_q, tr_q], ignore_index=True)

        test_sup_map = {
            tid: list(zip(g["input"], g["output"]))
            for tid, g in test[test["role"] == "support"].groupby("task_id", sort=False)
        }
        tr_tasks_needed = set(tr_q["task_id"].unique())
        tr_sup_map = {
            tid: list(zip(g.sort_values("row_idx")["input"], g.sort_values("row_idx")["output"]))
            for tid, g in train[train["task_id"].isin(tr_tasks_needed)].groupby("task_id", sort=False)
        }

        repred = {}
        for tid, g in slice_q.groupby("task_id", sort=False):
            sup = tr_sup_map[tid] if tid.startswith("TR") else test_sup_map[tid]
            preds = model.predict_task(sup, g["input"].tolist())
            for rid, (p1, p2) in zip(g["row_id"], preds):
                repred[rid] = (p1, p2)

        sub_idx = sub.set_index("row_id")
        mismatches = sum(
            1
            for rid, (p1, p2) in repred.items()
            if sub_idx.loc[rid, "pred_1"] != p1 or sub_idx.loc[rid, "pred_2"] != p2
        )
        assert mismatches == 0, f"Standalone reload mismatch on {mismatches}/200 queries!"
        print("Standalone reload check (100 T* + 100 TR* queries): 200/200 bit-for-bit match!")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
