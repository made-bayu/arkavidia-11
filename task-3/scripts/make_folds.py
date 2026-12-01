from __future__ import annotations

import collections
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from utils import ARTIFACTS_EVIDENCE, load_raw_data, write_meta_json


def _dominant_delta_bucket(deltas: list[int]) -> str:
    if not deltas:
        return "mixed"
    counts = collections.Counter(deltas)
    top_delta, top_cnt = counts.most_common(1)[0]
    if top_cnt / len(deltas) < 0.60:
        return "mixed"
    if top_delta == 0:
        return "0"
    if top_delta == 1:
        return "+1"
    if top_delta == 2:
        return "+2"
    if top_delta >= 3:
        return "+3+"
    return "neg"


def main() -> None:
    train, test, _ = load_raw_data()
    test_tr_tasks = set(test.loc[test["task_id"].str.startswith("TR"), "task_id"].unique())

    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    sup = train[train["row_idx"] < 8]

    records = []
    for tid, g in sup.groupby("task_id", sort=True):
        deltas: list[int] = []
        always_eq = True
        for inp, out in zip(g["input"], g["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                d = len(wo) - len(wi)
                deltas.append(d)
                if d != 0:
                    always_eq = False
        bucket = _dominant_delta_bucket(deltas)
        in_test_tr = tid in test_tr_tasks
        records.append(
            {
                "task_id": tid,
                "is_in_test_tr": in_test_tr,
                "always_len_eq": always_eq,
                "dominant_len_delta_bucket": bucket,
                "stratum": f"{int(in_test_tr)}_{int(always_eq)}_{bucket}",
            }
        )

    df = pd.DataFrame(records)
    vc = df["stratum"].value_counts()
    rare = set(vc[vc < 5].index)
    if rare:
        df["stratum_adj"] = df["stratum"].where(~df["stratum"].isin(rare), "other")
    else:
        df["stratum_adj"] = df["stratum"]

    # If 'other' itself has < 5, merge into largest stratum
    vc2 = df["stratum_adj"].value_counts()
    if (vc2 < 5).any():
        largest = vc2.index[0]
        small = set(vc2[vc2 < 5].index)
        df["stratum_adj"] = df["stratum_adj"].where(~df["stratum_adj"].isin(small), largest)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df, df["stratum_adj"])):
        df.loc[val_idx, "fold"] = fold

    out_df = df[
        ["task_id", "fold", "is_in_test_tr", "always_len_eq", "dominant_len_delta_bucket"]
    ].copy()

    out_path = ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv"
    out_df.to_csv(out_path, index=False)

    write_meta_json(
        out_path,
        run_id="folds_task_strat5_seed42",
        shape=list(out_df.shape),
        dtype="csv",
        rows=len(out_df),
        fold="5-fold",
        seed=42,
        producer="scripts/make_folds.py",
        status="evidence",
        note="Canonical 5-fold StratifiedKFold (seed=42) over 30,600 train tasks using row_idx 0..7 structural properties + test TR flag.",
    )

    print("Saved:", out_path)
    print("Total unique tasks:", out_df["task_id"].nunique(), "rows:", len(out_df))
    print("Tasks per fold:", out_df["fold"].value_counts().sort_index().to_dict())
    print("Test TR tasks per fold:", out_df.groupby("fold")["is_in_test_tr"].sum().to_dict())
    print("Always-len-eq per fold:", out_df.groupby("fold")["always_len_eq"].sum().to_dict())
    print("Dominant delta buckets:\n", pd.crosstab(out_df["fold"], out_df["dominant_len_delta_bucket"]))


if __name__ == "__main__":
    main()
