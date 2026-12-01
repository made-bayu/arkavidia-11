from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from transducer_model import (
    PerTaskTransducerBaseline,
    UnigramCharReference,
    eval_task_batch_worker,
)
from utils import (
    ARTIFACTS_ACTIVE,
    ARTIFACTS_EVIDENCE,
    LOGS_DIR,
    SUBMISSIONS_DIR,
    accuracy_at_k,
    load_raw_data,
    write_meta_json,
)


def _build_task_groups(train_df: pd.DataFrame) -> dict[str, list[tuple[int, str, str]]]:
    groups: dict[str, list[tuple[int, str, str]]] = {}
    for tid, ridx, inp, out in zip(
        train_df["task_id"], train_df["row_idx"], train_df["input"], train_df["output"]
    ):
        groups.setdefault(tid, []).append((int(ridx), inp, out))
    for tid in groups:
        groups[tid].sort(key=lambda x: x[0])
    return groups


def _run_parallel_predict(
    model: object,
    task_items: list[tuple[str, list[tuple[str, str]], list[str]]],
    n_workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, list[tuple[str, str]]]:
    if n_workers <= 1 or len(task_items) < 200:
        res = eval_task_batch_worker((model, task_items))
        return dict(res)
    chunk_size = max(1, (len(task_items) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [
        (model, task_items[i : i + chunk_size])
        for i in range(0, len(task_items), chunk_size)
    ]
    out_map: dict[str, list[tuple[str, str]]] = {}
    if executor is not None:
        for batch_res in executor.map(eval_task_batch_worker, chunks):
            for tid, preds in batch_res:
                out_map[tid] = preds
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for batch_res in ex.map(eval_task_batch_worker, chunks):
                for tid, preds in batch_res:
                    out_map[tid] = preds
    return out_map


def _eval_slice(
    targets: list[str],
    p1: list[str],
    p2: list[str],
    wcs: list[int],
    len_eqs: list[bool],
) -> dict:
    overall = accuracy_at_k(targets, p1, p2)
    wc1_idx = [i for i, w in enumerate(wcs) if w == 1]
    wc2_idx = [i for i, w in enumerate(wcs) if w >= 2]
    eq_idx = [i for i, e in enumerate(len_eqs) if e]
    neq_idx = [i for i, e in enumerate(len_eqs) if not e]

    def _sub(idxs: list[int]) -> dict:
        return accuracy_at_k(
            [targets[i] for i in idxs],
            [p1[i] for i in idxs],
            [p2[i] for i in idxs],
        )

    return {
        "overall": overall,
        "wc_eq_1": _sub(wc1_idx),
        "wc_ge_2": _sub(wc2_idx),
        "always_len_eq": _sub(eq_idx),
        "len_changing": _sub(neq_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--benchmark", type=int, default=0, help="Run benchmark on N tasks only and exit.")
    args = parser.parse_args()

    log_path = LOGS_DIR / "r01_20261130_transducer_baseline.log"
    t_start = time.time()

    train, test, sample_sub = load_raw_data()
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)
    folds_df = pd.read_csv(ARTIFACTS_EVIDENCE / "folds_task_strat5_seed42.csv")
    tid_to_fold = dict(zip(folds_df["task_id"], folds_df["fold"]))
    tid_to_leq = dict(zip(folds_df["task_id"], folds_df["always_len_eq"]))

    task_groups = _build_task_groups(train)

    if args.benchmark > 0:
        sample_tids = list(folds_df["task_id"].iloc[: args.benchmark])
        tr_sub = train[train["task_id"].isin(folds_df["task_id"].iloc[args.benchmark : args.benchmark + 2000])]
        t0 = time.time()
        m = PerTaskTransducerBaseline().fit(tr_sub)
        t_fit = time.time() - t0
        items = [
            (
                tid,
                [(r[1], r[2]) for r in task_groups[tid] if r[0] < 6],
                [r[1] for r in task_groups[tid] if r[0] >= 8],
            )
            for tid in sample_tids
        ]
        t1 = time.time()
        preds = _run_parallel_predict(m, items, args.workers)
        t_pred = time.time() - t1
        targets = [r[2].split(" ")[-1] for tid in sample_tids for r in task_groups[tid] if r[0] >= 8]
        p1 = [p[0] for tid in sample_tids for p in preds[tid]]
        p2 = [p[1] for tid in sample_tids for p in preds[tid]]
        acc = accuracy_at_k(targets, p1, p2)
        print(f"Benchmark ({args.benchmark} tasks, {args.workers} workers): fit={t_fit:.2f}s, pred={t_pred:.2f}s")
        print(f"Projected 5-fold (35.6k task inferences): {t_pred * (35600 / args.benchmark):.1f}s")
        print("Sample Acc:", acc)
        return

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # ------------------------------------------------------------------
    # Reference 0: Identity copy (sample_submission equivalent)
    # ------------------------------------------------------------------
    ref0_folds_t = []
    ref0_folds_tr = []
    for f in range(5):
        val_tids = sorted(folds_df.loc[folds_df["fold"] == f, "task_id"].tolist())
        t_tgt, t_p1, t_p2 = [], [], []
        tr_tgt, tr_p1, tr_p2 = [], [], []
        for tid in val_tids:
            rows = task_groups[tid]
            for r in rows:
                if r[0] >= 8:
                    lw = r[1].split(" ")[-1]
                    t_tgt.append(r[2].split(" ")[-1])
                    t_p1.append(lw)
                    t_p2.append(lw)
                if r[0] == 12:
                    lw = r[1].split(" ")[-1]
                    tr_tgt.append(r[2].split(" ")[-1])
                    tr_p1.append(lw)
                    tr_p2.append(lw)
        ref0_folds_t.append(accuracy_at_k(t_tgt, t_p1, t_p2))
        ref0_folds_tr.append(accuracy_at_k(tr_tgt, tr_p1, tr_p2))

    ref0_summary = {
        "T_style_acc2_mean": float(np.mean([x["acc_at_2"] for x in ref0_folds_t])),
        "T_style_acc2_std": float(np.std([x["acc_at_2"] for x in ref0_folds_t])),
        "TR_style_acc2_mean": float(np.mean([x["acc_at_2"] for x in ref0_folds_tr])),
    }
    log(f"[Ref 0 Identity Copy] T*-style Acc@2={ref0_summary['T_style_acc2_mean']:.5f} +/- {ref0_summary['T_style_acc2_std']:.5f}")

    # ------------------------------------------------------------------
    # Helper to run full 5-fold CV + test prediction for a model class
    # ------------------------------------------------------------------
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        def run_experiment(run_id: str, model_cls: type, note: str) -> dict:
            log(f"\n=== Running {run_id} ({model_cls.__name__}) ===")
            t_run = time.time()
            fold_metrics_t = []
            fold_metrics_tr = []

            all_t_targets, all_t_p1, all_t_p2, all_t_wcs, all_t_leq = [], [], [], [], []
            all_tr_targets, all_tr_p1, all_tr_p2, all_tr_wcs, all_tr_leq = [], [], [], [], []

            for f in range(5):
                tf = time.time()
                train_tids = set(folds_df.loc[folds_df["fold"] != f, "task_id"])
                val_tids = sorted(folds_df.loc[folds_df["fold"] == f, "task_id"].tolist())
                tr_df_f = train[train["task_id"].isin(train_tids)]

                model = model_cls().fit(tr_df_f)
                model_path = ARTIFACTS_ACTIVE / f"model_{run_id}_f{f}.joblib"
                joblib.dump(model, model_path, compress=3)
                write_meta_json(
                    model_path,
                    run_id=run_id,
                    shape=None,
                    dtype="joblib",
                    rows=len(tr_df_f),
                    fold=f,
                    seed=42,
                    producer=f"scripts/train_baseline.py --run {run_id}",
                    status="active",
                    note=f"{note} (fold {f} fit on 24,480 tasks)",
                )

                # T*-style: 6 supports (0..5) -> 5 queries (8..12)
                t_items = [
                    (
                        tid,
                        [(r[1], r[2]) for r in task_groups[tid] if r[0] < 6],
                        [r[1] for r in task_groups[tid] if r[0] >= 8],
                    )
                    for tid in val_tids
                ]
                t_preds = _run_parallel_predict(model, t_items, args.workers, executor=executor)

                # TR*-style diagnostic: deterministic 1,000 tasks/fold (including all test TR* tasks in fold)
                fold_df = folds_df[folds_df["fold"] == f].sort_values(
                    ["is_in_test_tr", "task_id"], ascending=[False, True]
                )
                tr_diag_tids = sorted(fold_df["task_id"].iloc[:1000].tolist())
                tr_items = [
                    (
                        tid,
                        [(r[1], r[2]) for r in task_groups[tid] if r[0] < 12],
                        [r[1] for r in task_groups[tid] if r[0] == 12],
                    )
                    for tid in tr_diag_tids
                ]
                tr_preds = _run_parallel_predict(model, tr_items, args.workers, executor=executor)

                f_t_tgt, f_t_p1, f_t_p2, f_t_wc, f_t_leq = [], [], [], [], []
                for tid in val_tids:
                    leq = bool(tid_to_leq[tid])
                    q_rows = [r for r in task_groups[tid] if r[0] >= 8]
                    for r, (a, b) in zip(q_rows, t_preds[tid]):
                        f_t_tgt.append(r[2].split(" ")[-1])
                        f_t_p1.append(a)
                        f_t_p2.append(b)
                        f_t_wc.append(len(r[1].split(" ")))
                        f_t_leq.append(leq)

                f_tr_tgt, f_tr_p1, f_tr_p2, f_tr_wc, f_tr_leq = [], [], [], [], []
                for tid in tr_diag_tids:
                    leq = bool(tid_to_leq[tid])
                    r12 = [r for r in task_groups[tid] if r[0] == 12][0]
                    a, b = tr_preds[tid][0]
                    f_tr_tgt.append(r12[2].split(" ")[-1])
                    f_tr_p1.append(a)
                    f_tr_p2.append(b)
                    f_tr_wc.append(len(r12[1].split(" ")))
                    f_tr_leq.append(leq)

                oof_arr = np.array(list(zip(f_t_p1, f_t_p2)), dtype="<U64")
                oof_path = ARTIFACTS_ACTIVE / f"oof_{run_id}_f{f}.npy"
                np.save(oof_path, oof_arr)
                write_meta_json(
                    oof_path,
                    run_id=run_id,
                    shape=list(oof_arr.shape),
                    dtype=str(oof_arr.dtype),
                    rows=len(oof_arr),
                    fold=f,
                    seed=42,
                    producer=f"scripts/train_baseline.py --run {run_id}",
                    status="active",
                    note=f"T*-style OOF predictions (pred_1, pred_2) for fold {f} sorted by task_id, row_idx 8..12.",
                )

                m_t = _eval_slice(f_t_tgt, f_t_p1, f_t_p2, f_t_wc, f_t_leq)
                m_tr = _eval_slice(f_tr_tgt, f_tr_p1, f_tr_p2, f_tr_wc, f_tr_leq)
                fold_metrics_t.append(m_t)
                fold_metrics_tr.append(m_tr)

                all_t_targets.extend(f_t_tgt)
                all_t_p1.extend(f_t_p1)
                all_t_p2.extend(f_t_p2)
                all_t_wcs.extend(f_t_wc)
                all_t_leq.extend(f_t_leq)

                all_tr_targets.extend(f_tr_tgt)
                all_tr_p1.extend(f_tr_p1)
                all_tr_p2.extend(f_tr_p2)
                all_tr_wcs.extend(f_tr_wc)
                all_tr_leq.extend(f_tr_leq)

                log(
                    f"  Fold {f} ({time.time()-tf:.1f}s): "
                    f"T*-style Acc@1={m_t['overall']['acc_at_1']:.5f} Acc@2={m_t['overall']['acc_at_2']:.5f} | "
                    f"TR*-style Acc@1={m_tr['overall']['acc_at_1']:.5f} Acc@2={m_tr['overall']['acc_at_2']:.5f}"
                )

            full_model = model_cls().fit(train)
            full_model_path = ARTIFACTS_ACTIVE / f"model_{run_id}.joblib"
            joblib.dump(full_model, full_model_path, compress=3)
            write_meta_json(
                full_model_path,
                run_id=run_id,
                shape=None,
                dtype="joblib",
                rows=len(train),
                fold="all",
                seed=42,
                producer=f"scripts/train_baseline.py --run {run_id}",
                status="active",
                note=f"{note} (final fit on all 30,600 train tasks)",
            )

            t_acc1_folds = [m["overall"]["acc_at_1"] for m in fold_metrics_t]
            t_acc2_folds = [m["overall"]["acc_at_2"] for m in fold_metrics_t]
            tr_acc1_folds = [m["overall"]["acc_at_1"] for m in fold_metrics_tr]
            tr_acc2_folds = [m["overall"]["acc_at_2"] for m in fold_metrics_tr]

            summary = {
                "run_id": run_id,
                "model_class": model_cls.__name__,
                "elapsed_sec": round(time.time() - t_run, 2),
                "ref0_identity_copy": ref0_summary,
                "T_style_6sup_5q": {
                    "acc_at_1_mean": float(np.mean(t_acc1_folds)),
                    "acc_at_1_std": float(np.std(t_acc1_folds)),
                    "acc_at_2_mean": float(np.mean(t_acc2_folds)),
                    "acc_at_2_std": float(np.std(t_acc2_folds)),
                    "fold_acc_at_2": [float(x) for x in t_acc2_folds],
                    "subgroups": _eval_slice(all_t_targets, all_t_p1, all_t_p2, all_t_wcs, all_t_leq),
                },
                "TR_style_12sup_1q": {
                    "acc_at_1_mean": float(np.mean(tr_acc1_folds)),
                    "acc_at_1_std": float(np.std(tr_acc1_folds)),
                    "acc_at_2_mean": float(np.mean(tr_acc2_folds)),
                    "acc_at_2_std": float(np.std(tr_acc2_folds)),
                    "fold_acc_at_2": [float(x) for x in tr_acc2_folds],
                    "subgroups": _eval_slice(all_tr_targets, all_tr_p1, all_tr_p2, all_tr_wcs, all_tr_leq),
                },
            }

            metrics_path = ARTIFACTS_ACTIVE / f"metrics_{run_id}.json"
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_meta_json(
                metrics_path,
                run_id=run_id,
                shape=None,
                dtype="json",
                rows=None,
                fold="5-fold",
                seed=42,
                producer=f"scripts/train_baseline.py --run {run_id}",
                status="active",
                note=f"5-fold OOF metrics summary for {run_id}.",
            )

            log(
                f"  [SUMMARY {run_id}] "
                f"T* Acc@1={summary['T_style_6sup_5q']['acc_at_1_mean']:.5f} | "
                f"T* Acc@2={summary['T_style_6sup_5q']['acc_at_2_mean']:.5f} +/- {summary['T_style_6sup_5q']['acc_at_2_std']:.5f} | "
                f"TR* Acc@2={summary['TR_style_12sup_1q']['acc_at_2_mean']:.5f} +/- {summary['TR_style_12sup_1q']['acc_at_2_std']:.5f}"
            )
            return summary

        r00_summary = run_experiment(
            "r00_20261130_unigram_char_ref",
            UnigramCharReference,
            "Fold-smoothed per-task unigram character substitution reference",
        )
        r01_summary = run_experiment(
            "r01_20261130_transducer_baseline",
            PerTaskTransducerBaseline,
            "Structural wrapper + core transform + state-aware character transducer baseline",
        )

        # Predict test queries using saved all-rows r01 model
        log("\nPredicting test.csv queries with model_r01_20261130_transducer_baseline.joblib...")
        loaded_r01 = joblib.load(ARTIFACTS_ACTIVE / "model_r01_20261130_transducer_baseline.joblib")

        test_sup_map: dict[str, list[tuple[str, str]]] = {}
        for tid, g in test[test["role"] == "support"].groupby("task_id", sort=False):
            test_sup_map[tid] = list(zip(g["input"], g["output"]))

        test_q_df = test[test["role"] == "query"].copy()
        test_items: list[tuple[str, list[tuple[str, str]], list[str]]] = []
        test_q_row_ids: dict[str, list[str]] = {}
        for tid, g in test_q_df.groupby("task_id", sort=False):
            if tid.startswith("TR"):
                sup = [(r[1], r[2]) for r in task_groups[tid]]
            else:
                sup = test_sup_map[tid]
            test_items.append((tid, sup, g["input"].tolist()))
            test_q_row_ids[tid] = g["row_id"].tolist()

        test_preds_by_tid = _run_parallel_predict(loaded_r01, test_items, args.workers, executor=executor)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    row_to_preds: dict[str, tuple[str, str]] = {}
    for tid, rids in test_q_row_ids.items():
        for rid, pred_pair in zip(rids, test_preds_by_tid[tid]):
            row_to_preds[rid] = pred_pair

    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = [row_to_preds[rid][0] for rid in sub_out["row_id"]]
    sub_out["pred_2"] = [row_to_preds[rid][1] for rid in sub_out["row_id"]]

    sub_path = SUBMISSIONS_DIR / "sub_01_r01_20261130_transducer_baseline.csv"
    sub_out.to_csv(sub_path, index=False)

    test_arr = np.array(list(zip(sub_out["pred_1"], sub_out["pred_2"])), dtype="<U64")
    test_npy_path = ARTIFACTS_ACTIVE / "test_r01_20261130_transducer_baseline.npy"
    np.save(test_npy_path, test_arr)
    write_meta_json(
        test_npy_path,
        run_id="r01_20261130_transducer_baseline",
        shape=list(test_arr.shape),
        dtype=str(test_arr.dtype),
        rows=len(test_arr),
        fold="all",
        seed=42,
        producer="scripts/train_baseline.py",
        status="active",
        note="Test predictions (pred_1, pred_2) aligned to sample_submission.csv row_id order.",
    )

    log(f"Saved submission: {sub_path} ({len(sub_out)} rows)")
    log(f"Total elapsed: {time.time() - t_start:.1f}s")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
