import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

T0 = time.time()
HARD_STOP_SEC = 2580.0  # 43.0 min safety cap inside 48m quota

ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SCRIPT = str(next(ROOT.rglob("train_encoder_only.py")))
DATA_DIR = str(next(ROOT.rglob("train.csv")).parent)
FOLDS_SRC = next(ROOT.rglob("folds_task_strat5_seed42.csv"))
TEST_SRC = next(ROOT.rglob("test.csv"))

# Ensure folds + test + train sit cleanly under one dir (/kaggle/working/_data symlink or local copies)
DLOC = WORK / "_data_dir"
DLOC.mkdir(parents=True, exist_ok=True)
for fn, src in [("train.csv", Path(DATA_DIR) / "train.csv"), ("test.csv", TEST_SRC), ("folds_task_strat5_seed42.csv", FOLDS_SRC)]:
    dst = DLOC / fn
    if not dst.exists():
        os.symlink(str(src), str(dst))

CKPT = {k: str(next(ROOT.rglob(f"model_enc_only_v1_f{k}.pt"))) for k in range(5)}
print(f"Found script={SCRIPT} | ckpts={list(CKPT.keys())}", flush=True)


def run_parallel(jobs: list[tuple[int, list[str]]], tag: str, timeout_sec: float | None = None) -> None:
    procs = []
    for gpu, cmd in jobs:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"[{tag} @ {time.time()-T0:.0f}s] GPU {gpu}: {' '.join(cmd[-10:])}", flush=True)
        procs.append((gpu, subprocess.Popen(cmd, env=env)))

    t_start = time.time()
    for gpu, p in procs:
        rem = None if timeout_sec is None else max(30.0, timeout_sec - (time.time() - t_start))
        try:
            rc = p.wait(timeout=rem)
            if rc != 0:
                raise RuntimeError(f"[{tag}] GPU {gpu} exited with {rc}")
        except subprocess.TimeoutExpired:
            print(f"[{tag}] GPU {gpu} hit safety timeout; terminating cleanly.", flush=True)
            p.terminate()
            p.wait(timeout=15)


# Copy initial best f1 and f3 checkpoints into WORK so best_ckpt tracking starts from prior best
for k in (1, 3):
    shutil.copy2(CKPT[k], WORK / f"model_enc_only_v1_f{k}.pt")

common = [
    "--run-id", "enc_only_v1",
    "--data-dir", str(DLOC),
    "--out-dir", str(WORK),
    "--d-model", "512",
    "--n-heads", "8",
    "--n-layers", "8",
    "--d-ff", "1408",
    "--max-steps", "16000",
    "--batch-size", "8",
    "--grad-accum", "2",
    "--lr", "5e-4",
    "--eval-batch-size", "32",
    "--beam-size", "8",
    "--skip-pilot",
]

# Wave 1 (0..18m): Parallel boost f1 (GPU 0) + f3 (GPU 1) for 0.22h (13.2m) + immediate predict-test TTA-5
wave1 = [
    (0, [sys.executable, SCRIPT, "--fold", "1", "--max-hours", "0.22", "--eval-every-sec", "400",
         "--resume-ckpt", CKPT[1], "--predict-test", "--test-tta", "5"] + common),
    (1, [sys.executable, SCRIPT, "--fold", "3", "--max-hours", "0.22", "--eval-every-sec", "400",
         "--resume-ckpt", CKPT[3], "--predict-test", "--test-tta", "5"] + common),
]
run_parallel(wave1, "WAVE1_BOOST_TEST")

# Remove bulky latest checkpoints from WORK; keep boosted model_enc_only_v1_f{1,3}.pt
for k in (1, 3):
    lp = WORK / f"latest_enc_only_v1_f{k}.pt"
    if lp.exists():
        lp.unlink()

# Wave 2 (~18..24m): Parallel test-only eval on f0 (GPU 0) + f2 (GPU 1)
wave2 = [
    (0, [sys.executable, SCRIPT, "--fold", "0", "--eval-only", "--resume-ckpt", CKPT[0], "--predict-test", "--test-tta", "5"] + common),
    (1, [sys.executable, SCRIPT, "--fold", "2", "--eval-only", "--resume-ckpt", CKPT[2], "--predict-test", "--test-tta", "5"] + common),
]
run_parallel(wave2, "WAVE2_TEST_0_2")

# Wave 3 (~24..34m): f4 test (GPU 0) + f3 full OOF TTA=1 (GPU 1) in parallel!
f3_best = str(WORK / "model_enc_only_v1_f3.pt")
wave3 = [
    (0, [sys.executable, SCRIPT, "--fold", "4", "--eval-only", "--resume-ckpt", CKPT[4], "--predict-test", "--test-tta", "5"] + common),
    (1, [sys.executable, SCRIPT, "--fold", "3", "--eval-only", "--resume-ckpt", f3_best, "--eval-full", "--eval-tta", "1"] + common),
]
rem_w3 = HARD_STOP_SEC - (time.time() - T0)
if rem_w3 > 120:
    run_parallel(wave3, "WAVE3_TEST4_OOF3", timeout_sec=rem_w3)

# Wave 4 (only if > 8m margin remains): f0 full OOF TTA=1 + f1 full OOF TTA=1
rem_w4 = HARD_STOP_SEC - (time.time() - T0)
if rem_w4 > 480:
    f1_best = str(WORK / "model_enc_only_v1_f1.pt")
    wave4 = [
        (0, [sys.executable, SCRIPT, "--fold", "0", "--eval-only", "--resume-ckpt", CKPT[0], "--eval-full", "--eval-tta", "1"] + common),
        (1, [sys.executable, SCRIPT, "--fold", "1", "--eval-only", "--resume-ckpt", f1_best, "--eval-full", "--eval-tta", "1"] + common),
    ]
    run_parallel(wave4, "WAVE4_OOF01", timeout_sec=rem_w4)

# Clean symlink dir so Kaggle doesn't bundle dataset symlinks
shutil.rmtree(DLOC, ignore_errors=True)

# Fuse all available encoder folds' test beams right away into sub_enc_only_5fold.csv
avail_folds = [k for k in range(5) if (WORK / f"test_enc_only_v1_f{k}_beams.json").exists()]
print(f"Fusing available test folds: {avail_folds} @ elapsed={time.time()-T0:.1f}s", flush=True)
if avail_folds:
    te = pd.read_csv(TEST_SRC, keep_default_na=False)
    q_df = te[te["output"] == ""].reset_index(drop=True)
    beam_lists = [json.loads((WORK / f"test_enc_only_v1_f{k}_beams.json").read_text(encoding="utf-8")) for k in avail_folds]
    preds = []
    for i in range(len(q_df)):
        in_last = q_df.loc[i, "input"].split(" ")[-1]
        agg = {}
        for bl in beam_lists:
            for w, sc in bl[i]:
                ws = str(w).strip()
                if ws and ws != in_last:
                    agg[ws] = agg.get(ws, 0.0) + float(sc) / 5.0
        items = sorted(agg.items(), key=lambda x: -x[1])
        p1 = items[0][0] if items else "a"
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        preds.append((p1, p2))
    sub = pd.DataFrame({"row_id": q_df["row_id"].values, "pred_1": [p[0] for p in preds], "pred_2": [p[1] for p in preds]})
    sub.to_csv(WORK / "sub_enc_only_5fold.csv", index=False)
    print(f"Saved {WORK / 'sub_enc_only_5fold.csv'}: shape={sub.shape}", flush=True)

print(f"ALL DONE cleanly in {time.time()-T0:.1f}s", flush=True)
