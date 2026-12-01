import os
import subprocess
import sys
import torch
from pathlib import Path

n_gpus = max(1, torch.cuda.device_count())
root_in = Path("/kaggle/input")
script_path = str(next(root_in.rglob("train_p01_v2_aligned_cot.py")))
ckpts = {k: str(next(root_in.rglob(f"model_f{k}.pt"))) for k in (0, 1, 3, 4)}
print(f"Found script={script_path} | gpus={n_gpus} | ckpts={ckpts}", flush=True)


def run_fold(fold: int, gpu_id: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        sys.executable, "-u", script_path,
        "--fold", str(fold),
        "--run-id", "p01_v2_aligned_cot",
        "--eval-only",
        "--skip-pilot",
        "--resume-ckpt", ckpts[fold],
        "--eval-batch-size", "24",
        "--predict-test",
        "--test-tta", "3",
    ]
    print(f"Launching f{fold} on GPU {gpu_id}...", flush=True)
    return subprocess.Popen(cmd, env=env)


pairs = [(0, 1), (3, 4)] if n_gpus >= 2 else [(0,), (1,), (3,), (4,)]
for grp in pairs:
    procs = [(f, run_fold(f, idx)) for idx, f in enumerate(grp)]
    for f, p in procs:
        rc = p.wait()
        assert rc == 0, f"Inference failed on fold {f} with rc={rc}"
        print(f"Completed test inference for f{f}", flush=True)
