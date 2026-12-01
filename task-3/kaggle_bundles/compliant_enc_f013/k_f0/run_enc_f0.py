import os
import subprocess
import sys
from pathlib import Path

FOLD = 0
ROOT = Path("/kaggle/input")
matches = list(ROOT.rglob("train_encoder_only.py"))
assert matches, f"train_encoder_only.py not found under {ROOT}"
script = str(matches[0])

import torch
n_gpus = torch.cuda.device_count()
print(f"Found {script} | GPUs={n_gpus} | launching Fold {FOLD} Encoder-Only...", flush=True)

base_args = [
    "--fold", str(FOLD),
    "--run-id", "enc_only_v1",
    "--d-model", "512",
    "--n-heads", "8",
    "--n-layers", "10",
    "--d-ff", "1408",
    "--max-steps", "20000",
    "--max-hours", "3.5",
    "--batch-size", "8",
    "--grad-accum", "2",
    "--lr", "5e-4",
    "--eval-batch-size", "32",
    "--beam-size", "6",
    "--predict-test",
    "--test-tta", "5",
    "--eval-full",
    "--eval-tta", "3",
]

if n_gpus >= 2:
    cmd = ["torchrun", f"--nproc_per_node={n_gpus}", script] + base_args
else:
    cmd = [sys.executable, script] + base_args

subprocess.run(cmd, check=True)
