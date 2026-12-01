import os
import subprocess
import sys
import torch

os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
n_gpus = max(1, torch.cuda.device_count())
script_path = str(next(Path("/kaggle/input").rglob("train_p01_v2_aligned_cot.py")))
print(f"Found {script_path}; launching DDP f0 on {n_gpus} GPUs...", flush=True)

cmd = [
    sys.executable, "-m", "torch.distributed.run",
    "--standalone",
    "--nproc_per_node", str(n_gpus),
    script_path,
    "--fold", "0",
    "--run-id", "p01_v2_aligned_cot",
    "--max-hours", "4.2",
    "--max-steps", "20000",
    "--batch-size", "10",
    "--grad-accum", "2",
    "--lr", "5e-4",
    "--d-model", "512",
    "--n-heads", "8",
    "--n-layers", "12",
    "--d-ff", "1408",
    "--eval-every-sec", "900",
    "--eval-batch-size", "32",
    "--eval-full",
    "--predict-test",
    "--test-tta", "3",
]
subprocess.run(cmd, check=True)
