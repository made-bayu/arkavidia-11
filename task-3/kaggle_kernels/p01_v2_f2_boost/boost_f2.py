import os
import subprocess
import sys
import torch
from pathlib import Path

os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

n_gpus = max(1, torch.cuda.device_count())
root_in = Path("/kaggle/input")
script_path = str(next(root_in.rglob("train_p01_v2_aligned_cot.py")))
ckpt_f2 = str(next(root_in.rglob("model_f2.pt")))
print(f"Found {script_path}, ckpt={ckpt_f2}; launching DDP f2 boost on {n_gpus} GPUs...", flush=True)

cmd = [
    sys.executable, "-m", "torch.distributed.run",
    "--standalone",
    "--nproc_per_node", str(n_gpus),
    script_path,
    "--fold", "2",
    "--run-id", "p01_v2_aligned_cot",
    "--resume-ckpt", ckpt_f2,
    "--max-hours", "1.1",
    "--max-steps", "27000",
    "--batch-size", "10",
    "--grad-accum", "2",
    "--lr", "5e-4",
    "--d-model", "512",
    "--n-heads", "8",
    "--n-layers", "12",
    "--d-ff", "1408",
    "--eval-every-sec", "900",
    "--eval-batch-size", "16",
    "--skip-pilot",
    "--predict-test",
    "--test-tta", "3",
]
subprocess.run(cmd, check=True)
