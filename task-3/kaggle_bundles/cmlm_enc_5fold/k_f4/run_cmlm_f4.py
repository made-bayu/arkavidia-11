import subprocess
import sys
from pathlib import Path

import torch

FOLD = 4
ROOT = Path("/kaggle/input")
all_scripts = sorted(ROOT.rglob("train_encoder_only.py"))
cmlm_scripts = [p for p in all_scripts if "--cmlm-prob" in p.read_text(encoding="utf-8")]
matches = cmlm_scripts or [p for p in all_scripts if "cmlm" in str(p).lower()] or all_scripts
assert matches, f"train_encoder_only.py not found under {ROOT}"
script = str(matches[0])

ckpt_matches = list(ROOT.rglob(f"model_enc_only_v1_f{FOLD}.pt"))
n_gpus = torch.cuda.device_count()
has_ws = bool(ckpt_matches)
print(
    f"Found {script} | GPUs={n_gpus} | fold={FOLD} | warmstart={ckpt_matches[0] if has_ws else 'scratch'}",
    flush=True,
)

base_args = [
    "--fold", str(FOLD),
    "--run-id", "enc_cmlm_v1",
    "--d-model", "512",
    "--n-heads", "8",
    "--n-layers", "8",
    "--d-ff", "1408",
    "--batch-size", "8",
    "--grad-accum", "2",
    "--eval-batch-size", "48",
    "--beam-size", "16",
    "--cmlm-prob", "0.70",
    "--cmlm-min-mask", "0.15",
    "--cmlm-max-mask", "0.90",
    "--cmlm-reveal-tail-prob", "0.75",
    "--refine-steps", "3",
    "--refine-len-beam", "2",
    "--refine-blend", "0.75",
    "--skip-pilot",
    "--predict-test",
    "--test-tta", "5",
    "--eval-full",
    "--eval-tta", "2",
]

if has_ws:
    base_args += ["--warmstart-ckpt", str(ckpt_matches[0]), "--lr", "3.5e-4", "--max-steps", "10000", "--max-hours", "2.8"]
else:
    base_args += ["--lr", "5e-4", "--max-steps", "16000", "--max-hours", "3.8"]

cmd = (["torchrun", f"--nproc_per_node={n_gpus}", script] if n_gpus >= 2 else [sys.executable, script]) + base_args
subprocess.run(cmd, check=True)
