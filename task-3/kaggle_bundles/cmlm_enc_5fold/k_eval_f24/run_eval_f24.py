import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/kaggle/input")
all_scripts = sorted(ROOT.rglob("train_encoder_only.py"))
cmlm_scripts = [p for p in all_scripts if "--cmlm-prob" in p.read_text(encoding="utf-8")]
script = str((cmlm_scripts or all_scripts)[0])
ck2 = str(next(ROOT.rglob("model_enc_only_v1_f2.pt")))
ck4 = str(next(ROOT.rglob("model_enc_only_v1_f4.pt")))

common = [
    "--run-id", "enc_only_v1",
    "--d-model", "512", "--n-heads", "8", "--n-layers", "8", "--d-ff", "1408",
    "--eval-only", "--skip-pilot",
    "--eval-batch-size", "48", "--beam-size", "16",
    "--eval-full", "--eval-tta", "1",
    "--predict-test", "--test-tta", "5",
]
procs = []
for gpu, fold, ck in [(0, "2", ck2), (1, "4", ck4)]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable, script, "--fold", fold, "--resume-ckpt", ck] + common
    print(f"GPU {gpu} -> fold {fold} beam=16 eval...", flush=True)
    procs.append((gpu, subprocess.Popen(cmd, env=env)))

for gpu, p in procs:
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"GPU {gpu} failed with code {rc}")
print("DONE f2 + f4 beam=16 OOF and test cleanly!", flush=True)
