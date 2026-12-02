#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: ./setup_friend.sh <KAGGLE_USERNAME> [--with-ckpts bayudiatmika/ark3-enc-ckpts]"
  exit 1
fi

KUSER="$1"
CKPT_DS=""
if [ "${2:-}" = "--with-ckpts" ] && [ -n "${3:-}" ]; then
  CKPT_DS="$3"
fi

python3 - "$KUSER" "$CKPT_DS" <<'PY'
import json
import sys
from pathlib import Path

kuser = sys.argv[1]
ckpt_ds = sys.argv[2]

ds_meta = Path("dataset_cmlm_code/dataset-metadata.json")
d = json.loads(ds_meta.read_text())
d["id"] = f"{kuser}/ark3-cmlm-code"
ds_meta.write_text(json.dumps(d, indent=2) + "\n")

for p in sorted(Path(".").glob("k_*/kernel-metadata.json")):
    kd = json.loads(p.read_text())
    slug = kd["id"].split("/", 1)[1]
    kd["id"] = f"{kuser}/{slug}"
    ds_list = [f"{kuser}/ark3-cmlm-code"]
    if ckpt_ds and p.parent.name != "k_eval_f24":
        ds_list.append(ckpt_ds)
    elif p.parent.name == "k_eval_f24":
        ds_list.append(ckpt_ds or "bayudiatmika/ark3-enc-ckpts")
    kd["dataset_sources"] = ds_list
    p.write_text(json.dumps(kd, indent=2) + "\n")

print(f"Configured all metadata for Kaggle user '{kuser}' (warmstart_ds='{ckpt_ds or 'none/scratch'}')")
PY
