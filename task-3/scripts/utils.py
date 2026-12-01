from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "task-3-datavidia-11-0"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
ARTIFACTS_ACTIVE = ARTIFACTS_DIR / "active"
ARTIFACTS_EVIDENCE = ARTIFACTS_DIR / "evidence"
ARTIFACTS_ARCHIVE = ARTIFACTS_DIR / "archive"
ARTIFACTS_SCRATCH = ARTIFACTS_DIR / "scratch"
SUBMISSIONS_DIR = PROJECT_DIR / "submissions"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = PROJECT_DIR / "logs"

INPUT_CHARS = "abdeghiklmnoprstuwy"
OUTPUT_CHARS = "abcdefghijklmnopqrstuvwxyz"
VOWELS = frozenset("aeiou")


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_meta_json(
    artifact_path: Path | str,
    *,
    run_id: str,
    shape: Any,
    dtype: str,
    rows: int | None,
    fold: str | int,
    seed: int | None,
    producer: str,
    status: str,
    note: str,
) -> Path:
    p = Path(artifact_path)
    meta_path = p.parent / f"{p.stem}.meta.json"
    payload = {
        "path": str(p.relative_to(PROJECT_DIR)).replace("\\", "/"),
        "run_id": run_id,
        "shape": list(shape) if isinstance(shape, (tuple, list)) else shape,
        "dtype": dtype,
        "rows": rows,
        "fold": fold,
        "seed": seed,
        "producer": producer,
        "sha256": sha256_file(p) if p.exists() else None,
        "size_bytes": p.stat().st_size if p.exists() else None,
        "status": status,
        "note": note,
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return meta_path


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train.csv", keep_default_na=False)
    test = pd.read_csv(RAW_DIR / "test.csv", keep_default_na=False)
    sample_sub = pd.read_csv(RAW_DIR / "sample_submission.csv", keep_default_na=False)
    return train, test, sample_sub


def accuracy_at_k(
    targets: Iterable[str],
    pred1: Iterable[str],
    pred2: Iterable[str],
) -> dict[str, float | int]:
    t_list = [str(t).strip() for t in targets]
    p1_list = [str(p).strip() for p in pred1]
    p2_list = [str(p).strip() for p in pred2]
    n = len(t_list)
    if n == 0:
        return {"n": 0, "acc_at_1": 0.0, "acc_at_2": 0.0}
    c1 = 0
    c2 = 0
    for t, a, b in zip(t_list, p1_list, p2_list):
        if a and a == t:
            c1 += 1
        if (a and a == t) or (b and b == t):
            c2 += 1
    return {
        "n": n,
        "hits_at_1": c1,
        "hits_at_2": c2,
        "acc_at_1": c1 / n,
        "acc_at_2": c2 / n,
    }
