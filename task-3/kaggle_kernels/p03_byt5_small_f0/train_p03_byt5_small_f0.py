from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def format_prompt(supports: list[tuple[str, str]], q_in: str) -> str:
    sup_str = " || ".join(f"{si} => {so}" for si, so in supports)
    return f"{sup_str} ||| {q_in} =>"


def extract_last_words(beams: list[str]) -> tuple[str, str]:
    cands: list[str] = []
    for txt in beams:
        parts = txt.strip().split()
        lw = parts[-1] if parts else ""
        # Keep only lowercase ASCII word chars if trailing noise occurred
        lw = "".join(ch for ch in lw if "a" <= ch <= "z")
        if lw and lw not in cands:
            cands.append(lw)
    if not cands:
        return "a", "b"
    p1 = cands[0]
    p2 = cands[1] if len(cands) > 1 else p1
    return p1, p2


class ByT5EpisodeDataset(IterableDataset):
    def __init__(
        self,
        task_ids: list[str],
        task_groups: dict[str, list[tuple[int, str, str]]],
        samples_needed: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.task_ids = task_ids
        self.task_groups = task_groups
        self.samples_needed = samples_needed
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        nw = info.num_workers if info is not None else 1
        rng = random.Random(self.seed + 1009 * wid)
        per_worker = (self.samples_needed + nw - 1) // nw
        n_tasks = len(self.task_ids)
        for _ in range(per_worker):
            tid = self.task_ids[rng.randrange(n_tasks)]
            rows = self.task_groups[tid]
            q_idx = rng.randrange(len(rows))
            others = [rows[j] for j in range(len(rows)) if j != q_idx]
            n_sup = 6 if rng.random() < 0.85 else rng.randint(7, min(10, len(others)))
            sup_rows = rng.sample(others, min(n_sup, len(others)))
            sup = [(r[1], r[2]) for r in sup_rows]
            yield format_prompt(sup, rows[q_idx][1]), rows[q_idx][2]


def make_collate_fn(tokenizer: Any, max_src_len: int = 960, max_tgt_len: int = 132):
    def _collate(batch: list[tuple[str, str]]):
        srcs = [b[0] for b in batch]
        tgts = [b[1] for b in batch]
        enc = tokenizer(srcs, padding=True, truncation=True, max_length=max_src_len, return_tensors="pt")
        dec = tokenizer(text_target=tgts, padding=True, truncation=True, max_length=max_tgt_len, return_tensors="pt")
        labels = dec["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return enc["input_ids"], enc["attention_mask"], labels

    return _collate


@torch.no_grad()
def evaluate_episodes(
    base_model: Any,
    tokenizer: Any,
    episodes: list[tuple[list[tuple[str, str]], str]],
    targets: list[str],
    device: torch.device,
    batch_size: int = 32,
    num_beams: int = 2,
    num_return_sequences: int = 2,
    max_src_len: int = 960,
    max_new_tokens: int = 132,
) -> tuple[dict[str, float | int], list[tuple[str, str]]]:
    base_model.eval()
    preds: list[tuple[str, str]] = []
    prompts = [format_prompt(sup, q_in) for sup, q_in in episodes]
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_src_len, return_tensors="pt").to(device)
        gen = base_model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            early_stopping=True,
        )
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for j in range(len(chunk)):
            beams = decoded[j * num_return_sequences : (j + 1) * num_return_sequences]
            preds.append(extract_last_words(beams))

    n = len(targets)
    c1 = sum(1 for t, (a, _) in zip(targets, preds) if a and a == t)
    c2 = sum(1 for t, (a, b) in zip(targets, preds) if (a and a == t) or (b and b == t))
    return {"n": n, "hits_at_1": c1, "hits_at_2": c2, "acc_at_1": c1 / max(1, n), "acc_at_2": c2 / max(1, n)}, preds


def locate_files(local_mode: bool) -> dict[str, Path]:
    if local_mode:
        proj = Path(__file__).resolve().parent.parent.parent
        return {
            "train": proj / "task-3-datavidia-11-0" / "train.csv",
            "folds": proj / "artifacts" / "evidence" / "folds_task_strat5_seed42.csv",
            "model_dir": proj / "kaggle_datasets" / "ark3-byt5-small",
            "out_dir": proj / "artifacts" / "scratch" / "p03_smoke",
        }
    root = Path("/kaggle/input")
    found: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.name == "train.csv":
            found["train"] = p
        elif p.name == "folds_task_strat5_seed42.csv":
            found["folds"] = p
        elif p.name == "config.json" and (
            (p.parent / "model.safetensors").exists() or (p.parent / "pytorch_model.bin").exists()
        ):
            found["model_dir"] = p.parent
    assert len(found) == 3, f"Missing inputs under /kaggle/input: {found}"
    found["out_dir"] = Path("/kaggle/working")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-hours", type=float, default=0.50)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every-sec", type=float, default=600.0)
    args = parser.parse_args()

    t_global = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    paths = locate_files(local_mode=args.smoke)
    out_dir = paths["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading train, folds, and ByT5-small weights...", flush=True)
    train = pd.read_csv(paths["train"], keep_default_na=False)
    folds_df = pd.read_csv(paths["folds"])
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)

    if args.smoke:
        sub_tids = folds_df["task_id"].iloc[:120].tolist()
        train = train[train["task_id"].isin(sub_tids)].copy()
        folds_df = folds_df[folds_df["task_id"].isin(sub_tids)].copy()
        args.max_steps = 2
        args.batch_size = 2
        args.grad_accum = 1
        args.eval_every_sec = 999999.0

    task_groups: dict[str, list[tuple[int, str, str]]] = {}
    for tid, ridx, inp, out in zip(train["task_id"], train["row_idx"], train["input"], train["output"]):
        task_groups.setdefault(tid, []).append((int(ridx), inp, out))
    for tid in task_groups:
        task_groups[tid].sort(key=lambda x: x[0])

    train_tids = sorted(folds_df.loc[folds_df["fold"] != 0, "task_id"].tolist())
    val_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())

    # Pilot slice = first 400 Fold-0 tasks (n=2,000 queries) matching our exact local baseline yardstick
    val_pilot_tids = val_tids[: (4 if args.smoke else 400)]
    val_episodes_2k: list[tuple[list[tuple[str, str]], str]] = []
    val_targets_2k: list[str] = []
    for tid in val_pilot_tids:
        rows = task_groups[tid]
        sup = [(r[1], r[2]) for r in rows[:6]]
        for r in rows[8:]:
            val_episodes_2k.append((sup, r[1]))
            val_targets_2k.append(r[2].split(" ")[-1])

    val_fast_n = min(len(val_episodes_2k), 10 if args.smoke else 250)
    tokenizer = AutoTokenizer.from_pretrained(paths["model_dir"], local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(paths["model_dir"], local_files_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, GPUs: {torch.cuda.device_count()}, train_tasks={len(train_tids)}, pilot_val_q={len(val_episodes_2k)}", flush=True)
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    base_model = model.module if hasattr(model, "module") else model

    max_micro_steps = args.max_steps * args.grad_accum
    ds = ByT5EpisodeDataset(train_tids, task_groups, samples_needed=max_micro_steps * args.batch_size + args.batch_size * 4, seed=42)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke else 4,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(100, max(1, args.max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_acc2 = -1.0
    best_step = 0
    best_dir = out_dir / "best_byt5_small"
    t_train = time.time()
    last_val_t = t_train
    max_train_sec = args.max_hours * 3600.0

    opt_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for micro_idx, (inp_ids, attn_mask, labels) in enumerate(loader, start=1):
        inp_ids = inp_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(input_ids=inp_ids, attention_mask=attn_mask, labels=labels)
        loss = outputs.loss.mean() / args.grad_accum
        assert torch.isfinite(loss), f"Non-finite loss at micro step {micro_idx}"
        loss.backward()
        running_loss += float(outputs.loss.mean().item())

        if micro_idx % args.grad_accum != 0:
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        opt_step += 1

        if opt_step == 1 or opt_step % 25 == 0:
            avg_l = running_loss / (args.grad_accum if opt_step == 1 else 25 * args.grad_accum)
            running_loss = 0.0
            print(
                f"Step {opt_step}/{args.max_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_train:.1f}s",
                flush=True,
            )

        now = time.time()
        should_val = ((now - last_val_t) >= args.eval_every_sec) or (opt_step == args.max_steps) or ((now - t_train) >= max_train_sec)
        if should_val:
            last_val_t = now
            base_model.config.use_cache = True
            m_fast, _ = evaluate_episodes(
                base_model,
                tokenizer,
                val_episodes_2k[:val_fast_n],
                val_targets_2k[:val_fast_n],
                device=device,
                batch_size=8 if args.smoke else 32,
                num_beams=1,
                num_return_sequences=1,
            )
            print(
                f"  [VAL @ step {opt_step}, {now-t_train:.0f}s] n={m_fast['n']} Acc@1={m_fast['acc_at_1']:.5f} Acc@2={m_fast['acc_at_2']:.5f}",
                flush=True,
            )
            if m_fast["acc_at_2"] >= best_acc2:
                best_acc2 = float(m_fast["acc_at_2"])
                best_step = opt_step
                base_model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                print(f"  -> Saved checkpoint to {best_dir} ({best_acc2:.5f})", flush=True)
            base_model.config.use_cache = False
            model.train()

            if opt_step >= args.max_steps or (now - t_train) >= max_train_sec:
                print(f"Stopping pilot training at step {opt_step} (elapsed={now-t_train:.1f}s).", flush=True)
                break

    if args.smoke:
        print("Smoke test passed cleanly! Exiting before 2k beam eval.", flush=True)
        return

    eval_model = AutoModelForSeq2SeqLM.from_pretrained(best_dir, local_files_only=True).to(device) if best_dir.exists() else base_model
    eval_model.config.use_cache = True
    t_eval = time.time()
    m_2k, preds_2k = evaluate_episodes(
        eval_model,
        tokenizer,
        val_episodes_2k,
        val_targets_2k,
        device=device,
        batch_size=32,
        num_beams=2,
        num_return_sequences=2,
    )
    print(
        f"\n[FINAL PILOT n=2000] ({time.time()-t_eval:.1f}s) Acc@1={m_2k['acc_at_1']:.5f} Acc@2={m_2k['acc_at_2']:.5f} "
        f"(vs r04b=0.21800, r05=0.33050, r08=0.39700)",
        flush=True,
    )
    np.save(out_dir / "oof_p03_byt5_small_f0_2k.npy", np.array(preds_2k, dtype="<U64"))
    metrics = {
        "run_id": "p03_byt5_small_f0",
        "best_step": best_step,
        "total_opt_steps": opt_step,
        "fast_val_acc2": best_acc2,
        "pilot_2k": m_2k,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    (out_dir / "metrics_p03_byt5_small_f0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
