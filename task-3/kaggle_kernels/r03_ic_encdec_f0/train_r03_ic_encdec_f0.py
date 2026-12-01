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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Vocabulary & Constants
# ---------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_S = 3   # start of support input
SEP_O = 4   # separator before support output
SEP_Q = 5   # start of query input
SPACE_ID = 6
CHAR_OFFSET = 7  # 'a'..'z' -> 7..32
VOCAB_SIZE = 33

MAX_ENC_LEN = 1536
MAX_DEC_LEN = 26
MAX_EX_IDX = 16
MAX_WORD_POS = 15


def encode_chars(s: str) -> list[int]:
    out = []
    for ch in s:
        if ch == " ":
            out.append(SPACE_ID)
        else:
            o = ord(ch) - 97
            if 0 <= o < 26:
                out.append(CHAR_OFFSET + o)
            else:
                out.append(SPACE_ID)
    return out


def decode_ids(ids: list[int]) -> str:
    chars = []
    for idx in ids:
        if idx == EOS_ID:
            break
        if idx >= CHAR_OFFSET:
            chars.append(chr(97 + idx - CHAR_OFFSET))
    return "".join(chars)


def _append_sentence(
    toks: list[int],
    roles: list[int],
    exs: list[int],
    wpos: list[int],
    sentence: str,
    role_id: int,
    ex_id: int,
    mark_last_word_role: int | None = None,
) -> None:
    words = sentence.split(" ")
    n_w = len(words)
    for wi_idx, w in enumerate(words):
        if wi_idx > 0:
            toks.append(SPACE_ID)
            roles.append(role_id)
            exs.append(ex_id)
            wpos.append(min(wi_idx, MAX_WORD_POS))
        r = mark_last_word_role if (mark_last_word_role is not None and wi_idx == n_w - 1) else role_id
        wp = min(wi_idx, MAX_WORD_POS)
        for ch in w:
            o = ord(ch) - 97
            toks.append((CHAR_OFFSET + o) if 0 <= o < 26 else SPACE_ID)
            roles.append(r)
            exs.append(ex_id)
            wpos.append(wp)


def build_episode_tokens(
    support_pairs: list[tuple[str, str]],
    query_input: str,
) -> tuple[list[int], list[int], list[int], list[int]]:
    toks: list[int] = []
    roles: list[int] = []
    exs: list[int] = []
    wpos: list[int] = []

    for ex_i, (sin, sout) in enumerate(support_pairs, start=1):
        ex_clamped = min(ex_i, MAX_EX_IDX)
        # Check rough budget before adding so query is never truncated
        est_len = len(sin) + len(sout) + 2
        if len(toks) + est_len + len(query_input) + 4 > MAX_ENC_LEN:
            break
        toks.append(SEP_S)
        roles.append(0)
        exs.append(ex_clamped)
        wpos.append(0)
        _append_sentence(toks, roles, exs, wpos, sin, role_id=1, ex_id=ex_clamped)

        toks.append(SEP_O)
        roles.append(0)
        exs.append(ex_clamped)
        wpos.append(0)
        _append_sentence(toks, roles, exs, wpos, sout, role_id=2, ex_id=ex_clamped)

    toks.append(SEP_Q)
    roles.append(0)
    exs.append(0)
    wpos.append(0)
    _append_sentence(
        toks,
        roles,
        exs,
        wpos,
        query_input,
        role_id=3,
        ex_id=0,
        mark_last_word_role=4,
    )
    if len(toks) > MAX_ENC_LEN:
        toks = toks[-MAX_ENC_LEN:]
        roles = roles[-MAX_ENC_LEN:]
        exs = exs[-MAX_ENC_LEN:]
        wpos = wpos[-MAX_ENC_LEN:]
    return toks, roles, exs, wpos


def build_target_tokens(target_word: str) -> list[int]:
    ids = [BOS_ID] + encode_chars(target_word)[: MAX_DEC_LEN - 2] + [EOS_ID]
    return ids


# ---------------------------------------------------------------------------
# Dataset & Collate
# ---------------------------------------------------------------------------
class CipherEpisodeDataset(Dataset):
    def __init__(
        self,
        task_ids: list[str],
        task_groups: dict[str, list[tuple[int, str, str]]],
        steps_per_epoch: int,
        seed: int = 42,
    ) -> None:
        self.task_ids = task_ids
        self.task_groups = task_groups
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int):
        rng = random.Random(self.base_seed + idx * 1000003 + os.getpid())
        tid = self.task_ids[rng.randrange(len(self.task_ids))]
        rows = self.task_groups[tid]  # sorted by row_idx 0..12

        if rng.random() < 0.55:
            # Query-row episode (row_idx 8..12)
            q_row = rows[rng.randrange(8, len(rows))]
            q_in = q_row[1]
            target_word = q_row[2].split(" ")[-1]
            if rng.random() < 0.75:
                sup_pool = rows[:8]
                k = 6
            else:
                sup_pool = [r for r in rows if r[0] != q_row[0]]
                k = rng.randint(7, min(10, len(sup_pool)))
            chosen = rng.sample(sup_pool, k)
            sup_pairs = [(r[1], r[2]) for r in chosen]
        else:
            # Support-prefix auxiliary episode (teaches causal left-to-right state across all positions!)
            long_rows = rows[:8]
            q_idx = rng.randrange(len(long_rows))
            q_row = long_rows[q_idx]
            iw = q_row[1].split(" ")
            ow = q_row[2].split(" ")
            cut = rng.randint(0, len(iw) - 1)
            q_in = " ".join(iw[: cut + 1])
            target_word = ow[cut]
            other = [r for i, r in enumerate(long_rows) if i != q_idx]
            k = 6 if rng.random() < 0.8 else 7
            chosen = rng.sample(other, k)
            sup_pairs = [(r[1], r[2]) for r in chosen]

        toks, roles, exs, wpos = build_episode_tokens(sup_pairs, q_in)
        tgt = build_target_tokens(target_word)
        return toks, roles, exs, wpos, tgt


def collate_train(batch):
    B = len(batch)
    max_s = max(len(x[0]) for x in batch)
    max_t = max(len(x[4]) for x in batch)

    src_tok = torch.zeros((B, max_s), dtype=torch.long)
    src_role = torch.zeros((B, max_s), dtype=torch.long)
    src_ex = torch.zeros((B, max_s), dtype=torch.long)
    src_wpos = torch.zeros((B, max_s), dtype=torch.long)
    src_pad = torch.ones((B, max_s), dtype=torch.bool)
    tgt = torch.zeros((B, max_t), dtype=torch.long)

    for i, (t, r, e, w, y) in enumerate(batch):
        ls = len(t)
        lt = len(y)
        src_tok[i, :ls] = torch.tensor(t, dtype=torch.long)
        src_role[i, :ls] = torch.tensor(r, dtype=torch.long)
        src_ex[i, :ls] = torch.tensor(e, dtype=torch.long)
        src_wpos[i, :ls] = torch.tensor(w, dtype=torch.long)
        src_pad[i, :ls] = False
        tgt[i, :lt] = torch.tensor(y, dtype=torch.long)

    return src_tok, src_role, src_ex, src_wpos, src_pad, tgt


def collate_eval(items: list[tuple[list[int], list[int], list[int], list[int]]]):
    B = len(items)
    max_s = max(len(x[0]) for x in items)
    src_tok = torch.zeros((B, max_s), dtype=torch.long)
    src_role = torch.zeros((B, max_s), dtype=torch.long)
    src_ex = torch.zeros((B, max_s), dtype=torch.long)
    src_wpos = torch.zeros((B, max_s), dtype=torch.long)
    src_pad = torch.ones((B, max_s), dtype=torch.bool)
    for i, (t, r, e, w) in enumerate(items):
        ls = len(t)
        src_tok[i, :ls] = torch.tensor(t, dtype=torch.long)
        src_role[i, :ls] = torch.tensor(r, dtype=torch.long)
        src_ex[i, :ls] = torch.tensor(e, dtype=torch.long)
        src_wpos[i, :ls] = torch.tensor(w, dtype=torch.long)
        src_pad[i, :ls] = False
    return src_tok, src_role, src_ex, src_wpos, src_pad


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class InContextCipherTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 512,
        n_heads: int = 8,
        enc_layers: int = 8,
        dec_layers: int = 4,
        d_ff: int = 2048,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(MAX_ENC_LEN, d_model)
        self.role_emb = nn.Embedding(5, d_model)
        self.ex_emb = nn.Embedding(MAX_EX_IDX + 1, d_model)
        self.wpos_emb = nn.Embedding(MAX_WORD_POS + 1, d_model)

        self.dec_tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.dec_pos_emb = nn.Embedding(MAX_DEC_LEN, d_model)

        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.enc_norm = nn.LayerNorm(d_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)

    def encode(
        self,
        src_tok: torch.Tensor,
        src_role: torch.Tensor,
        src_ex: torch.Tensor,
        src_wpos: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, S = src_tok.shape
        pos = torch.arange(S, device=src_tok.device).unsqueeze(0).expand(B, S)
        x = (
            self.tok_emb(src_tok) * math.sqrt(self.d_model)
            + self.pos_emb(pos)
            + self.role_emb(src_role)
            + self.ex_emb(src_ex)
            + self.wpos_emb(src_wpos)
        )
        x = self.drop(x)
        mem = self.encoder(x, src_key_padding_mask=src_pad_mask)
        return self.enc_norm(mem)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T = tgt_in.shape
        pos = torch.arange(T, device=tgt_in.device).unsqueeze(0).expand(B, T)
        y = self.dec_tok_emb(tgt_in) * math.sqrt(self.d_model) + self.dec_pos_emb(pos)
        y = self.drop(y)
        causal_mask = torch.triu(
            torch.ones((T, T), device=tgt_in.device, dtype=torch.bool), diagonal=1
        )
        tgt_pad_mask = tgt_in == PAD_ID
        out = self.decoder(
            y,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.out_proj(self.dec_norm(out))

    def forward(
        self,
        src_tok: torch.Tensor,
        src_role: torch.Tensor,
        src_ex: torch.Tensor,
        src_wpos: torch.Tensor,
        src_pad_mask: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        mem = self.encode(src_tok, src_role, src_ex, src_wpos, src_pad_mask)
        return self.decode(tgt_in, mem, src_pad_mask)


# ---------------------------------------------------------------------------
# Batched Beam Search (with optional 2x support-order TTA)
# ---------------------------------------------------------------------------
@torch.no_grad()
def beam_decode_batch(
    base_model: InContextCipherTransformer,
    enc_batches_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    beam_width: int = 4,
    max_steps: int = 23,
    use_amp: bool = True,
) -> list[tuple[str, str]]:
    """enc_batches_list holds 1 (no TTA) or 2 (2x TTA) aligned batches for the same B queries."""
    n_tta = len(enc_batches_list)
    mems = []
    masks = []
    for st, sr, se, sw, sp in enc_batches_list:
        st, sr, se, sw, sp = st.to(device), sr.to(device), se.to(device), sw.to(device), sp.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            mem = base_model.encode(st, sr, se, sw, sp)
        B, S, D = mem.shape
        mems.append(mem.unsqueeze(1).expand(B, beam_width, S, D).reshape(B * beam_width, S, D))
        masks.append(sp.unsqueeze(1).expand(B, beam_width, S).reshape(B * beam_width, S))

    B = enc_batches_list[0][0].shape[0]
    seqs = torch.full((B, beam_width, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((B, beam_width), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((B, beam_width), dtype=torch.bool, device=device)

    for _ in range(max_steps):
        if finished.all():
            break
        flat_seqs = seqs.reshape(B * beam_width, -1)
        avg_logp = None
        for mem_b, mask_b in zip(mems, masks):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = base_model.decode(flat_seqs, mem_b, mask_b)[:, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            avg_logp = lp if avg_logp is None else (avg_logp + lp)
        avg_logp = (avg_logp / n_tta).reshape(B, beam_width, VOCAB_SIZE)

        # Mask out PAD/BOS/SEP tokens during generation unless already finished
        avg_logp[:, :, PAD_ID] = -1e9
        avg_logp[:, :, BOS_ID] = -1e9
        avg_logp[:, :, SEP_S] = -1e9
        avg_logp[:, :, SEP_O] = -1e9
        avg_logp[:, :, SEP_Q] = -1e9
        avg_logp[:, :, SPACE_ID] = -1e9

        if finished.any():
            fin_mask = finished.unsqueeze(-1).expand_as(avg_logp)
            fin_lp = torch.full_like(avg_logp, -1e9)
            fin_lp[:, :, PAD_ID] = 0.0
            avg_logp = torch.where(fin_mask, fin_lp, avg_logp)

        cand_scores = scores.unsqueeze(-1) + avg_logp  # (B, K, V)
        flat_cand = cand_scores.reshape(B, beam_width * VOCAB_SIZE)
        top_scores, top_idx = torch.topk(flat_cand, beam_width, dim=-1)

        beam_idx = top_idx // VOCAB_SIZE
        tok_idx = top_idx % VOCAB_SIZE

        prev_seqs = seqs.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, seqs.shape[-1]))
        seqs = torch.cat([prev_seqs, tok_idx.unsqueeze(-1)], dim=-1)
        prev_fin = finished.gather(1, beam_idx)
        finished = prev_fin | (tok_idx == EOS_ID) | (tok_idx == PAD_ID)
        scores = top_scores

    seqs_cpu = seqs.cpu().tolist()
    results: list[tuple[str, str]] = []
    for b in range(B):
        cands = []
        for k in range(beam_width):
            s = decode_ids(seqs_cpu[b][k][1:])
            if s and s not in cands:
                cands.append(s)
        if not cands:
            cands = ["a"]
        p1 = cands[0]
        p2 = cands[1] if len(cands) > 1 else p1
        results.append((p1, p2))
    return results


def accuracy_at_k(targets: list[str], preds: list[tuple[str, str]]) -> dict[str, float | int]:
    n = len(targets)
    c1 = sum(1 for t, (a, _) in zip(targets, preds) if a and a == t)
    c2 = sum(1 for t, (a, b) in zip(targets, preds) if (a and a == t) or (b and b == t))
    return {"n": n, "hits_at_1": c1, "hits_at_2": c2, "acc_at_1": c1 / max(1, n), "acc_at_2": c2 / max(1, n)}


def predict_episode_list(
    base_model: InContextCipherTransformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    batch_size: int = 64,
    beam_width: int = 4,
    tta_variants: int = 2,
    use_amp: bool = True,
) -> list[tuple[str, str]]:
    base_model.eval()
    all_preds: list[tuple[str, str]] = []
    for start in range(0, len(episodes), batch_size):
        chunk = episodes[start : start + batch_size]
        enc_batches = []
        items_0 = [build_episode_tokens(sup, q) for sup, q in chunk]
        enc_batches.append(collate_eval(items_0))
        if tta_variants >= 2:
            items_1 = [build_episode_tokens(list(reversed(sup)), q) for sup, q in chunk]
            enc_batches.append(collate_eval(items_1))
        preds = beam_decode_batch(
            base_model,
            enc_batches,
            device=device,
            beam_width=beam_width,
            use_amp=use_amp,
        )
        all_preds.extend(preds)
    return all_preds


# ---------------------------------------------------------------------------
# Path Discovery
# ---------------------------------------------------------------------------
def locate_files(local_mode: bool) -> dict[str, Path]:
    if local_mode:
        proj = Path(__file__).resolve().parent.parent.parent
        return {
            "train": proj / "task-3-datavidia-11-0" / "train.csv",
            "test": proj / "task-3-datavidia-11-0" / "test.csv",
            "sub": proj / "task-3-datavidia-11-0" / "sample_submission.csv",
            "folds": proj / "artifacts" / "evidence" / "folds_task_strat5_seed42.csv",
            "out_dir": proj / "artifacts" / "scratch",
        }
    root = Path("/kaggle/input")
    found: dict[str, Path] = {}
    for p in root.rglob("*.csv"):
        if p.name in ("train.csv", "test.csv", "sample_submission.csv", "folds_task_strat5_seed42.csv"):
            key = {"train.csv": "train", "test.csv": "test", "sample_submission.csv": "sub", "folds_task_strat5_seed42.csv": "folds"}[p.name]
            found[key] = p
    assert len(found) == 4, f"Missing input CSVs in /kaggle/input: found={found}"
    found["out_dir"] = Path("/kaggle/working")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run tiny local CPU smoke test and exit.")
    parser.add_argument("--max-steps", type=int, default=36000)
    parser.add_argument("--max-hours", type=float, default=3.1)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    t_global = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    paths = locate_files(local_mode=args.smoke)
    out_dir = paths["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...", flush=True)
    train = pd.read_csv(paths["train"], keep_default_na=False)
    test = pd.read_csv(paths["test"], keep_default_na=False)
    sample_sub = pd.read_csv(paths["sub"], keep_default_na=False)
    folds_df = pd.read_csv(paths["folds"])
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)

    if args.smoke:
        # Subsample 200 tasks for ultra-fast local CPU verification
        sub_tids = folds_df["task_id"].iloc[:200].tolist()
        train = train[train["task_id"].isin(sub_tids)].copy()
        folds_df = folds_df[folds_df["task_id"].isin(sub_tids)].copy()
        args.max_steps = 3
        args.eval_every = 2
        args.batch_size = 8
    else:
        assert len(train) == 397800, f"Unexpected train len: {len(train)}"
        assert len(folds_df) == 30600, f"Unexpected folds len: {len(folds_df)}"

    task_groups: dict[str, list[tuple[int, str, str]]] = {}
    for tid, ridx, inp, out in zip(train["task_id"], train["row_idx"], train["input"], train["output"]):
        task_groups.setdefault(tid, []).append((int(ridx), inp, out))
    for tid in task_groups:
        task_groups[tid].sort(key=lambda x: x[0])

    train_tids = sorted(folds_df.loc[folds_df["fold"] != 0, "task_id"].tolist())
    val_tids = sorted(folds_df.loc[folds_df["fold"] == 0, "task_id"].tolist())
    print(f"Fold 0 split: train_tasks={len(train_tids)}, val_tasks={len(val_tids)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}, GPUs: {torch.cuda.device_count()}, AMP: {use_amp}", flush=True)
    if device.type == "cuda":
        for gi in range(torch.cuda.device_count()):
            print(f"  GPU {gi}: {torch.cuda.get_device_name(gi)}", flush=True)

    model = InContextCipherTransformer(
        d_model=128 if args.smoke else 512,
        n_heads=4 if args.smoke else 8,
        enc_layers=2 if args.smoke else 8,
        dec_layers=2 if args.smoke else 4,
        d_ff=256 if args.smoke else 2048,
        dropout=0.05,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}", flush=True)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    base_model = model.module if hasattr(model, "module") else model

    total_samples = args.max_steps * args.batch_size
    ds = CipherEpisodeDataset(train_tids, task_groups, steps_per_epoch=total_samples, seed=42)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0 if args.smoke else 4,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_train,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    warmup_steps = min(1000, max(1, args.max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.max_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Pre-build Fold 0 val episodes (first 1,000 tasks for periodic eval; all 6,120 for final OOF)
    val_episodes_all = []
    val_targets_all = []
    for tid in val_tids:
        rows = task_groups[tid]
        sup = [(r[1], r[2]) for r in rows[:6]]
        for r in rows[8:]:
            val_episodes_all.append((sup, r[1]))
            val_targets_all.append(r[2].split(" ")[-1])

    val_check_n = min(len(val_episodes_all), 20 if args.smoke else 5000)
    val_episodes_fast = val_episodes_all[:val_check_n]
    val_targets_fast = val_targets_all[:val_check_n]

    best_acc2 = -1.0
    best_step = 0
    best_ckpt = out_dir / "model_r03_20261130_ic_encdec_f0.pt"
    running_loss = 0.0
    t_train = time.time()
    max_train_sec = args.max_hours * 3600.0

    model.train()
    for step, (st, sr, se, sw, sp, tgt) in enumerate(loader, start=1):
        st = st.to(device, non_blocking=True)
        sr = sr.to(device, non_blocking=True)
        se = se.to(device, non_blocking=True)
        sw = sw.to(device, non_blocking=True)
        sp = sp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        tgt_in = tgt[:, :-1]
        tgt_y = tgt[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(st, sr, se, sw, sp, tgt_in)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                tgt_y.reshape(-1),
                ignore_index=PAD_ID,
                label_smoothing=0.02,
            )

        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += float(loss.item())

        if step == 1 or step % 250 == 0:
            denom = 1 if step == 1 else 250
            avg_l = running_loss / denom if step > 1 else running_loss
            if step > 1:
                running_loss = 0.0
            print(
                f"Step {step}/{args.max_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps or (time.time() - t_train) >= max_train_sec:
            preds_fast = predict_episode_list(
                base_model,
                val_episodes_fast,
                device=device,
                batch_size=args.batch_size,
                beam_width=2,
                tta_variants=1,
                use_amp=use_amp,
            )
            m_fast = accuracy_at_k(val_targets_fast, preds_fast)
            print(
                f"  [VAL @ step {step}] n={m_fast['n']} Acc@1={m_fast['acc_at_1']:.5f} Acc@2={m_fast['acc_at_2']:.5f}",
                flush=True,
            )
            if m_fast["acc_at_2"] > best_acc2:
                best_acc2 = float(m_fast["acc_at_2"])
                best_step = step
                torch.save({"step": step, "val_acc2_fast": best_acc2, "model_state_dict": base_model.state_dict()}, best_ckpt)
                print(f"  -> Saved new best checkpoint ({best_acc2:.5f})", flush=True)
            model.train()

            if (time.time() - t_train) >= max_train_sec:
                print(f"Reached max_hours={args.max_hours}h at step {step}; moving to final eval & test inference.", flush=True)
                break

    if args.smoke:
        print("Smoke test passed cleanly! Exiting before full OOF/test.", flush=True)
        return

    # ------------------------------------------------------------------
    # Load Best Checkpoint -> Full Fold 0 OOF + TR* Diag + Test Inference
    # ------------------------------------------------------------------
    ckpt = torch.load(best_ckpt, map_location=device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nLoaded best checkpoint from step {ckpt['step']} (fast val Acc@2={ckpt['val_acc2_fast']:.5f})", flush=True)

    # 1. Full Fold 0 T*-style OOF (30,600 queries, width-4 beam, 2x TTA)
    t_eval = time.time()
    oof_preds = predict_episode_list(
        base_model,
        val_episodes_all,
        device=device,
        batch_size=64,
        beam_width=4,
        tta_variants=2,
        use_amp=use_amp,
    )
    m_oof = accuracy_at_k(val_targets_all, oof_preds)
    oof_arr = np.array(oof_preds, dtype="<U64")
    np.save(out_dir / "oof_r03_20261130_ic_encdec_f0.npy", oof_arr)
    print(f"[FINAL FOLD 0 T*-style OOF] ({time.time()-t_eval:.1f}s) Acc@1={m_oof['acc_at_1']:.5f} Acc@2={m_oof['acc_at_2']:.5f}", flush=True)

    # 2. Fold 0 TR*-style diagnostic (same deterministic 1,000 Fold 0 tasks)
    f0_df = folds_df[folds_df["fold"] == 0].sort_values(["is_in_test_tr", "task_id"], ascending=[False, True])
    tr_diag_tids = sorted(f0_df["task_id"].iloc[:1000].tolist())
    tr_episodes = []
    tr_targets = []
    for tid in tr_diag_tids:
        rows = task_groups[tid]
        # 10 supports fit cleanly inside MAX_ENC_LEN=1536; TTA reverses order
        sup = [(r[1], r[2]) for r in rows[:10]]
        tr_episodes.append((sup, rows[12][1]))
        tr_targets.append(rows[12][2].split(" ")[-1])
    tr_preds = predict_episode_list(
        base_model, tr_episodes, device=device, batch_size=64, beam_width=4, tta_variants=2, use_amp=use_amp
    )
    m_tr = accuracy_at_k(tr_targets, tr_preds)
    print(f"[FINAL FOLD 0 TR*-style DIAG] Acc@1={m_tr['acc_at_1']:.5f} Acc@2={m_tr['acc_at_2']:.5f}", flush=True)

    # 3. Full Test Inference (4,700 queries)
    test_sup_map = {
        tid: list(zip(g["input"], g["output"]))
        for tid, g in test[test["role"] == "support"].groupby("task_id", sort=False)
    }
    test_q = test[test["role"] == "query"].copy()
    test_episodes = []
    for tid, q_in in zip(test_q["task_id"], test_q["input"]):
        if tid.startswith("TR"):
            sup = [(r[1], r[2]) for r in task_groups[tid][:10]]
        else:
            sup = test_sup_map[tid]
        test_episodes.append((sup, q_in))

    test_preds = predict_episode_list(
        base_model, test_episodes, device=device, batch_size=64, beam_width=4, tta_variants=2, use_amp=use_amp
    )
    rid_to_pred = dict(zip(test_q["row_id"], test_preds))
    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = [rid_to_pred[rid][0] for rid in sub_out["row_id"]]
    sub_out["pred_2"] = [rid_to_pred[rid][1] for rid in sub_out["row_id"]]
    sub_out.to_csv(out_dir / "sub_03_r03_20261130_ic_encdec_f0.csv", index=False)

    test_arr = np.array(list(zip(sub_out["pred_1"], sub_out["pred_2"])), dtype="<U64")
    np.save(out_dir / "test_r03_20261130_ic_encdec_f0.npy", test_arr)

    metrics = {
        "run_id": "r03_20261130_ic_encdec_f0",
        "fold": 0,
        "best_step": best_step,
        "val_acc2_fast": best_acc2,
        "T_style_fold0": m_oof,
        "TR_style_fold0_diag": m_tr,
        "n_params": n_params,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    (out_dir / "metrics_r03_20261130_ic_encdec_f0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved all outputs to {out_dir}. Total elapsed: {metrics['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
