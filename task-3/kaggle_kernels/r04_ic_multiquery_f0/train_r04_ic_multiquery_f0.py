from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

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
SEP_A = 6   # start of target answer word
SPACE_ID = 7
CHAR_OFFSET = 8  # 'a'..'z' -> 8..33
VOCAB_SIZE = 34

MAX_ENC_LEN = 1280
MAX_DEC_LEN = 96
MAX_EX_IDX = 14
MAX_WORD_POS = 15
Q_PER_TASK = 8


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
) -> int:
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
    return n_w


def build_support_tokens(support_pairs: list[tuple[str, str]]) -> tuple[list[int], list[int], list[int], list[int]]:
    toks: list[int] = []
    roles: list[int] = []
    exs: list[int] = []
    wpos: list[int] = []
    for ex_i, (sin, sout) in enumerate(support_pairs, start=1):
        ex_c = min(ex_i, MAX_EX_IDX)
        if len(toks) + len(sin) + len(sout) + 2 > MAX_ENC_LEN:
            break
        toks.append(SEP_S)
        roles.append(0)
        exs.append(ex_c)
        wpos.append(0)
        _append_sentence(toks, roles, exs, wpos, sin, role_id=1, ex_id=ex_c)

        toks.append(SEP_O)
        roles.append(0)
        exs.append(ex_c)
        wpos.append(0)
        _append_sentence(toks, roles, exs, wpos, sout, role_id=2, ex_id=ex_c)
    if len(toks) > MAX_ENC_LEN:
        toks = toks[:MAX_ENC_LEN]
        roles = roles[:MAX_ENC_LEN]
        exs = exs[:MAX_ENC_LEN]
        wpos = wpos[:MAX_ENC_LEN]
    return toks, roles, exs, wpos


def build_query_prompt(query_input: str) -> tuple[list[int], list[int], list[int], int]:
    """Builds [BOS, SEP_Q, ...q_in..., SEP_A] and returns (toks, roles, wpos, last_word_pos)."""
    toks = [BOS_ID, SEP_Q]
    roles = [0, 0]
    wpos = [0, 0]
    dummy_ex: list[int] = [0, 0]
    n_w = _append_sentence(
        toks,
        roles,
        dummy_ex,
        wpos,
        query_input,
        role_id=1,
        ex_id=0,
        mark_last_word_role=2,
    )
    last_wp = min(max(0, n_w - 1), MAX_WORD_POS)
    toks.append(SEP_A)
    roles.append(0)
    wpos.append(last_wp)
    return toks, roles, wpos, last_wp


def build_query_train_seq(query_input: str, target_word: str) -> tuple[list[int], list[int], list[int], list[int]]:
    toks, roles, wpos, last_wp = build_query_prompt(query_input)
    prompt_len = len(toks)
    for ch in target_word:
        o = ord(ch) - 97
        toks.append((CHAR_OFFSET + o) if 0 <= o < 26 else SPACE_ID)
        roles.append(3)
        wpos.append(last_wp)
    toks.append(EOS_ID)
    roles.append(0)
    wpos.append(last_wp)

    if len(toks) > MAX_DEC_LEN:
        toks = toks[:MAX_DEC_LEN]
        roles = roles[:MAX_DEC_LEN]
        wpos = wpos[:MAX_DEC_LEN]

    # Target labels aligned to tgt_in = toks[:-1] -> tgt_y = toks[1:]
    # Mask out prompt predictions (everything before target tokens; SEP_A predicts first target char!)
    tgt_y = list(toks[1:])
    for i in range(max(0, prompt_len - 2)):
        tgt_y[i] = -100
    # Wait: toks[prompt_len - 1] is SEP_A, so in tgt_y = toks[1:], index (prompt_len - 2) is SEP_A itself!
    # The prediction AT SEP_A (index prompt_len - 1 in tgt_in) is tgt_y[prompt_len - 1] = first char of target_word!
    tgt_y[prompt_len - 2] = -100
    return toks[:-1], roles[:-1], wpos[:-1], tgt_y


# ---------------------------------------------------------------------------
# Multi-Query Dataset (Shared Support -> Q=8 Parallel Queries)
# ---------------------------------------------------------------------------
class CipherMultiQueryDataset(Dataset):
    def __init__(
        self,
        task_ids: list[str],
        task_groups: dict[str, list[tuple[int, str, str]]],
        steps_per_epoch: int,
        seed: int = 101,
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
        rows = self.task_groups[tid]  # 13 rows sorted by row_idx

        if rng.random() < 0.75:
            # T*-style: 6 supports from rows[:8], 8 queries = rows[8:13] + 3 prefix-truncated held-out long rows
            sup_indices = rng.sample(range(8), 6)
            sup_set = set(sup_indices)
            held_out = [i for i in range(8) if i not in sup_set]
            sup_pairs = [(rows[i][1], rows[i][2]) for i in sup_indices]
            queries: list[tuple[str, str]] = [
                (rows[i][1], rows[i][2].split(" ")[-1]) for i in range(8, 13)
            ]
            # 2 held-out long rows + 1 repeat of a held-out row at different word cut
            for i in [held_out[0], held_out[1], held_out[rng.randrange(2)]]:
                iw = rows[i][1].split(" ")
                ow = rows[i][2].split(" ")
                cut = rng.randint(0, len(iw) - 1)
                queries.append((" ".join(iw[: cut + 1]), ow[cut]))
        else:
            # TR*-style: 8..10 supports from rows[:12], 8 queries from held-out rows / prefix cuts
            k = rng.randint(8, 10)
            sup_indices = rng.sample(range(12), k)
            sup_set = set(sup_indices)
            held_out = [i for i in range(13) if i not in sup_set]
            sup_pairs = [(rows[i][1], rows[i][2]) for i in sup_indices]
            queries = []
            for i in held_out:
                if i >= 8:
                    queries.append((rows[i][1], rows[i][2].split(" ")[-1]))
                else:
                    iw = rows[i][1].split(" ")
                    ow = rows[i][2].split(" ")
                    cut = rng.randint(0, len(iw) - 1)
                    queries.append((" ".join(iw[: cut + 1]), ow[cut]))
            while len(queries) < Q_PER_TASK:
                i = rng.choice(held_out)
                iw = rows[i][1].split(" ")
                ow = rows[i][2].split(" ")
                cut = rng.randint(0, len(iw) - 1)
                queries.append((" ".join(iw[: cut + 1]), ow[cut]))
            queries = queries[:Q_PER_TASK]

        st, sr, se, sw = build_support_tokens(sup_pairs)
        q_seqs = [build_query_train_seq(qin, qout) for qin, qout in queries]
        return st, sr, se, sw, q_seqs


def collate_multiquery_train(batch):
    B = len(batch)
    Q = len(batch[0][4])
    max_s = max(len(x[0]) for x in batch)
    max_t = max(len(q[0]) for x in batch for q in x[4])

    src_tok = torch.zeros((B, max_s), dtype=torch.long)
    src_role = torch.zeros((B, max_s), dtype=torch.long)
    src_ex = torch.zeros((B, max_s), dtype=torch.long)
    src_wpos = torch.zeros((B, max_s), dtype=torch.long)
    src_pad = torch.ones((B, max_s), dtype=torch.bool)

    tgt_in = torch.zeros((B, Q, max_t), dtype=torch.long)
    tgt_role = torch.zeros((B, Q, max_t), dtype=torch.long)
    tgt_wpos = torch.zeros((B, Q, max_t), dtype=torch.long)
    tgt_y = torch.full((B, Q, max_t), -100, dtype=torch.long)

    for i, (st, sr, se, sw, q_seqs) in enumerate(batch):
        ls = len(st)
        src_tok[i, :ls] = torch.tensor(st, dtype=torch.long)
        src_role[i, :ls] = torch.tensor(sr, dtype=torch.long)
        src_ex[i, :ls] = torch.tensor(se, dtype=torch.long)
        src_wpos[i, :ls] = torch.tensor(sw, dtype=torch.long)
        src_pad[i, :ls] = False
        for qi, (ti, tr, tw, ty) in enumerate(q_seqs):
            lt = len(ti)
            tgt_in[i, qi, :lt] = torch.tensor(ti, dtype=torch.long)
            tgt_role[i, qi, :lt] = torch.tensor(tr, dtype=torch.long)
            tgt_wpos[i, qi, :lt] = torch.tensor(tw, dtype=torch.long)
            tgt_y[i, qi, :lt] = torch.tensor(ty, dtype=torch.long)

    return src_tok, src_role, src_ex, src_wpos, src_pad, tgt_in, tgt_role, tgt_wpos, tgt_y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MultiQueryCipherTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 384,
        n_heads: int = 6,
        enc_layers: int = 6,
        dec_layers: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(MAX_ENC_LEN, d_model)
        self.role_emb = nn.Embedding(4, d_model)
        self.ex_emb = nn.Embedding(MAX_EX_IDX + 1, d_model)
        self.wpos_emb = nn.Embedding(MAX_WORD_POS + 1, d_model)

        self.dec_tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.dec_pos_emb = nn.Embedding(MAX_DEC_LEN, d_model)
        self.dec_role_emb = nn.Embedding(4, d_model)
        self.dec_wpos_emb = nn.Embedding(MAX_WORD_POS + 1, d_model)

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
        tgt_role: torch.Tensor,
        tgt_wpos: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
        use_pad_mask: bool = True,
    ) -> torch.Tensor:
        BQ, T = tgt_in.shape
        pos = torch.arange(T, device=tgt_in.device).unsqueeze(0).expand(BQ, T)
        y = (
            self.dec_tok_emb(tgt_in) * math.sqrt(self.d_model)
            + self.dec_pos_emb(pos)
            + self.dec_role_emb(tgt_role)
            + self.dec_wpos_emb(tgt_wpos)
        )
        y = self.drop(y)
        causal_mask = torch.triu(
            torch.ones((T, T), device=tgt_in.device, dtype=torch.bool), diagonal=1
        )
        tgt_pad = (tgt_in == PAD_ID) if use_pad_mask else None
        out = self.decoder(
            y,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad,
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
        tgt_role: torch.Tensor,
        tgt_wpos: torch.Tensor,
    ) -> torch.Tensor:
        B, S = src_tok.shape
        _, Q, T = tgt_in.shape
        mem = self.encode(src_tok, src_role, src_ex, src_wpos, src_pad_mask)
        mem_exp = mem.unsqueeze(1).expand(B, Q, S, self.d_model).reshape(B * Q, S, self.d_model)
        mask_exp = src_pad_mask.unsqueeze(1).expand(B, Q, S).reshape(B * Q, S)
        logits = self.decode(
            tgt_in.reshape(B * Q, T),
            tgt_role.reshape(B * Q, T),
            tgt_wpos.reshape(B * Q, T),
            mem_exp,
            mask_exp,
            use_pad_mask=True,
        )
        return logits.reshape(B, Q, T, VOCAB_SIZE)


# ---------------------------------------------------------------------------
# Exact-Prompt-Length Batched Beam Search (Shared Task Support + TTA)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_grouped_episodes(
    base_model: MultiQueryCipherTransformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    batch_size: int = 64,
    beam_width: int = 4,
    tta_variants: int = 2,
    use_amp: bool = True,
) -> list[tuple[str, str]]:
    """
    Encodes unique support contexts efficiently (or per-group) and groups queries by exact prompt length
    so prompts have zero PAD tokens (zero NaN risk in MultiheadAttention).
    """
    base_model.eval()
    # Deduplicate support encoding by id(sup) or tuple(sup) within episodes? Encode per batch grouped by prompt len!
    by_plen: dict[int, list[int]] = collections.defaultdict(list)
    prompts = []
    for idx, (_, q_in) in enumerate(episodes):
        pr = build_query_prompt(q_in)
        prompts.append(pr)
        by_plen[len(pr[0])].append(idx)

    out_preds: list[tuple[str, str]] = [("", "")] * len(episodes)

    for plen, idx_list in by_plen.items():
        for start in range(0, len(idx_list), batch_size):
            b_idxs = idx_list[start : start + batch_size]
            B = len(b_idxs)

            # Build support tensors for 1 or 2 TTA orderings
            mems = []
            masks = []
            for tta_i in range(tta_variants):
                sup_items = []
                for ei in b_idxs:
                    sup = episodes[ei][0]
                    if tta_i == 1:
                        sup = list(reversed(sup))
                    sup_items.append(build_support_tokens(sup))
                max_s = max(len(x[0]) for x in sup_items)
                st = torch.zeros((B, max_s), dtype=torch.long)
                sr = torch.zeros((B, max_s), dtype=torch.long)
                se = torch.zeros((B, max_s), dtype=torch.long)
                sw = torch.zeros((B, max_s), dtype=torch.long)
                sp = torch.ones((B, max_s), dtype=torch.bool)
                for j, (t, r, e, w) in enumerate(sup_items):
                    ls = len(t)
                    st[j, :ls] = torch.tensor(t, dtype=torch.long)
                    sr[j, :ls] = torch.tensor(r, dtype=torch.long)
                    se[j, :ls] = torch.tensor(e, dtype=torch.long)
                    sw[j, :ls] = torch.tensor(w, dtype=torch.long)
                    sp[j, :ls] = False
                st, sr, se, sw, sp = st.to(device), sr.to(device), se.to(device), sw.to(device), sp.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    mem = base_model.encode(st, sr, se, sw, sp)
                mems.append(mem.unsqueeze(1).expand(B, beam_width, max_s, mem.shape[-1]).reshape(B * beam_width, max_s, mem.shape[-1]))
                masks.append(sp.unsqueeze(1).expand(B, beam_width, max_s).reshape(B * beam_width, max_s))

            # Build exact-length prompt tensors (no PAD!)
            p_tok = torch.tensor([prompts[ei][0] for ei in b_idxs], dtype=torch.long, device=device)
            p_role = torch.tensor([prompts[ei][1] for ei in b_idxs], dtype=torch.long, device=device)
            p_wpos = torch.tensor([prompts[ei][2] for ei in b_idxs], dtype=torch.long, device=device)
            last_wps = torch.tensor([prompts[ei][3] for ei in b_idxs], dtype=torch.long, device=device)

            seqs = p_tok.unsqueeze(1).expand(B, beam_width, plen).clone()
            roles = p_role.unsqueeze(1).expand(B, beam_width, plen).clone()
            wposs = p_wpos.unsqueeze(1).expand(B, beam_width, plen).clone()

            scores = torch.full((B, beam_width), -1e9, dtype=torch.float32, device=device)
            scores[:, 0] = 0.0
            finished = torch.zeros((B, beam_width), dtype=torch.bool, device=device)

            max_gen = min(23, MAX_DEC_LEN - plen - 1)
            for _ in range(max_gen):
                if finished.all():
                    break
                flat_s = seqs.reshape(B * beam_width, -1)
                flat_r = roles.reshape(B * beam_width, -1)
                flat_w = wposs.reshape(B * beam_width, -1)
                avg_lp = None
                for mem_b, mask_b in zip(mems, masks):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = base_model.decode(flat_s, flat_r, flat_w, mem_b, mask_b, use_pad_mask=False)[:, -1, :].float()
                    lp = F.log_softmax(logits, dim=-1)
                    avg_lp = lp if avg_lp is None else (avg_lp + lp)
                avg_lp = (avg_lp / tta_variants).reshape(B, beam_width, VOCAB_SIZE)

                for bad_tok in (PAD_ID, BOS_ID, SEP_S, SEP_O, SEP_Q, SEP_A, SPACE_ID):
                    avg_lp[:, :, bad_tok] = -1e9

                if finished.any():
                    fin_mask = finished.unsqueeze(-1).expand_as(avg_lp)
                    fin_lp = torch.full_like(avg_lp, -1e9)
                    fin_lp[:, :, PAD_ID] = 0.0
                    avg_lp = torch.where(fin_mask, fin_lp, avg_lp)

                cand_scores = scores.unsqueeze(-1) + avg_lp
                top_scores, top_idx = torch.topk(cand_scores.reshape(B, beam_width * VOCAB_SIZE), beam_width, dim=-1)
                beam_idx = top_idx // VOCAB_SIZE
                tok_idx = top_idx % VOCAB_SIZE

                seqs = torch.cat([seqs.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, seqs.shape[-1])), tok_idx.unsqueeze(-1)], dim=-1)
                # Append role=3 (or 0 on EOS/PAD) and wpos=last_wps
                nxt_role = torch.where((tok_idx >= CHAR_OFFSET), torch.full_like(tok_idx, 3), torch.zeros_like(tok_idx))
                nxt_wpos = last_wps.unsqueeze(1).expand(B, beam_width)
                roles = torch.cat([roles.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, roles.shape[-1])), nxt_role.unsqueeze(-1)], dim=-1)
                wposs = torch.cat([wposs.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, wposs.shape[-1])), nxt_wpos.unsqueeze(-1)], dim=-1)

                prev_fin = finished.gather(1, beam_idx)
                finished = prev_fin | (tok_idx == EOS_ID) | (tok_idx == PAD_ID)
                scores = top_scores

            seqs_cpu = seqs[:, :, plen:].cpu().tolist()
            for j, ei in enumerate(b_idxs):
                cands = []
                for k in range(beam_width):
                    s = decode_ids(seqs_cpu[j][k])
                    if s and s not in cands:
                        cands.append(s)
                if not cands:
                    cands = ["a"]
                p1 = cands[0]
                p2 = cands[1] if len(cands) > 1 else p1
                out_preds[ei] = (p1, p2)

    return out_preds


def accuracy_at_k(targets: list[str], preds: list[tuple[str, str]]) -> dict[str, float | int]:
    n = len(targets)
    c1 = sum(1 for t, (a, _) in zip(targets, preds) if a and a == t)
    c2 = sum(1 for t, (a, b) in zip(targets, preds) if (a and a == t) or (b and b == t))
    return {"n": n, "hits_at_1": c1, "hits_at_2": c2, "acc_at_1": c1 / max(1, n), "acc_at_2": c2 / max(1, n)}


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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-steps", type=int, default=24000)
    parser.add_argument("--max-hours", type=float, default=3.2)
    parser.add_argument("--eval-every", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    t_global = time.time()
    torch.manual_seed(101)
    np.random.seed(101)
    random.seed(101)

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
        sub_tids = folds_df["task_id"].iloc[:200].tolist()
        train = train[train["task_id"].isin(sub_tids)].copy()
        folds_df = folds_df[folds_df["task_id"].isin(sub_tids)].copy()
        args.max_steps = 3
        args.eval_every = 2
        args.batch_size = 4
    else:
        assert len(train) == 397800
        assert len(folds_df) == 30600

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

    model = MultiQueryCipherTransformer(
        d_model=128 if args.smoke else 384,
        n_heads=4 if args.smoke else 6,
        enc_layers=2 if args.smoke else 6,
        dec_layers=2 if args.smoke else 6,
        d_ff=256 if args.smoke else 1536,
        dropout=0.05,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (batch_tasks={args.batch_size}, queries/step={args.batch_size * Q_PER_TASK})", flush=True)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    base_model = model.module if hasattr(model, "module") else model

    ds = CipherMultiQueryDataset(train_tids, task_groups, steps_per_epoch=args.max_steps * args.batch_size, seed=101)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0 if args.smoke else 4,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_multiquery_train,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    warmup_steps = min(800, max(1, args.max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.max_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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
    best_ckpt = out_dir / "model_r04_20261130_ic_multiquery_f0.pt"
    running_loss = 0.0
    t_train = time.time()
    max_train_sec = args.max_hours * 3600.0

    model.train()
    for step, (st, sr, se, sw, sp, ti, tr_r, tw, ty) in enumerate(loader, start=1):
        st = st.to(device, non_blocking=True)
        sr = sr.to(device, non_blocking=True)
        se = se.to(device, non_blocking=True)
        sw = sw.to(device, non_blocking=True)
        sp = sp.to(device, non_blocking=True)
        ti = ti.to(device, non_blocking=True)
        tr_r = tr_r.to(device, non_blocking=True)
        tw = tw.to(device, non_blocking=True)
        ty = ty.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(st, sr, se, sw, sp, ti, tr_r, tw)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                ty.reshape(-1),
                ignore_index=-100,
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

        if step == 1 or step % 200 == 0:
            denom = 1 if step == 1 else 200
            avg_l = running_loss / denom if step > 1 else running_loss
            if step > 1:
                running_loss = 0.0
            print(
                f"Step {step}/{args.max_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps or (time.time() - t_train) >= max_train_sec:
            preds_fast = predict_grouped_episodes(
                base_model,
                val_episodes_fast,
                device=device,
                batch_size=64,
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
        print("Sample decoded preds:", preds_fast[:4], flush=True)
        print("Smoke test passed cleanly! Exiting before full OOF/test.", flush=True)
        return

    ckpt = torch.load(best_ckpt, map_location=device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nLoaded best checkpoint from step {ckpt['step']} (fast val Acc@2={ckpt['val_acc2_fast']:.5f})", flush=True)

    t_eval = time.time()
    oof_preds = predict_grouped_episodes(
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
    np.save(out_dir / "oof_r04_20261130_ic_multiquery_f0.npy", oof_arr)
    print(f"[FINAL FOLD 0 T*-style OOF] ({time.time()-t_eval:.1f}s) Acc@1={m_oof['acc_at_1']:.5f} Acc@2={m_oof['acc_at_2']:.5f}", flush=True)

    f0_df = folds_df[folds_df["fold"] == 0].sort_values(["is_in_test_tr", "task_id"], ascending=[False, True])
    tr_diag_tids = sorted(f0_df["task_id"].iloc[:1000].tolist())
    tr_episodes = []
    tr_targets = []
    for tid in tr_diag_tids:
        rows = task_groups[tid]
        sup = [(r[1], r[2]) for r in rows[:9]]
        tr_episodes.append((sup, rows[12][1]))
        tr_targets.append(rows[12][2].split(" ")[-1])
    tr_preds = predict_grouped_episodes(
        base_model, tr_episodes, device=device, batch_size=64, beam_width=4, tta_variants=2, use_amp=use_amp
    )
    m_tr = accuracy_at_k(tr_targets, tr_preds)
    print(f"[FINAL FOLD 0 TR*-style DIAG] Acc@1={m_tr['acc_at_1']:.5f} Acc@2={m_tr['acc_at_2']:.5f}", flush=True)

    test_sup_map = {
        tid: list(zip(g["input"], g["output"]))
        for tid, g in test[test["role"] == "support"].groupby("task_id", sort=False)
    }
    test_q = test[test["role"] == "query"].copy()
    test_episodes = []
    for tid, q_in in zip(test_q["task_id"], test_q["input"]):
        if tid.startswith("TR"):
            sup = [(r[1], r[2]) for r in task_groups[tid][:9]]
        else:
            sup = test_sup_map[tid]
        test_episodes.append((sup, q_in))

    test_preds = predict_grouped_episodes(
        base_model, test_episodes, device=device, batch_size=64, beam_width=4, tta_variants=2, use_amp=use_amp
    )
    rid_to_pred = dict(zip(test_q["row_id"], test_preds))
    sub_out = sample_sub[["row_id"]].copy()
    sub_out["pred_1"] = [rid_to_pred[rid][0] for rid in sub_out["row_id"]]
    sub_out["pred_2"] = [rid_to_pred[rid][1] for rid in sub_out["row_id"]]
    sub_out.to_csv(out_dir / "sub_04_r04_20261130_ic_multiquery_f0.csv", index=False)

    test_arr = np.array(list(zip(sub_out["pred_1"], sub_out["pred_2"])), dtype="<U64")
    np.save(out_dir / "test_r04_20261130_ic_multiquery_f0.npy", test_arr)

    metrics = {
        "run_id": "r04_20261130_ic_multiquery_f0",
        "fold": 0,
        "best_step": best_step,
        "val_acc2_fast": best_acc2,
        "T_style_fold0": m_oof,
        "TR_style_fold0_diag": m_tr,
        "n_params": n_params,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    (out_dir / "metrics_r04_20261130_ic_multiquery_f0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved all outputs to {out_dir}. Total elapsed: {metrics['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
