from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

# ---------------------------------------------------------------------------
# Vocabulary & Structural Token Coordinates
# ---------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
ROW_ID = 3
ENDROW_ID = 4
EQ_ID = 5
MAX_WORDS = 12
W_BASE = 6                  # W0..W11 -> 6..17
CHAR_BASE = W_BASE + MAX_WORDS  # 18..43 ('a'..'z')
VOCAB_SIZE = CHAR_BASE + 26     # 44

MAX_CHAR_POS = 47
MAX_CUM_CHARS = 95
MAX_SEQ_LEN = 1408


def char_to_id(ch: str) -> int:
    o = ord(ch) - 97
    if 0 <= o < 26:
        return CHAR_BASE + o
    return CHAR_BASE


def id_to_char(tid: int) -> str:
    if CHAR_BASE <= tid < VOCAB_SIZE:
        return chr(97 + tid - CHAR_BASE)
    return ""


def encode_aligned_row(
    inp_sent: str,
    out_sent: str,
    word_weight: float,
    last_word_weight: float,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[float]]:
    """Encodes: <ROW> <W0> w0 <EQ> o0 ... <WL-1> wL-1 <EQ> oL-1 <ENDROW>."""
    iws = inp_sent.split(" ")
    ows = out_sent.split(" ")
    n_w = min(len(iws), len(ows), MAX_WORDS)

    toks = [ROW_ID]
    roles = [0]
    widxs = [0]
    cidxs = [0]
    cums = [0]
    wts = [0.0]

    cum = 0
    for k in range(n_w):
        wi = iws[k]
        wo = ows[k]
        wk_id = W_BASE + k
        cum_c = min(cum, MAX_CUM_CHARS)

        # <Wk>: unsupervised for k==0; supervised as stop-delimiter of o_{k-1} for k>0
        toks.append(wk_id)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wts.append(word_weight if k > 0 else 0.0)

        for j, ch in enumerate(wi):
            toks.append(char_to_id(ch))
            roles.append(1)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(min(cum + j, MAX_CUM_CHARS))
            wts.append(0.0)

        toks.append(EQ_ID)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wts.append(0.0)

        cur_w = last_word_weight if k == (n_w - 1) else word_weight
        for j, ch in enumerate(wo):
            toks.append(char_to_id(ch))
            roles.append(2)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(cum_c)
            wts.append(cur_w)

        cum += len(wi)

    toks.append(ENDROW_ID)
    roles.append(0)
    widxs.append(max(0, n_w - 1))
    cidxs.append(0)
    cums.append(min(cum, MAX_CUM_CHARS))
    wts.append(last_word_weight)

    return toks, roles, widxs, cidxs, cums, wts


def encode_query_prefix(supports: list[tuple[str, str]], q_in: str) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Builds [BOS] + supports + [<ROW>, <W0>, ...w0..., <EQ>] cleanly capped at MAX_SEQ_LEN - 160."""
    sup_seqs = [encode_aligned_row(si, so, 0.0, 0.0) for si, so in supports]
    q_words = q_in.split(" ")
    q0 = q_words[0] if q_words else ""

    q_head_t = [ROW_ID, W_BASE] + [char_to_id(c) for c in q0] + [EQ_ID]
    q_head_r = [0, 0] + [1] * len(q0) + [0]
    q_head_w = [0] * len(q_head_t)
    q_head_c = [0, 0] + [min(j, MAX_CHAR_POS) for j in range(len(q0))] + [0]
    q_head_cum = [0, 0] + [min(j, MAX_CUM_CHARS) for j in range(len(q0))] + [0]

    max_sup_budget = MAX_SEQ_LEN - 160 - 1 - len(q_head_t)
    kept: list[tuple[list[int], list[int], list[int], list[int], list[int], list[float]]] = []
    cur_len = 0
    for seq in reversed(sup_seqs):
        if cur_len + len(seq[0]) <= max_sup_budget:
            kept.append(seq)
            cur_len += len(seq[0])
    kept.reverse()

    toks = [BOS_ID]
    roles = [0]
    widxs = [0]
    cidxs = [0]
    cums = [0]
    for st, sr, sw, sc, scum, _ in kept:
        toks.extend(st)
        roles.extend(sr)
        widxs.extend(sw)
        cidxs.extend(sc)
        cums.extend(scum)

    toks.extend(q_head_t)
    roles.extend(q_head_r)
    widxs.extend(q_head_w)
    cidxs.extend(q_head_c)
    cums.extend(q_head_cum)
    return toks, roles, widxs, cidxs, cums


class AlignedCoTDataset(IterableDataset):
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
            n_rows = len(rows)

            if rng.random() < 0.75 and n_rows >= 9:
                # T*-style: 6 supports sampled from first 8 rows, query from rows[8:] or held-out
                sup_idx = rng.sample(range(8), 6)
                rng.shuffle(sup_idx)
                held = [j for j in range(n_rows) if j not in set(sup_idx)]
                q_cand = [j for j in held if j >= 8]
                qi = rng.choice(q_cand) if (q_cand and rng.random() < 0.75) else rng.choice(held)
            else:
                # TR*-style: 7..9 supports, 1 held-out query
                k = rng.randint(7, min(9, n_rows - 1))
                all_idx = list(range(n_rows))
                rng.shuffle(all_idx)
                sup_idx = all_idx[:k]
                qi = all_idx[k]

            q_in, q_out = rows[qi][1], rows[qi][2]
            if rng.random() < 0.25:
                iws = q_in.split(" ")
                ows = q_out.split(" ")
                if len(iws) > 1:
                    cut = rng.randint(1, len(iws))
                    q_in = " ".join(iws[:cut])
                    q_out = " ".join(ows[:cut])

            sup_seqs = [
                encode_aligned_row(
                    rows[si][1],
                    rows[si][2],
                    word_weight=(0.35 if r_i >= 1 else 0.0),
                    last_word_weight=(0.45 if r_i >= 1 else 0.0),
                )
                for r_i, si in enumerate(sup_idx)
            ]
            q_seq = encode_aligned_row(q_in, q_out, word_weight=1.0, last_word_weight=1.6)

            # Fit into MAX_SEQ_LEN by dropping earliest supports if rare long TR* sequence overflows
            total_len = 1 + sum(len(s[0]) for s in sup_seqs) + len(q_seq[0])
            while total_len > MAX_SEQ_LEN and len(sup_seqs) > 4:
                dropped = sup_seqs.pop(0)
                total_len -= len(dropped[0])
                # Re-zero first remaining support since it now has zero preceding supports
                first = sup_seqs[0]
                sup_seqs[0] = (first[0], first[1], first[2], first[3], first[4], [0.0] * len(first[0]))

            toks = [BOS_ID]
            roles = [0]
            widxs = [0]
            cidxs = [0]
            cums = [0]
            wts = [0.0]
            for st, sr, sw, sc, scum, swt in sup_seqs + [q_seq]:
                toks.extend(st)
                roles.extend(sr)
                widxs.extend(sw)
                cidxs.extend(sc)
                cums.extend(scum)
                wts.extend(swt)

            if len(toks) > MAX_SEQ_LEN:
                toks = toks[:MAX_SEQ_LEN]
                roles = roles[:MAX_SEQ_LEN]
                widxs = widxs[:MAX_SEQ_LEN]
                cidxs = cidxs[:MAX_SEQ_LEN]
                cums = cums[:MAX_SEQ_LEN]
                wts = wts[:MAX_SEQ_LEN]

            yield toks, roles, widxs, cidxs, cums, wts


def collate_cot_train(batch):
    B = len(batch)
    L = max(len(b[0]) for b in batch) - 1
    tok_in = torch.zeros((B, L), dtype=torch.long)
    role_in = torch.zeros((B, L), dtype=torch.long)
    widx_in = torch.zeros((B, L), dtype=torch.long)
    cidx_in = torch.zeros((B, L), dtype=torch.long)
    cum_in = torch.zeros((B, L), dtype=torch.long)
    tgt_y = torch.full((B, L), -100, dtype=torch.long)
    loss_w = torch.zeros((B, L), dtype=torch.float32)

    for i, (t, r, w, c, cm, wt) in enumerate(batch):
        m = len(t) - 1
        tok_in[i, :m] = torch.tensor(t[:-1], dtype=torch.long)
        role_in[i, :m] = torch.tensor(r[:-1], dtype=torch.long)
        widx_in[i, :m] = torch.tensor(w[:-1], dtype=torch.long)
        cidx_in[i, :m] = torch.tensor(c[:-1], dtype=torch.long)
        cum_in[i, :m] = torch.tensor(cm[:-1], dtype=torch.long)

        y_slice = torch.tensor(t[1:], dtype=torch.long)
        w_slice = torch.tensor(wt[1:], dtype=torch.float32)
        y_slice[w_slice <= 0.0] = -100
        tgt_y[i, :m] = y_slice
        loss_w[i, :m] = w_slice

    return tok_in, role_in, widx_in, cidx_in, cum_in, tgt_y, loss_w


# ---------------------------------------------------------------------------
# Model: RMSNorm + RoPE + SwiGLU + Causal SDPA Transformer
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply_rotary(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D), pos_ids: (B, T)
        pos_c = pos_ids.clamp(min=0, max=self.cos_cached.shape[0] - 1)
        cos = self.cos_cached[pos_c].unsqueeze(1)  # (B, 1, T, D//2)
        sin = self.sin_cached[pos_c].unsqueeze(1)
        xf = x.float()
        x1 = xf[..., ::2]
        x2 = xf[..., 1::2]
        out = torch.empty_like(xf)
        out[..., ::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out.to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = rope.apply_rotary(q, pos_ids)
        k = rope.apply_rotary(k, pos_ids)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None

        drop_p = self.dropout if self.training else 0.0
        if attn_mask is None and past_kv is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), new_kv


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, new_kv = self.attn(
            self.norm1(x),
            rope=rope,
            pos_ids=pos_ids,
            attn_mask=attn_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + self.drop1(h)
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


class AlignedCoTTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        self.widx_emb = nn.Embedding(MAX_WORDS, d_model)
        self.cidx_emb = nn.Embedding(MAX_CHAR_POS + 1, d_model)
        self.cum_emb = nn.Embedding(MAX_CUM_CHARS + 1, d_model)
        self.emb_drop = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(d_model // n_heads, max_len=2048)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tok: torch.Tensor,
        role: torch.Tensor,
        widx: torch.Tensor,
        cidx: torch.Tensor,
        cum: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        B, T = tok.shape
        if pos_ids is None:
            pos_ids = torch.arange(T, device=tok.device, dtype=torch.long).unsqueeze(0).expand(B, T)

        x = (
            self.tok_emb(tok)
            + self.role_emb(role)
            + self.widx_emb(widx)
            + self.cidx_emb(cidx)
            + self.cum_emb(cum)
        )
        x = self.emb_drop(x)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = blk(x, self.rope, pos_ids, attn_mask=attn_mask, past_kv=pkv, use_cache=use_cache)
            if use_cache and nkv is not None and new_kvs is not None:
                new_kvs.append(nkv)

        logits = self.lm_head(self.norm_f(x))
        return logits, new_kvs


# ---------------------------------------------------------------------------
# Batched KV-Cached CoT Decoding + Final-Word Beam Search
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_batch_cot(
    model: AlignedCoTTransformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    use_amp: bool,
    beam_size: int = 4,
    max_word_len: int = 24,
) -> list[tuple[str, str]]:
    B = len(episodes)
    prefixes = [encode_query_prefix(sup, q_in) for sup, q_in in episodes]
    q_words_list = [q_in.split(" ") for _, q_in in episodes]
    L_max = max(len(p[0]) for p in prefixes)

    tok = torch.zeros((B, L_max), dtype=torch.long, device=device)
    role = torch.zeros((B, L_max), dtype=torch.long, device=device)
    widx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cidx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cum = torch.zeros((B, L_max), dtype=torch.long, device=device)
    valid_kv = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    pos_ids = torch.zeros((B, L_max), dtype=torch.long, device=device)

    for i, (pt, pr, pw, pc, pcm) in enumerate(prefixes):
        lp = len(pt)
        off = L_max - lp
        tok[i, off:] = torch.tensor(pt, dtype=torch.long, device=device)
        role[i, off:] = torch.tensor(pr, dtype=torch.long, device=device)
        widx[i, off:] = torch.tensor(pw, dtype=torch.long, device=device)
        cidx[i, off:] = torch.tensor(pc, dtype=torch.long, device=device)
        cum[i, off:] = torch.tensor(pcm, dtype=torch.long, device=device)
        valid_kv[i, off:] = True
        pos_ids[i, off:] = torch.arange(lp, dtype=torch.long, device=device)

    causal = torch.tril(torch.ones((L_max, L_max), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(1)
    prefill_mask = causal & valid_kv.unsqueeze(1).unsqueeze(2)  # (B, 1, L_max, L_max)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        logits, past_kvs = model(
            tok, role, widx, cidx, cum, pos_ids=pos_ids, attn_mask=prefill_mask, use_cache=True
        )
    assert past_kvs is not None
    cur_logits = logits[:, -1, :]  # (B, V)

    cur_pos = [len(p[0]) for p in prefixes]
    wi = [0] * B
    char_idx = [0] * B
    cum_words = [[0] for _ in range(B)]
    for i, qws in enumerate(q_words_list):
        c = 0
        arr = [0]
        for w in qws[:-1]:
            c += len(w)
            arr.append(min(c, MAX_CUM_CHARS))
        cum_words[i] = arr

    n_words = [min(len(qws), MAX_WORDS) for qws in q_words_list]
    mode = ["READY_FINAL" if n_words[i] == 1 else "GEN_PRE" for i in range(B)]
    feed_q: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(B)]
    saved_final_logits: list[torch.Tensor | None] = [cur_logits[i] if mode[i] == "READY_FINAL" else None for i in range(B)]

    def _enqueue_word(i: int, k: int, include_wk: bool) -> None:
        wk_id = W_BASE + k
        cc = cum_words[i][k]
        if include_wk:
            feed_q[i].append((wk_id, 0, k, 0, cc))
        w = q_words_list[i][k]
        for j, ch in enumerate(w):
            feed_q[i].append((char_to_id(ch), 1, k, min(j, MAX_CHAR_POS), min(cc + j, MAX_CUM_CHARS)))
        feed_q[i].append((EQ_ID, 0, k, 0, cc))

    # Phase 1: Roll out o_0 .. o_{L-2} greedily with forced input words w_1 .. w_{L-1}
    while any(m != "READY_FINAL" for m in mode):
        step_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_role = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_widx = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_cidx = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_cum = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_pos = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_valid = torch.zeros((B, 1), dtype=torch.bool, device=device)

        just_finished_eq: list[int] = []

        for i in range(B):
            if mode[i] == "READY_FINAL":
                step_valid[i, 0] = False
                continue

            step_valid[i, 0] = True
            step_pos[i, 0] = cur_pos[i]
            cur_pos[i] += 1

            if mode[i] == "GEN_PRE":
                stop_tok = W_BASE + (wi[i] + 1)
                row_l = cur_logits[i]
                allowed_chars = row_l[CHAR_BASE:VOCAB_SIZE]
                best_c_rel = int(torch.argmax(allowed_chars).item())
                best_c_val = float(allowed_chars[best_c_rel].item())
                stop_val = float(row_l[stop_tok].item())

                if (stop_val >= best_c_val and char_idx[i] > 0) or char_idx[i] >= max_word_len:
                    hit_stop = stop_val >= best_c_val and char_idx[i] > 0
                    next_k = wi[i] + 1
                    wi[i] = next_k
                    char_idx[i] = 0
                    if hit_stop:
                        # Emit <Wk> cleanly as this step's token, then queue w_k + <EQ>
                        step_tok[i, 0] = stop_tok
                        step_role[i, 0] = 0
                        step_widx[i, 0] = next_k
                        step_cidx[i, 0] = 0
                        step_cum[i, 0] = cum_words[i][next_k]
                        _enqueue_word(i, next_k, include_wk=False)
                    else:
                        # Force <Wk> + w_k + <EQ> in queue starting next step; emit stop_tok now
                        step_tok[i, 0] = stop_tok
                        step_role[i, 0] = 0
                        step_widx[i, 0] = next_k
                        step_cidx[i, 0] = 0
                        step_cum[i, 0] = cum_words[i][next_k]
                        _enqueue_word(i, next_k, include_wk=False)
                    mode[i] = "FEED"
                else:
                    tok_id = CHAR_BASE + best_c_rel
                    step_tok[i, 0] = tok_id
                    step_role[i, 0] = 2
                    step_widx[i, 0] = wi[i]
                    step_cidx[i, 0] = min(char_idx[i], MAX_CHAR_POS)
                    step_cum[i, 0] = cum_words[i][wi[i]]
                    char_idx[i] += 1
            elif mode[i] == "FEED":
                ft, fr, fw, fc, fcm = feed_q[i].pop(0)
                step_tok[i, 0] = ft
                step_role[i, 0] = fr
                step_widx[i, 0] = fw
                step_cidx[i, 0] = fc
                step_cum[i, 0] = fcm
                if not feed_q[i]:
                    if wi[i] == n_words[i] - 1:
                        mode[i] = "READY_FINAL"
                        just_finished_eq.append(i)
                    else:
                        mode[i] = "GEN_PRE"
                        char_idx[i] = 0

        valid_kv = torch.cat([valid_kv, step_valid], dim=1)
        step_mask = valid_kv.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L_kv)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            step_logits, past_kvs = model(
                step_tok, step_role, step_widx, step_cidx, step_cum,
                pos_ids=step_pos, attn_mask=step_mask, past_kvs=past_kvs, use_cache=True
            )
        cur_logits = step_logits[:, 0, :]
        for i in just_finished_eq:
            saved_final_logits[i] = cur_logits[i]

    # Phase 2: Exact Batched Beam Search on Final Word o_{L-1}
    init_logits = torch.stack([saved_final_logits[i] for i in range(B)], dim=0)  # (B, V)
    logp0 = F.log_softmax(init_logits.float(), dim=-1)
    # Only allow 'a'..'z' at char 0 (non-empty final word)
    allow0 = torch.full_like(logp0, -1e9)
    allow0[:, CHAR_BASE:VOCAB_SIZE] = logp0[:, CHAR_BASE:VOCAB_SIZE]
    top_sc, top_id = torch.topk(allow0, k=beam_size, dim=-1)  # (B, K)

    # Expand state to (B * K, ...)
    K = beam_size
    b_scores = top_sc.view(B * K)
    b_done = torch.zeros((B * K,), dtype=torch.bool, device=device)
    b_seqs = [[int(top_id[i, k].item())] for i in range(B) for k in range(K)]

    b_past = [
        (
            pk.unsqueeze(1).expand(B, K, pk.shape[1], pk.shape[2], pk.shape[3]).reshape(B * K, pk.shape[1], pk.shape[2], pk.shape[3]).clone(),
            pv.unsqueeze(1).expand(B, K, pv.shape[1], pv.shape[2], pv.shape[3]).reshape(B * K, pv.shape[1], pv.shape[2], pv.shape[3]).clone(),
        )
        for pk, pv in past_kvs
    ]
    b_valid = valid_kv.unsqueeze(1).expand(B, K, valid_kv.shape[1]).reshape(B * K, valid_kv.shape[1]).clone()
    b_pos = torch.tensor(cur_pos, dtype=torch.long, device=device).unsqueeze(1).expand(B, K).reshape(B * K).clone()
    b_wi = torch.tensor([n_words[i] - 1 for i in range(B)], dtype=torch.long, device=device).unsqueeze(1).expand(B, K).reshape(B * K)
    b_cum = torch.tensor([cum_words[i][n_words[i] - 1] for i in range(B)], dtype=torch.long, device=device).unsqueeze(1).expand(B, K).reshape(B * K)

    cur_tok = top_id.view(B * K, 1)
    finished_pools: list[list[tuple[float, str]]] = [[] for _ in range(B)]

    for cpos in range(1, max_word_len + 1):
        step_role = torch.full((B * K, 1), 2, dtype=torch.long, device=device)
        step_widx = b_wi.unsqueeze(1)
        step_cidx = torch.full((B * K, 1), min(cpos - 1, MAX_CHAR_POS), dtype=torch.long, device=device)
        step_cum = b_cum.unsqueeze(1)
        step_pos = b_pos.unsqueeze(1)
        step_valid = (~b_done).unsqueeze(1)

        b_valid = torch.cat([b_valid, step_valid], dim=1)
        b_pos = b_pos + (~b_done).long()
        b_mask = b_valid.unsqueeze(1).unsqueeze(2)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out_l, b_past = model(
                cur_tok, step_role, step_widx, step_cidx, step_cum,
                pos_ids=step_pos, attn_mask=b_mask, past_kvs=b_past, use_cache=True
            )
        lp = F.log_softmax(out_l[:, 0, :].float(), dim=-1)

        # Build allowed next scores: ENDROW or 'a'..'z'
        allowed_ids = [ENDROW_ID] + list(range(CHAR_BASE, VOCAB_SIZE))
        sub_lp = lp[:, allowed_ids]  # (B*K, 27)
        # Reshape per task (B, K, 27)
        sub_lp = sub_lp.view(B, K, len(allowed_ids))
        prev_done = b_done.view(B, K)
        cand_scores = b_scores.view(B, K, 1) + sub_lp  # (B, K, 27)
        # If beam already done, zero out expansion cost and keep only index 0 (ENDROW)
        done_mask = prev_done.unsqueeze(2).expand_as(cand_scores)
        cand_scores = torch.where(done_mask, torch.full_like(cand_scores, -1e9), cand_scores)
        cand_scores[:, :, 0] = torch.where(prev_done, b_scores.view(B, K), cand_scores[:, :, 0])

        flat = cand_scores.view(B, -1)
        top_vals, top_idx = torch.topk(flat, k=K, dim=-1)  # (B, K)

        beam_src = top_idx // len(allowed_ids)  # (B, K) in 0..K-1
        tok_rel = top_idx % len(allowed_ids)    # (B, K) in 0..26

        new_seqs: list[list[int]] = []
        new_cur_tok = torch.zeros((B * K, 1), dtype=torch.long, device=device)
        new_done = torch.zeros((B * K,), dtype=torch.bool, device=device)
        gather_idx = torch.zeros((B * K,), dtype=torch.long, device=device)

        for i in range(B):
            for k in range(K):
                bk = i * K + k
                src_k = int(beam_src[i, k].item())
                src_bk = i * K + src_k
                gather_idx[bk] = src_bk
                nxt = allowed_ids[int(tok_rel[i, k].item())]
                was_done = bool(b_done[src_bk].item())
                seq = list(b_seqs[src_bk])
                if not was_done:
                    if nxt == ENDROW_ID:
                        new_done[bk] = True
                        wstr = "".join(id_to_char(t) for t in seq)
                        finished_pools[i].append((float(top_vals[i, k].item()), wstr))
                    else:
                        seq.append(nxt)
                        new_cur_tok[bk, 0] = nxt
                else:
                    new_done[bk] = True
                new_seqs.append(seq)

        # Reorder KV cache, valid_kv, pos, scores
        b_past = [(pk.index_select(0, gather_idx), pv.index_select(0, gather_idx)) for pk, pv in b_past]
        b_valid = b_valid.index_select(0, gather_idx)
        b_pos = b_pos.index_select(0, gather_idx)
        b_scores = top_vals.view(B * K)
        b_done = new_done
        b_seqs = new_seqs
        cur_tok = new_cur_tok

        if bool(b_done.all().item()):
            break

    # Collect top-2 distinct final predictions per query
    results: list[tuple[str, str]] = []
    for i in range(B):
        pool = list(finished_pools[i])
        for k in range(K):
            bk = i * K + k
            wstr = "".join(id_to_char(t) for t in b_seqs[bk])
            if wstr:
                pool.append((float(b_scores[bk].item()) - (0.0 if b_done[bk] else 5.0), wstr))
        pool.sort(key=lambda x: -x[0])
        cands: list[str] = []
        for _, w in pool:
            if w and w not in cands:
                cands.append(w)
            if len(cands) == 2:
                break
        if not cands:
            cands = ["a", "b"]
        p1 = cands[0]
        p2 = cands[1] if len(cands) > 1 else p1
        results.append((p1, p2))
    return results


@torch.no_grad()
def evaluate_episodes_cot(
    model: AlignedCoTTransformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    targets: list[str],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 32,
    beam_size: int = 4,
) -> tuple[dict[str, float | int], list[tuple[str, str]]]:
    model.eval()
    preds: list[tuple[str, str]] = []
    for start in range(0, len(episodes), batch_size):
        chunk = episodes[start : start + batch_size]
        preds.extend(predict_batch_cot(model, chunk, device=device, use_amp=use_amp, beam_size=beam_size))
    n = len(targets)
    c1 = sum(1 for t, (a, _) in zip(targets, preds) if a and a == t)
    c2 = sum(1 for t, (a, b) in zip(targets, preds) if (a and a == t) or (b and b == t))
    return {"n": n, "hits_at_1": c1, "hits_at_2": c2, "acc_at_1": c1 / max(1, n), "acc_at_2": c2 / max(1, n)}, preds


def run_kv_cache_unit_test(model: AlignedCoTTransformer, device: torch.device) -> None:
    """Verifies left-padded batched KV-cached forward matches unbatched unmasked causal forward."""
    model.eval()
    rng = random.Random(123)
    s1 = [rng.randint(18, 43) for _ in range(9)]
    s2 = [rng.randint(18, 43) for _ in range(14)]

    # Unbatched unmasked reference on s1
    t1 = torch.tensor([[BOS_ID] + s1], dtype=torch.long, device=device)
    r1 = torch.ones_like(t1)
    w1 = torch.zeros_like(t1)
    c1 = torch.zeros_like(t1)
    cm1 = torch.zeros_like(t1)
    with torch.no_grad():
        ref_logits, _ = model(t1, r1, w1, c1, cm1, use_cache=False)

    # Batched left-padded prefill on [s1[:-1], s2[:-1]], then 1 cached step for last tok
    L = 14
    tok = torch.zeros((2, L), dtype=torch.long, device=device)
    role = torch.zeros((2, L), dtype=torch.long, device=device)
    widx = torch.zeros((2, L), dtype=torch.long, device=device)
    cidx = torch.zeros((2, L), dtype=torch.long, device=device)
    cum = torch.zeros((2, L), dtype=torch.long, device=device)
    valid = torch.zeros((2, L), dtype=torch.bool, device=device)
    pos = torch.zeros((2, L), dtype=torch.long, device=device)

    p1 = [BOS_ID] + s1[:-1]
    p2 = [BOS_ID] + s2[:-1]
    off1 = L - len(p1)
    tok[0, off1:] = torch.tensor(p1, device=device)
    role[0, off1:] = 1
    valid[0, off1:] = True
    pos[0, off1:] = torch.arange(len(p1), device=device)

    tok[1, :] = torch.tensor(p2, device=device)
    role[1, :] = 1
    valid[1, :] = True
    pos[1, :] = torch.arange(len(p2), device=device)

    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(1)
    mask = causal & valid.unsqueeze(1).unsqueeze(2)
    with torch.no_grad():
        _, pkv = model(tok, role, widx, cidx, cum, pos_ids=pos, attn_mask=mask, use_cache=True)
        # Step with last token of s1 (and dummy invalid step on row 0 first to test inactive masking!)
        valid_dummy = torch.cat([valid, torch.tensor([[False], [True]], device=device)], dim=1)
        _, pkv2 = model(
            torch.tensor([[0], [s2[-1]]], device=device),
            torch.ones((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            pos_ids=torch.tensor([[0], [len(p2)]], device=device),
            attn_mask=valid_dummy.unsqueeze(1).unsqueeze(2),
            past_kvs=pkv,
            use_cache=True,
        )
        valid_s2 = torch.cat([valid_dummy, torch.tensor([[True], [True]], device=device)], dim=1)
        step_logits, _ = model(
            torch.tensor([[s1[-1]], [s2[-1]]], device=device),
            torch.ones((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            pos_ids=torch.tensor([[len(p1)], [len(p2) + 1]], device=device),
            attn_mask=valid_s2.unsqueeze(1).unsqueeze(2),
            past_kvs=pkv2,
            use_cache=True,
        )
    diff = float((ref_logits[0, -1] - step_logits[0, 0]).abs().max().item())
    assert diff < 1e-4, f"KV-cache left-pad mismatch: {diff}"
    print(f"Unit test PASSED: left-padded KV-cache + standby-mask max_diff={diff:.2e}", flush=True)


def locate_files(smoke: bool) -> dict[str, Path]:
    local_proj = Path(__file__).resolve().parent.parent
    local_tr = local_proj / "task-3-datavidia-11-0" / "train.csv"
    local_fl = local_proj / "artifacts" / "evidence" / "folds_task_strat5_seed42.csv"
    if local_tr.exists() and local_fl.exists():
        return {
            "train": local_tr,
            "folds": local_fl,
            "out_dir": local_proj / "artifacts" / "scratch" / ("p01_smoke" if smoke else "p01_local"),
        }
    zip_path = Path("/content/ark3_data.zip")
    data_dir = Path("/content/data")
    if zip_path.exists() and not (data_dir / "train.csv").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    for base in [Path("/content/data"), Path("/content")]:
        tr = base / "train.csv"
        fl = base / "folds_task_strat5_seed42.csv"
        if tr.exists() and fl.exists():
            return {"train": tr, "folds": fl, "out_dir": Path("/content/out_p01")}
    raise FileNotFoundError("Could not locate train.csv + folds_task_strat5_seed42.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=0.50)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-every-sec", type=float, default=300.0)
    parser.add_argument("--eval-batch-size", type=int, default=80)
    parser.add_argument("--eval-full-f0", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    paths = locate_files(smoke=args.smoke)
    out_dir = paths["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(paths["train"], keep_default_na=False)
    folds_df = pd.read_csv(paths["folds"])
    train["row_idx"] = train["row_id"].str.split("_").str[1].astype(int)

    if args.smoke:
        sub_tids = folds_df["task_id"].iloc[:150].tolist()
        train = train[train["task_id"].isin(sub_tids)].copy()
        folds_df = folds_df[folds_df["task_id"].isin(sub_tids)].copy()
        args.max_steps = 4
        args.batch_size = 4
        args.grad_accum = 1
        args.eval_every_sec = 999999.0

    task_groups: dict[str, list[tuple[int, str, str]]] = {}
    for tid, ridx, inp, out in zip(train["task_id"], train["row_idx"], train["input"], train["output"]):
        task_groups.setdefault(tid, []).append((int(ridx), inp, out))
    for tid in task_groups:
        task_groups[tid].sort(key=lambda x: x[0])

    train_tids = sorted(folds_df.loc[folds_df["fold"] != args.fold, "task_id"].tolist())
    val_tids = sorted(folds_df.loc[folds_df["fold"] == args.fold, "task_id"].tolist())

    val_pilot_tids = val_tids[: (4 if args.smoke else 400)]
    val_episodes_2k: list[tuple[list[tuple[str, str]], str]] = []
    val_targets_2k: list[str] = []
    for tid in val_pilot_tids:
        rows = task_groups[tid]
        sup = [(r[1], r[2]) for r in rows[:6]]
        for r in rows[8:]:
            val_episodes_2k.append((sup, r[1]))
            val_targets_2k.append(r[2].split(" ")[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = AlignedCoTTransformer(d_model=384, n_heads=6, n_layers=8, d_ff=1024, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"p01_aligned_cot | device={device} | params={n_params:,} | train_tasks={len(train_tids)} | pilot_q={len(val_episodes_2k)}", flush=True)

    run_kv_cache_unit_test(model, device)

    max_micro = args.max_steps * args.grad_accum
    ds = AlignedCoTDataset(train_tids, task_groups, samples_needed=max_micro * args.batch_size + 64, seed=42 + args.fold)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke else 2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_cot_train,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = min(200, max(1, args.max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_acc2 = -1.0
    best_step = 0
    ckpt_path = out_dir / f"model_p01_aligned_cot_f{args.fold}.pt"
    t_train = time.time()
    last_val_t = t_train
    max_train_sec = args.max_hours * 3600.0

    opt_step = 0
    run_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for micro_idx, (tok, role, widx, cidx, cum, tgt_y, loss_w) in enumerate(loader, start=1):
        tok = tok.to(device, non_blocking=True)
        role = role.to(device, non_blocking=True)
        widx = widx.to(device, non_blocking=True)
        cidx = cidx.to(device, non_blocking=True)
        cum = cum.to(device, non_blocking=True)
        tgt_y = tgt_y.to(device, non_blocking=True)
        loss_w = loss_w.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _ = model(tok, role, widx, cidx, cum, use_cache=False)
            ce = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tgt_y.view(-1), reduction="none", ignore_index=-100)
            w_flat = loss_w.view(-1)
            denom = w_flat.sum().clamp(min=1.0)
            loss = (ce * w_flat).sum() / denom
            scaled_loss = loss / args.grad_accum

        assert torch.isfinite(loss), f"Non-finite loss at micro {micro_idx}"
        scaler.scale(scaled_loss).backward()
        run_loss += float(loss.detach().item())

        if micro_idx % args.grad_accum != 0:
            continue

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        opt_step += 1

        if opt_step == 1 or opt_step % 25 == 0:
            div = args.grad_accum if opt_step == 1 else 25 * args.grad_accum
            avg_l = run_loss / div
            run_loss = 0.0
            print(f"Step {opt_step}/{args.max_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_train:.1f}s", flush=True)

        now = time.time()
        should_val = ((now - last_val_t) >= args.eval_every_sec) or (opt_step >= args.max_steps) or ((now - t_train) >= max_train_sec)
        if should_val:
            last_val_t = now
            fast_n = min(len(val_episodes_2k), 10 if args.smoke else 300)
            t_v = time.time()
            m_fast, _ = evaluate_episodes_cot(
                model, val_episodes_2k[:fast_n], val_targets_2k[:fast_n],
                device=device, use_amp=use_amp, batch_size=8 if args.smoke else args.eval_batch_size, beam_size=2
            )
            print(f"  [VAL @ step {opt_step}, {now-t_train:.0f}s] ({time.time()-t_v:.1f}s) n={m_fast['n']} Acc@1={m_fast['acc_at_1']:.5f} Acc@2={m_fast['acc_at_2']:.5f}", flush=True)
            if m_fast["acc_at_2"] >= best_acc2:
                best_acc2 = float(m_fast["acc_at_2"])
                best_step = opt_step
                torch.save({"model": model.state_dict(), "step": opt_step, "fast_acc2": best_acc2, "args": vars(args)}, ckpt_path)
                print(f"  -> Saved checkpoint {ckpt_path} ({best_acc2:.5f})", flush=True)
            model.train()
            if opt_step >= args.max_steps or (now - t_train) >= max_train_sec:
                print(f"Stopping at step {opt_step} (elapsed={now-t_train:.1f}s)", flush=True)
                break

    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(st["model"])

    t_eval = time.time()
    m_2k, preds_2k = evaluate_episodes_cot(
        model, val_episodes_2k, val_targets_2k,
        device=device, use_amp=use_amp, batch_size=8 if args.smoke else args.eval_batch_size, beam_size=4
    )
    print(f"\n[FINAL PILOT n={m_2k['n']}] ({time.time()-t_eval:.1f}s) Acc@1={m_2k['acc_at_1']:.5f} Acc@2={m_2k['acc_at_2']:.5f} (vs r04b=0.21800, r05=0.33050, r08=0.39700)", flush=True)
    np.save(out_dir / f"oof_p01_aligned_cot_f{args.fold}_2k.npy", np.array(preds_2k, dtype="<U64"))

    metrics: dict[str, Any] = {
        "run_id": f"p01_aligned_cot_f{args.fold}",
        "params": n_params,
        "best_step": best_step,
        "total_opt_steps": opt_step,
        "fast_val_acc2": best_acc2,
        "pilot_2k": m_2k,
        "elapsed_sec": round(time.time() - t_global, 2),
    }

    if args.eval_full_f0 and not args.smoke:
        all_ep, all_tg = [], []
        for tid in val_tids:
            rows = task_groups[tid]
            sup = [(r[1], r[2]) for r in rows[:6]]
            for r in rows[8:]:
                all_ep.append((sup, r[1]))
                all_tg.append(r[2].split(" ")[-1])
        m_full, preds_full = evaluate_episodes_cot(
            model, all_ep, all_tg, device=device, use_amp=use_amp, batch_size=40, beam_size=4
        )
        np.save(out_dir / f"oof_p01_aligned_cot_f{args.fold}.npy", np.array(preds_full, dtype="<U64"))
        metrics["full_f0"] = m_full
        print(f"[FULL FOLD {args.fold} n={m_full['n']}] Acc@1={m_full['acc_at_1']:.5f} Acc@2={m_full['acc_at_2']:.5f}", flush=True)

    (out_dir / f"metrics_p01_aligned_cot_f{args.fold}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
