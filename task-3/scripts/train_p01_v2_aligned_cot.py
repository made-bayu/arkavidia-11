from __future__ import annotations

import argparse
import datetime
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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

# ---------------------------------------------------------------------------
# Vocabulary & Exact Structural Coordinates
# ---------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
ROW_ID = 3
ENDROW_ID = 4
EQ_ID = 5
MAX_WORDS = 12
W_BASE = 6
CHAR_BASE = W_BASE + MAX_WORDS  # 18..43 ('a'..'z')
VOCAB_SIZE = CHAR_BASE + 26     # 44

MAX_CHAR_POS = 47
MAX_CUM_CHARS = 95
MAX_WLEN = 31
MAX_REV_CHAR = 31
MAX_SEQ_LEN = 1408


def char_to_id(ch: str) -> int:
    o = ord(ch) - 97
    return (CHAR_BASE + o) if 0 <= o < 26 else CHAR_BASE


def id_to_char(tid: int) -> str:
    return chr(97 + tid - CHAR_BASE) if CHAR_BASE <= tid < VOCAB_SIZE else ""


def encode_aligned_row(
    inp_sent: str,
    out_sent: str,
    word_weight: float,
    last_word_weight: float,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int], list[float]]:
    iws = inp_sent.split(" ")
    ows = out_sent.split(" ")
    n_w = min(len(iws), len(ows), MAX_WORDS)

    toks = [ROW_ID]
    roles = [0]
    widxs = [0]
    cidxs = [0]
    cums = [0]
    wlens = [0]
    rcidxs = [0]
    wts = [0.0]

    cum = 0
    for k in range(n_w):
        wi = iws[k]
        wo = ows[k]
        wk_id = W_BASE + k
        cum_c = min(cum, MAX_CUM_CHARS)
        wl = min(len(wi), MAX_WLEN)

        toks.append(wk_id)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wlens.append(0)
        rcidxs.append(0)
        wts.append(word_weight if k > 0 else 0.0)

        for j, ch in enumerate(wi):
            toks.append(char_to_id(ch))
            roles.append(1)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(min(cum + j, MAX_CUM_CHARS))
            wlens.append(wl)
            rcidxs.append(min(max(0, len(wi) - 1 - j), MAX_REV_CHAR))
            wts.append(0.0)

        toks.append(EQ_ID)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wlens.append(wl)
        rcidxs.append(0)
        wts.append(0.0)

        cur_w = last_word_weight if k == (n_w - 1) else word_weight
        for j, ch in enumerate(wo):
            toks.append(char_to_id(ch))
            roles.append(2)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(cum_c)
            wlens.append(wl)
            rcidxs.append(0)
            wts.append(cur_w)

        cum += len(wi)

    toks.append(ENDROW_ID)
    roles.append(0)
    widxs.append(max(0, n_w - 1))
    cidxs.append(0)
    cums.append(min(cum, MAX_CUM_CHARS))
    wlens.append(0)
    rcidxs.append(0)
    wts.append(last_word_weight)

    return toks, roles, widxs, cidxs, cums, wlens, rcidxs, wts


def encode_query_prefix(
    supports: list[tuple[str, str]], q_in: str
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int]]:
    sup_seqs = [encode_aligned_row(si, so, 0.0, 0.0) for si, so in supports]
    q_words = q_in.split(" ")
    q0 = q_words[0] if q_words else ""
    wl0 = min(len(q0), MAX_WLEN)

    q_head_t = [ROW_ID, W_BASE] + [char_to_id(c) for c in q0] + [EQ_ID]
    q_head_r = [0, 0] + [1] * len(q0) + [0]
    q_head_w = [0] * len(q_head_t)
    q_head_c = [0, 0] + [min(j, MAX_CHAR_POS) for j in range(len(q0))] + [0]
    q_head_cum = [0, 0] + [min(j, MAX_CUM_CHARS) for j in range(len(q0))] + [0]
    q_head_wl = [0, 0] + [wl0] * len(q0) + [wl0]
    q_head_rc = [0, 0] + [min(max(0, len(q0) - 1 - j), MAX_REV_CHAR) for j in range(len(q0))] + [0]

    max_sup_budget = MAX_SEQ_LEN - 160 - 1 - len(q_head_t)
    kept = []
    cur_len = 0
    for seq in reversed(sup_seqs):
        if cur_len + len(seq[0]) <= max_sup_budget:
            kept.append(seq)
            cur_len += len(seq[0])
    kept.reverse()

    toks, roles, widxs, cidxs, cums, wlens, rcidxs = [BOS_ID], [0], [0], [0], [0], [0], [0]
    for st, sr, sw, sc, scum, swl, src, _ in kept:
        toks.extend(st)
        roles.extend(sr)
        widxs.extend(sw)
        cidxs.extend(sc)
        cums.extend(scum)
        wlens.extend(swl)
        rcidxs.extend(src)

    toks.extend(q_head_t)
    roles.extend(q_head_r)
    widxs.extend(q_head_w)
    cidxs.extend(q_head_c)
    cums.extend(q_head_cum)
    wlens.extend(q_head_wl)
    rcidxs.extend(q_head_rc)
    return toks, roles, widxs, cidxs, cums, wlens, rcidxs


class AlignedCoTV2Dataset(IterableDataset):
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

            if rng.random() < 0.78 and n_rows >= 9:
                sup_idx = rng.sample(range(8), 6)
                rng.shuffle(sup_idx)
                held = [j for j in range(n_rows) if j not in set(sup_idx)]
                q_cand = [j for j in held if j >= 8]
                qi = rng.choice(q_cand) if (q_cand and rng.random() < 0.78) else rng.choice(held)
            else:
                k = rng.randint(7, min(9, n_rows - 1))
                all_idx = list(range(n_rows))
                rng.shuffle(all_idx)
                sup_idx = all_idx[:k]
                qi = all_idx[k]

            q_in, q_out = rows[qi][1], rows[qi][2]
            if rng.random() < 0.20:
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

            total_len = 1 + sum(len(s[0]) for s in sup_seqs) + len(q_seq[0])
            while total_len > MAX_SEQ_LEN and len(sup_seqs) > 4:
                dropped = sup_seqs.pop(0)
                total_len -= len(dropped[0])
                f = sup_seqs[0]
                sup_seqs[0] = (f[0], f[1], f[2], f[3], f[4], f[5], f[6], [0.0] * len(f[0]))

            toks, roles, widxs, cidxs, cums, wlens, rcidxs, wts = [BOS_ID], [0], [0], [0], [0], [0], [0], [0.0]
            for st, sr, sw, sc, scum, swl, src, swt in sup_seqs + [q_seq]:
                toks.extend(st)
                roles.extend(sr)
                widxs.extend(sw)
                cidxs.extend(sc)
                cums.extend(scum)
                wlens.extend(swl)
                rcidxs.extend(src)
                wts.extend(swt)

            if len(toks) > MAX_SEQ_LEN:
                toks = toks[:MAX_SEQ_LEN]
                roles = roles[:MAX_SEQ_LEN]
                widxs = widxs[:MAX_SEQ_LEN]
                cidxs = cidxs[:MAX_SEQ_LEN]
                cums = cums[:MAX_SEQ_LEN]
                wlens = wlens[:MAX_SEQ_LEN]
                rcidxs = rcidxs[:MAX_SEQ_LEN]
                wts = wts[:MAX_SEQ_LEN]

            yield toks, roles, widxs, cidxs, cums, wlens, rcidxs, wts


def collate_cot_v2(batch):
    B = len(batch)
    L = max(len(b[0]) for b in batch) - 1
    tok_in = torch.zeros((B, L), dtype=torch.long)
    role_in = torch.zeros((B, L), dtype=torch.long)
    widx_in = torch.zeros((B, L), dtype=torch.long)
    cidx_in = torch.zeros((B, L), dtype=torch.long)
    cum_in = torch.zeros((B, L), dtype=torch.long)
    wl_in = torch.zeros((B, L), dtype=torch.long)
    rc_in = torch.zeros((B, L), dtype=torch.long)
    tgt_y = torch.full((B, L), -100, dtype=torch.long)
    loss_w = torch.zeros((B, L), dtype=torch.float32)

    for i, (t, r, w, c, cm, wl, rc, wt) in enumerate(batch):
        m = len(t) - 1
        tok_in[i, :m] = torch.tensor(t[:-1], dtype=torch.long)
        role_in[i, :m] = torch.tensor(r[:-1], dtype=torch.long)
        widx_in[i, :m] = torch.tensor(w[:-1], dtype=torch.long)
        cidx_in[i, :m] = torch.tensor(c[:-1], dtype=torch.long)
        cum_in[i, :m] = torch.tensor(cm[:-1], dtype=torch.long)
        wl_in[i, :m] = torch.tensor(wl[:-1], dtype=torch.long)
        rc_in[i, :m] = torch.tensor(rc[:-1], dtype=torch.long)

        y_slice = torch.tensor(t[1:], dtype=torch.long)
        w_slice = torch.tensor(wt[1:], dtype=torch.float32)
        y_slice[w_slice <= 0.0] = -100
        tgt_y[i, :m] = y_slice
        loss_w[i, :m] = w_slice

    return tok_in, role_in, widx_in, cidx_in, cum_in, wl_in, rc_in, tgt_y, loss_w


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply_rotary(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        pos_c = pos_ids.clamp(min=0, max=self.cos_cached.shape[0] - 1)
        cos = self.cos_cached[pos_c].unsqueeze(1)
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

        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C)), new_kv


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
            self.norm1(x), rope=rope, pos_ids=pos_ids, attn_mask=attn_mask, past_kv=past_kv, use_cache=use_cache
        )
        x = x + self.drop1(h)
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


class AlignedCoTV2Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 12,
        d_ff: int = 1408,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.cfg = {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
        }
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        self.widx_emb = nn.Embedding(MAX_WORDS, d_model)
        self.cidx_emb = nn.Embedding(MAX_CHAR_POS + 1, d_model)
        self.cum_emb = nn.Embedding(MAX_CUM_CHARS + 1, d_model)
        self.wl_emb = nn.Embedding(MAX_WLEN + 1, d_model)
        self.rc_emb = nn.Embedding(MAX_REV_CHAR + 1, d_model)
        self.emb_drop = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(d_model // n_heads, max_len=2560)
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
        wl: torch.Tensor,
        rc: torch.Tensor,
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
            + self.wl_emb(wl)
            + self.rc_emb(rc)
        )
        x = self.emb_drop(x)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = blk(x, self.rope, pos_ids, attn_mask=attn_mask, past_kv=pkv, use_cache=use_cache)
            if use_cache and nkv is not None and new_kvs is not None:
                new_kvs.append(nkv)

        return self.lm_head(self.norm_f(x)), new_kvs


@torch.no_grad()
def predict_batch_cot_beams(
    model: AlignedCoTV2Transformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    beam_size: int = 4,
    max_word_len: int = 24,
) -> list[list[tuple[str, float]]]:
    use_amp = amp_dtype is not None
    B = len(episodes)
    prefixes = [encode_query_prefix(sup, q_in) for sup, q_in in episodes]
    q_words_list = [q_in.split(" ") for _, q_in in episodes]
    L_max = max(len(p[0]) for p in prefixes)

    tok = torch.zeros((B, L_max), dtype=torch.long, device=device)
    role = torch.zeros((B, L_max), dtype=torch.long, device=device)
    widx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cidx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cum = torch.zeros((B, L_max), dtype=torch.long, device=device)
    wl = torch.zeros((B, L_max), dtype=torch.long, device=device)
    rc = torch.zeros((B, L_max), dtype=torch.long, device=device)
    valid_kv = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    pos_ids = torch.zeros((B, L_max), dtype=torch.long, device=device)

    for i, (pt, pr, pw, pc, pcm, pwl, prc) in enumerate(prefixes):
        lp = len(pt)
        off = L_max - lp
        tok[i, off:] = torch.tensor(pt, dtype=torch.long, device=device)
        role[i, off:] = torch.tensor(pr, dtype=torch.long, device=device)
        widx[i, off:] = torch.tensor(pw, dtype=torch.long, device=device)
        cidx[i, off:] = torch.tensor(pc, dtype=torch.long, device=device)
        cum[i, off:] = torch.tensor(pcm, dtype=torch.long, device=device)
        wl[i, off:] = torch.tensor(pwl, dtype=torch.long, device=device)
        rc[i, off:] = torch.tensor(prc, dtype=torch.long, device=device)
        valid_kv[i, off:] = True
        pos_ids[i, off:] = torch.arange(lp, dtype=torch.long, device=device)

    causal = torch.tril(torch.ones((L_max, L_max), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(1)
    prefill_mask = causal & valid_kv.unsqueeze(1).unsqueeze(2)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits, past_kvs = model(
            tok, role, widx, cidx, cum, wl, rc, pos_ids=pos_ids, attn_mask=prefill_mask, use_cache=True
        )
    assert past_kvs is not None
    cur_logits = logits[:, -1, :]

    cur_pos = [len(p[0]) for p in prefixes]
    wi = [0] * B
    char_idx = [0] * B
    cum_words = []
    wlen_words = []
    for qws in q_words_list:
        c = 0
        arr_c, arr_wl = [], []
        for w in qws:
            arr_c.append(min(c, MAX_CUM_CHARS))
            arr_wl.append(min(len(w), MAX_WLEN))
            c += len(w)
        cum_words.append(arr_c)
        wlen_words.append(arr_wl)

    n_words = [min(len(qws), MAX_WORDS) for qws in q_words_list]
    mode = ["READY_FINAL" if n_words[i] == 1 else "GEN_PRE" for i in range(B)]
    feed_q: list[list[tuple[int, int, int, int, int, int, int]]] = [[] for _ in range(B)]
    saved_final_logits: list[torch.Tensor | None] = [cur_logits[i] if mode[i] == "READY_FINAL" else None for i in range(B)]

    def _enqueue_word(i: int, k: int) -> None:
        cc = cum_words[i][k]
        cur_wl = wlen_words[i][k]
        w = q_words_list[i][k]
        lw = len(w)
        for j, ch in enumerate(w):
            feed_q[i].append((
                char_to_id(ch), 1, k, min(j, MAX_CHAR_POS),
                min(cc + j, MAX_CUM_CHARS), cur_wl, min(max(0, lw - 1 - j), MAX_REV_CHAR)
            ))
        feed_q[i].append((EQ_ID, 0, k, 0, cc, cur_wl, 0))

    while any(m != "READY_FINAL" for m in mode):
        step_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_role = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_widx = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_cidx = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_cum = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_wl = torch.zeros((B, 1), dtype=torch.long, device=device)
        step_rc = torch.zeros((B, 1), dtype=torch.long, device=device)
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
                    next_k = wi[i] + 1
                    wi[i] = next_k
                    char_idx[i] = 0
                    step_tok[i, 0] = stop_tok
                    step_role[i, 0] = 0
                    step_widx[i, 0] = next_k
                    step_cidx[i, 0] = 0
                    step_cum[i, 0] = cum_words[i][next_k]
                    step_wl[i, 0] = 0
                    step_rc[i, 0] = 0
                    _enqueue_word(i, next_k)
                    mode[i] = "FEED"
                else:
                    step_tok[i, 0] = CHAR_BASE + best_c_rel
                    step_role[i, 0] = 2
                    step_widx[i, 0] = wi[i]
                    step_cidx[i, 0] = min(char_idx[i], MAX_CHAR_POS)
                    step_cum[i, 0] = cum_words[i][wi[i]]
                    step_wl[i, 0] = wlen_words[i][wi[i]]
                    step_rc[i, 0] = 0
                    char_idx[i] += 1
            elif mode[i] == "FEED":
                ft, fr, fw, fc, fcm, fwl, frc = feed_q[i].pop(0)
                step_tok[i, 0] = ft
                step_role[i, 0] = fr
                step_widx[i, 0] = fw
                step_cidx[i, 0] = fc
                step_cum[i, 0] = fcm
                step_wl[i, 0] = fwl
                step_rc[i, 0] = frc
                if not feed_q[i]:
                    if wi[i] == n_words[i] - 1:
                        mode[i] = "READY_FINAL"
                        just_finished_eq.append(i)
                    else:
                        mode[i] = "GEN_PRE"
                        char_idx[i] = 0

        valid_kv = torch.cat([valid_kv, step_valid], dim=1)
        step_mask = valid_kv.unsqueeze(1).unsqueeze(2)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            step_logits, past_kvs = model(
                step_tok, step_role, step_widx, step_cidx, step_cum, step_wl, step_rc,
                pos_ids=step_pos, attn_mask=step_mask, past_kvs=past_kvs, use_cache=True
            )
        cur_logits = step_logits[:, 0, :]
        for i in just_finished_eq:
            saved_final_logits[i] = cur_logits[i]

    init_logits = torch.stack([saved_final_logits[i] for i in range(B)], dim=0)
    logp0 = F.log_softmax(init_logits.float(), dim=-1)
    allow0 = torch.full_like(logp0, -1e9)
    allow0[:, CHAR_BASE:VOCAB_SIZE] = logp0[:, CHAR_BASE:VOCAB_SIZE]
    K = beam_size
    top_sc, top_id = torch.topk(allow0, k=K, dim=-1)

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
    b_wl = torch.tensor([wlen_words[i][n_words[i] - 1] for i in range(B)], dtype=torch.long, device=device).unsqueeze(1).expand(B, K).reshape(B * K)

    cur_tok = top_id.view(B * K, 1)
    finished_pools: list[list[tuple[float, str]]] = [[] for _ in range(B)]

    for cpos in range(1, max_word_len + 1):
        step_role = torch.full((B * K, 1), 2, dtype=torch.long, device=device)
        step_widx = b_wi.unsqueeze(1)
        step_cidx = torch.full((B * K, 1), min(cpos - 1, MAX_CHAR_POS), dtype=torch.long, device=device)
        step_cum = b_cum.unsqueeze(1)
        step_wl = b_wl.unsqueeze(1)
        step_rc = torch.zeros((B * K, 1), dtype=torch.long, device=device)
        step_pos = b_pos.unsqueeze(1)
        step_valid = (~b_done).unsqueeze(1)

        b_valid = torch.cat([b_valid, step_valid], dim=1)
        b_pos = b_pos + (~b_done).long()
        b_mask = b_valid.unsqueeze(1).unsqueeze(2)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out_l, b_past = model(
                cur_tok, step_role, step_widx, step_cidx, step_cum, step_wl, step_rc,
                pos_ids=step_pos, attn_mask=b_mask, past_kvs=b_past, use_cache=True
            )
        lp = F.log_softmax(out_l[:, 0, :].float(), dim=-1)

        allowed_ids = [ENDROW_ID] + list(range(CHAR_BASE, VOCAB_SIZE))
        sub_lp = lp[:, allowed_ids].view(B, K, len(allowed_ids))
        prev_done = b_done.view(B, K)
        cand_scores = b_scores.view(B, K, 1) + sub_lp
        done_mask = prev_done.unsqueeze(2).expand_as(cand_scores)
        cand_scores = torch.where(done_mask, torch.full_like(cand_scores, -1e9), cand_scores)
        cand_scores[:, :, 0] = torch.where(prev_done, b_scores.view(B, K), cand_scores[:, :, 0])

        flat = cand_scores.view(B, -1)
        top_vals, top_idx = torch.topk(flat, k=K, dim=-1)
        beam_src = top_idx // len(allowed_ids)
        tok_rel = top_idx % len(allowed_ids)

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

        b_past = [(pk.index_select(0, gather_idx), pv.index_select(0, gather_idx)) for pk, pv in b_past]
        b_valid = b_valid.index_select(0, gather_idx)
        b_pos = b_pos.index_select(0, gather_idx)
        b_scores = top_vals.view(B * K)
        b_done = new_done
        b_seqs = new_seqs
        cur_tok = new_cur_tok
        if bool(b_done.all().item()):
            break

    out_beams: list[list[tuple[str, float]]] = []
    for i in range(B):
        best_map: dict[str, float] = {}
        for sc, w in finished_pools[i]:
            if w and (w not in best_map or sc > best_map[w]):
                best_map[w] = sc
        for k in range(K):
            bk = i * K + k
            w = "".join(id_to_char(t) for t in b_seqs[bk])
            sc = float(b_scores[bk].item()) - (0.0 if b_done[bk] else 5.0)
            if w and (w not in best_map or sc > best_map[w]):
                best_map[w] = sc
        ranked = sorted(best_map.items(), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", -99.0), ("b", -100.0)]
        out_beams.append(ranked)
    return out_beams


@torch.no_grad()
def predict_episodes_tta(
    model: AlignedCoTV2Transformer,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int = 64,
    beam_size: int = 4,
    tta: int = 1,
) -> tuple[list[tuple[str, str]], list[list[tuple[str, float]]]]:
    model.eval()
    n = len(episodes)
    agg_probs: list[dict[str, float]] = [{} for _ in range(n)]

    for t_idx in range(tta):
        rng = random.Random(777 + t_idx * 97)
        cur_eps = []
        for sup, q_in in episodes:
            s_copy = list(sup)
            if t_idx > 0:
                rng.shuffle(s_copy)
            if len(s_copy) > 12:
                s_copy = s_copy[:12]
            cur_eps.append((s_copy, q_in))

        beams_all: list[list[tuple[str, float]]] = []
        for start in range(0, n, batch_size):
            chunk = cur_eps[start : start + batch_size]
            beams_all.extend(predict_batch_cot_beams(model, chunk, device=device, amp_dtype=amp_dtype, beam_size=beam_size))

        for idx, ranked in enumerate(beams_all):
            for w, lp in ranked:
                p = math.exp(max(-40.0, min(0.0, lp)))
                agg_probs[idx][w] = agg_probs[idx].get(w, 0.0) + p

    preds: list[tuple[str, str]] = []
    fused_ranked: list[list[tuple[str, float]]] = []
    for i in range(n):
        items = sorted(agg_probs[i].items(), key=lambda x: -x[1])
        p1 = items[0][0]
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        preds.append((p1, p2))
        fused_ranked.append(items[:4])
    return preds, fused_ranked


def score_preds(targets: list[str], preds: list[tuple[str, str]]) -> dict[str, float | int]:
    n = len(targets)
    c1 = sum(1 for t, (a, _) in zip(targets, preds) if a and a == t)
    c2 = sum(1 for t, (a, b) in zip(targets, preds) if (a and a == t) or (b and b == t))
    return {"n": n, "hits_at_1": c1, "hits_at_2": c2, "acc_at_1": c1 / max(1, n), "acc_at_2": c2 / max(1, n)}


def run_kv_cache_unit_test(model: AlignedCoTV2Transformer, device: torch.device) -> None:
    model.eval()
    rng = random.Random(123)
    s1 = [rng.randint(18, 43) for _ in range(9)]
    s2 = [rng.randint(18, 43) for _ in range(14)]

    def _mk(arr):
        t = torch.tensor(arr, dtype=torch.long, device=device).unsqueeze(0)
        r = torch.ones_like(t)
        w = torch.zeros_like(t)
        c = torch.arange(len(arr), dtype=torch.long, device=device).unsqueeze(0) % MAX_CHAR_POS
        cm = torch.full_like(t, 5)
        wl = torch.full_like(t, 8)
        rc = torch.full_like(t, 3)
        return t, r, w, c, cm, wl, rc

    t1, r1, w1, c1, cm1, wl1, rc1 = _mk([BOS_ID] + s1)
    with torch.no_grad():
        ref_logits, _ = model(t1, r1, w1, c1, cm1, wl1, rc1, use_cache=False)

    L = 14
    tok = torch.zeros((2, L), dtype=torch.long, device=device)
    role = torch.zeros((2, L), dtype=torch.long, device=device)
    widx = torch.zeros((2, L), dtype=torch.long, device=device)
    cidx = torch.zeros((2, L), dtype=torch.long, device=device)
    cum = torch.zeros((2, L), dtype=torch.long, device=device)
    wl = torch.zeros((2, L), dtype=torch.long, device=device)
    rc = torch.zeros((2, L), dtype=torch.long, device=device)
    valid = torch.zeros((2, L), dtype=torch.bool, device=device)
    pos = torch.zeros((2, L), dtype=torch.long, device=device)

    p1 = [BOS_ID] + s1[:-1]
    p2 = [BOS_ID] + s2[:-1]
    off1 = L - len(p1)
    tok[0, off1:] = torch.tensor(p1, device=device)
    role[0, off1:] = 1
    cidx[0, off1:] = torch.arange(len(p1), device=device) % MAX_CHAR_POS
    cum[0, off1:] = 5
    wl[0, off1:] = 8
    rc[0, off1:] = 3
    valid[0, off1:] = True
    pos[0, off1:] = torch.arange(len(p1), device=device)

    tok[1, :] = torch.tensor(p2, device=device)
    role[1, :] = 1
    valid[1, :] = True
    pos[1, :] = torch.arange(len(p2), device=device)

    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(1)
    mask = causal & valid.unsqueeze(1).unsqueeze(2)
    with torch.no_grad():
        _, pkv = model(tok, role, widx, cidx, cum, wl, rc, pos_ids=pos, attn_mask=mask, use_cache=True)
        valid_dummy = torch.cat([valid, torch.tensor([[False], [True]], device=device)], dim=1)
        _, pkv2 = model(
            torch.tensor([[0], [s2[-1]]], device=device),
            torch.ones((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.zeros((2, 1), dtype=torch.long, device=device),
            torch.full((2, 1), 5, dtype=torch.long, device=device),
            torch.full((2, 1), 8, dtype=torch.long, device=device),
            torch.full((2, 1), 3, dtype=torch.long, device=device),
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
            torch.full((2, 1), len(p1) % MAX_CHAR_POS, dtype=torch.long, device=device),
            torch.full((2, 1), 5, dtype=torch.long, device=device),
            torch.full((2, 1), 8, dtype=torch.long, device=device),
            torch.full((2, 1), 3, dtype=torch.long, device=device),
            pos_ids=torch.tensor([[len(p1)], [len(p2) + 1]], device=device),
            attn_mask=valid_s2.unsqueeze(1).unsqueeze(2),
            past_kvs=pkv2,
            use_cache=True,
        )
    diff = float((ref_logits[0, -1] - step_logits[0, 0]).abs().max().item())
    assert diff < 1e-4, f"KV-cache left-pad mismatch: {diff}"
    print(f"Unit test PASSED: v2 KV-cache + wlen/revcidx max_diff={diff:.2e}", flush=True)


def locate_files(smoke: bool, fold: int) -> dict[str, Path]:
    local_proj = Path(__file__).resolve().parent.parent
    local_tr = local_proj / "task-3-datavidia-11-0" / "train.csv"
    local_te = local_proj / "task-3-datavidia-11-0" / "test.csv"
    local_fl = local_proj / "artifacts" / "evidence" / "folds_task_strat5_seed42.csv"
    if local_tr.exists() and local_fl.exists():
        return {
            "train": local_tr,
            "test": local_te,
            "folds": local_fl,
            "out_dir": local_proj / "artifacts" / "scratch" / (f"p01_v2_smoke_f{fold}" if smoke else f"p01_v2_local_f{fold}"),
        }
    if Path("/kaggle/input").exists() and any(Path("/kaggle/input").rglob("train.csv")):
        found: dict[str, Path] = {}
        for p in Path("/kaggle/input").rglob("*"):
            if p.name == "train.csv":
                found["train"] = p
            elif p.name == "test.csv":
                found["test"] = p
            elif p.name == "folds_task_strat5_seed42.csv":
                found["folds"] = p
        assert "train" in found and "folds" in found, f"Missing Kaggle inputs: {found}"
        found["out_dir"] = Path("/kaggle/working")
        return found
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
            return {"train": tr, "test": base / "test.csv", "folds": fl, "out_dir": Path(f"/content/out_p01_v2_f{fold}")}
    raise FileNotFoundError("Could not locate train.csv and folds_task_strat5_seed42.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--run-id", type=str, default="p01_v2_aligned_cot")
    parser.add_argument("--max-hours", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=24000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--d-ff", type=int, default=1408)
    parser.add_argument("--eval-every-sec", type=float, default=900.0)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--eval-full", action="store_true")
    parser.add_argument("--eval-tta", type=int, default=1)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--test-tta", type=int, default=1)
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "fp16", "bf16", "none"])
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if args.amp == "auto":
        if device.type == "cuda":
            cc_major = torch.cuda.get_device_capability(local_rank)[0]
            amp_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        else:
            amp_dtype = None
    elif args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = None
    use_scaler = (amp_dtype == torch.float16)

    t_global = time.time()
    torch.manual_seed(42 + args.fold + rank * 1009)
    np.random.seed(42 + args.fold + rank * 1009)
    random.seed(42 + args.fold + rank * 1009)

    paths = locate_files(smoke=args.smoke, fold=args.fold)
    out_dir = paths["out_dir"]
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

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
        args.d_model = 256
        args.n_heads = 4
        args.n_layers = 4
        args.d_ff = 640
        args.eval_batch_size = 8

    task_groups: dict[str, list[tuple[int, str, str]]] = {}
    for tid, ridx, inp, out in zip(train["task_id"], train["row_idx"], train["input"], train["output"]):
        task_groups.setdefault(tid, []).append((int(ridx), inp, out))
    for tid in task_groups:
        task_groups[tid].sort(key=lambda x: x[0])

    train_tids = sorted(folds_df.loc[folds_df["fold"] != args.fold, "task_id"].tolist())
    val_tids = sorted(folds_df.loc[folds_df["fold"] == args.fold, "task_id"].tolist())

    val_pilot_tids = val_tids[: (4 if args.smoke else 400)]
    val_episodes_2k, val_targets_2k = [], []
    for tid in val_pilot_tids:
        rows = task_groups[tid]
        sup = [(r[1], r[2]) for r in rows[:6]]
        for r in rows[8:]:
            val_episodes_2k.append((sup, r[1]))
            val_targets_2k.append(r[2].split(" ")[-1])

    raw_model = AlignedCoTV2Transformer(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff, dropout=0.05
    ).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())

    if is_main:
        print(
            f"{args.run_id} f{args.fold} | device={device} | world={world_size} | amp={amp_dtype} | "
            f"params={n_params:,} | train_tasks={len(train_tids)} | pilot_q={len(val_episodes_2k)}",
            flush=True,
        )
        run_kv_cache_unit_test(raw_model, device)

    start_step = 0
    best_acc2 = -1.0
    best_step = 0

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warmup = min(400, max(1, args.max_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        st = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(st["model"])
        if not args.eval_only and "optimizer" in st:
            optimizer.load_state_dict(st["optimizer"])
        if not args.eval_only and "scheduler" in st:
            scheduler.load_state_dict(st["scheduler"])
        start_step = int(st.get("step", 0))
        best_acc2 = float(st.get("fast_acc2", -1.0))
        best_step = int(st.get("best_step", start_step))
        if is_main:
            print(f"Resumed from {args.resume_ckpt} at step={start_step}, best_acc2={best_acc2:.5f}", flush=True)

    model: nn.Module = DDP(raw_model, device_ids=[local_rank], output_device=local_rank) if is_ddp else raw_model

    best_ckpt = out_dir / f"model_{args.run_id}_f{args.fold}.pt"
    latest_ckpt = out_dir / f"latest_{args.run_id}_f{args.fold}.pt"
    t_train = time.time()
    opt_step = start_step

    if not args.eval_only:
        rem_steps = max(1, args.max_steps - start_step)
        ds = AlignedCoTV2Dataset(
            train_tids, task_groups, samples_needed=rem_steps * args.grad_accum * args.batch_size + 64,
            seed=42 + args.fold * 131 + rank * 10007
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            num_workers=0 if args.smoke else 2,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_cot_v2,
        )

        last_val_t = t_train
        max_train_sec = args.max_hours * 3600.0
        run_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        model.train()

        for micro_idx, (tok, role, widx, cidx, cum, wl, rc, tgt_y, loss_w) in enumerate(loader, start=1):
            tok = tok.to(device, non_blocking=True)
            role = role.to(device, non_blocking=True)
            widx = widx.to(device, non_blocking=True)
            cidx = cidx.to(device, non_blocking=True)
            cum = cum.to(device, non_blocking=True)
            wl = wl.to(device, non_blocking=True)
            rc = rc.to(device, non_blocking=True)
            tgt_y = tgt_y.to(device, non_blocking=True)
            loss_w = loss_w.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, _ = model(tok, role, widx, cidx, cum, wl, rc, use_cache=False)
                ce = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tgt_y.view(-1), reduction="none", ignore_index=-100)
                w_flat = loss_w.view(-1)
                loss = (ce * w_flat).sum() / w_flat.sum().clamp(min=1.0)
                scaled = loss / args.grad_accum

            assert torch.isfinite(loss), f"Non-finite loss on rank {rank} micro {micro_idx}"
            scaler.scale(scaled).backward()
            run_loss += float(loss.detach().item())

            if micro_idx % args.grad_accum != 0:
                continue

            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            opt_step += 1

            if is_main and (opt_step == start_step + 1 or opt_step % 50 == 0):
                div = args.grad_accum if opt_step == start_step + 1 else 50 * args.grad_accum
                avg_l = run_loss / div
                run_loss = 0.0
                print(
                    f"Step {opt_step}/{args.max_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_train:.1f}s",
                    flush=True,
                )

            # Coordinate validation and stop cleanly across DDP ranks
            flags = torch.zeros((2,), dtype=torch.int32, device=device)
            if is_main:
                now = time.time()
                s_val = ((now - last_val_t) >= args.eval_every_sec) or (opt_step >= args.max_steps) or ((now - t_train) >= max_train_sec)
                s_stop = (opt_step >= args.max_steps) or ((now - t_train) >= max_train_sec)
                flags[0] = 1 if s_val else 0
                flags[1] = 1 if s_stop else 0
            if is_ddp:
                dist.broadcast(flags, src=0)

            should_val = bool(flags[0].item())
            should_stop = bool(flags[1].item())

            if should_val:
                if is_main:
                    last_val_t = time.time()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    fast_n = min(len(val_episodes_2k), 10 if args.smoke else 350)
                    t_v = time.time()
                    preds_fast, _ = predict_episodes_tta(
                        raw_model, val_episodes_2k[:fast_n], device=device, amp_dtype=amp_dtype,
                        batch_size=8 if args.smoke else args.eval_batch_size, beam_size=2, tta=1
                    )
                    m_fast = score_preds(val_targets_2k[:fast_n], preds_fast)
                    print(
                        f"  [VAL @ step {opt_step}, {time.time()-t_train:.0f}s] ({time.time()-t_v:.1f}s) "
                        f"n={m_fast['n']} Acc@1={m_fast['acc_at_1']:.5f} Acc@2={m_fast['acc_at_2']:.5f}",
                        flush=True,
                    )
                    ckpt_payload = {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "step": opt_step,
                        "best_step": best_step,
                        "fast_acc2": best_acc2,
                        "cfg": raw_model.cfg,
                        "args": vars(args),
                    }
                    torch.save(ckpt_payload, latest_ckpt)
                    if m_fast["acc_at_2"] >= best_acc2:
                        best_acc2 = float(m_fast["acc_at_2"])
                        best_step = opt_step
                        ckpt_payload["best_step"] = best_step
                        ckpt_payload["fast_acc2"] = best_acc2
                        torch.save(ckpt_payload, best_ckpt)
                        print(f"  -> Saved BEST checkpoint {best_ckpt} ({best_acc2:.5f})", flush=True)
                    raw_model.train()
                if is_ddp:
                    dist.barrier()

            if should_stop:
                if is_main:
                    print(f"Stopping at step {opt_step} (elapsed={time.time()-t_train:.1f}s)", flush=True)
                break

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return

    # Rank 0 post-training evaluation & submission export (single GPU, no NCCL watchdog risk)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if best_ckpt.exists() and not (args.eval_only and args.resume_ckpt):
        st = torch.load(best_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(st["model"])

    metrics: dict[str, Any] = {
        "run_id": f"{args.run_id}_f{args.fold}",
        "cfg": raw_model.cfg,
        "params": n_params,
        "best_step": best_step,
        "total_opt_steps": opt_step,
        "fast_val_acc2": best_acc2,
        "elapsed_sec": round(time.time() - t_global, 2),
    }

    if not args.skip_pilot:
        t_eval = time.time()
        preds_2k, _ = predict_episodes_tta(
            raw_model, val_episodes_2k, device=device, amp_dtype=amp_dtype,
            batch_size=8 if args.smoke else args.eval_batch_size, beam_size=4, tta=1
        )
        m_2k = score_preds(val_targets_2k, preds_2k)
        print(
            f"\n[FINAL PILOT n={m_2k['n']}] ({time.time()-t_eval:.1f}s) Acc@1={m_2k['acc_at_1']:.5f} Acc@2={m_2k['acc_at_2']:.5f}",
            flush=True,
        )
        np.save(out_dir / f"oof_{args.run_id}_f{args.fold}_2k.npy", np.array(preds_2k, dtype="<U64"))
        metrics["pilot_2k"] = m_2k

    if args.predict_test and not args.smoke and paths["test"].exists():
        te = pd.read_csv(paths["test"], keep_default_na=False)
        sup_by_task: dict[str, list[tuple[str, str]]] = {}
        for r in te[te["output"] != ""].itertuples(index=False):
            sup_by_task.setdefault(r.task_id, []).append((r.input, r.output))
        q_df = te[te["output"] == ""].copy()
        for tid in q_df["task_id"].unique():
            if tid not in sup_by_task and tid in task_groups:
                # TR* test tasks store their 13 labeled support rows in train.csv
                sup_by_task[tid] = [(inp, out) for _, inp, out in task_groups[tid]]
        missing = sorted({tid for tid in q_df["task_id"].unique() if tid not in sup_by_task})
        assert not missing, f"Missing support rows for test tasks: {missing[:5]}"
        te_eps = [(sup_by_task[r.task_id], r.input) for r in q_df.itertuples(index=False)]
        preds_te, beams_te = predict_episodes_tta(
            raw_model, te_eps, device=device, amp_dtype=amp_dtype,
            batch_size=args.eval_batch_size, beam_size=4, tta=args.test_tta
        )
        np.save(out_dir / f"test_{args.run_id}_f{args.fold}.npy", np.array(preds_te, dtype="<U64"))
        (out_dir / f"test_{args.run_id}_f{args.fold}_beams.json").write_text(json.dumps(beams_te), encoding="utf-8")
        sub = pd.DataFrame({
            "row_id": q_df["row_id"].values,
            "pred_1": [p[0] for p in preds_te],
            "pred_2": [p[1] for p in preds_te],
        })
        sub_path = out_dir / f"sub_{args.run_id}_f{args.fold}.csv"
        sub.to_csv(sub_path, index=False)
        print(f"Saved test submission {sub_path}: shape={sub.shape}", flush=True)
        (out_dir / f"metrics_{args.run_id}_f{args.fold}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.eval_full and not args.smoke:
        all_ep, all_tg = [], []
        for tid in val_tids:
            rows = task_groups[tid]
            sup = [(r[1], r[2]) for r in rows[:6]]
            for r in rows[8:]:
                all_ep.append((sup, r[1]))
                all_tg.append(r[2].split(" ")[-1])
        preds_full, beams_full = predict_episodes_tta(
            raw_model, all_ep, device=device, amp_dtype=amp_dtype,
            batch_size=args.eval_batch_size, beam_size=4, tta=args.eval_tta
        )
        m_full = score_preds(all_tg, preds_full)
        np.save(out_dir / f"oof_{args.run_id}_f{args.fold}.npy", np.array(preds_full, dtype="<U64"))
        (out_dir / f"oof_{args.run_id}_f{args.fold}_beams.json").write_text(json.dumps(beams_full), encoding="utf-8")
        metrics["full_val"] = m_full
        print(f"[FULL FOLD {args.fold} T* n={m_full['n']}] Acc@1={m_full['acc_at_1']:.5f} Acc@2={m_full['acc_at_2']:.5f}", flush=True)

        # Also score TR*-style (12 supports -> row 12) across 1,000 Fold-K tasks
        tr_ep, tr_tg = [], []
        for tid in val_tids[:1000]:
            rows = task_groups[tid]
            sup = [(r[1], r[2]) for r in rows[:12]]
            tr_ep.append((sup, rows[12][1]))
            tr_tg.append(rows[12][2].split(" ")[-1])
        preds_tr, _ = predict_episodes_tta(
            raw_model, tr_ep, device=device, amp_dtype=amp_dtype,
            batch_size=args.eval_batch_size, beam_size=4, tta=args.eval_tta
        )
        m_tr = score_preds(tr_tg, preds_tr)
        metrics["val_tr_1k"] = m_tr
        print(f"[FOLD {args.fold} TR* 1k] Acc@1={m_tr['acc_at_1']:.5f} Acc@2={m_tr['acc_at_2']:.5f}", flush=True)

    metrics["elapsed_sec"] = round(time.time() - t_global, 2)
    (out_dir / f"metrics_{args.run_id}_f{args.fold}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
