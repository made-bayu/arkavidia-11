from __future__ import annotations

import argparse
import datetime
import heapq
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
# 100% Pure Encoder-Only Vocabulary & Structural Coordinates (FAQ #5 & #11)
# Zero causal masking, zero autoregressive decoder, zero rule-operation search.
# ---------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
ROW_ID = 3
ENDROW_ID = 4
EQ_ID = 5
MASK_ID = 6
MAX_WORDS = 12
W_BASE = 7
CHAR_BASE = W_BASE + MAX_WORDS  # 19..44 ('a'..'z')
VOCAB_SIZE = CHAR_BASE + 26     # 45

MAX_CHAR_POS = 47
MAX_CUM_CHARS = 95
MAX_WLEN = 31
MAX_REV_CHAR = 31
MAX_OUT_SLOTS = 22
MAX_SEQ_LEN = 1408


def char_to_id(ch: str) -> int:
    o = ord(ch) - 97
    return (CHAR_BASE + o) if 0 <= o < 26 else CHAR_BASE


def id_to_char(tid: int) -> str:
    return chr(97 + tid - CHAR_BASE) if CHAR_BASE <= tid < VOCAB_SIZE else ""


def encode_observed_row(inp_sent: str, out_sent: str) -> tuple[list[int], ...]:
    """Encode a labeled support row (all input and output tokens visible)."""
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

        for j, ch in enumerate(wi):
            toks.append(char_to_id(ch))
            roles.append(1)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(min(cum + j, MAX_CUM_CHARS))
            wlens.append(wl)
            rcidxs.append(min(max(0, len(wi) - 1 - j), MAX_REV_CHAR))

        toks.append(EQ_ID)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wlens.append(wl)
        rcidxs.append(0)

        for j, ch in enumerate(wo):
            toks.append(char_to_id(ch))
            roles.append(2)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(cum_c)
            wlens.append(wl)
            rcidxs.append(0)

        cum += len(wi)

    toks.append(ENDROW_ID)
    roles.append(0)
    widxs.append(max(0, n_w - 1))
    cidxs.append(0)
    cums.append(min(cum, MAX_CUM_CHARS))
    wlens.append(0)
    rcidxs.append(0)
    return toks, roles, widxs, cidxs, cums, wlens, rcidxs


def encode_masked_query_row(
    inp_sent: str,
    out_sent: str | None = None,
    word_weight: float = 0.7,
    last_word_weight: float = 2.0,
    rng: random.Random | None = None,
    cmlm_prob: float = 0.0,
    cmlm_min_mask: float = 0.15,
    cmlm_max_mask: float = 0.90,
    cmlm_reveal_tail_prob: float = 0.75,
) -> tuple[
    list[int], list[int], list[int], list[int], list[int], list[int], list[int],
    list[int], list[float], int, int, int, list[tuple[int, int]], bool
]:
    """Encode a query row for 100%-masked Pass 0 or CMLM random partial-mask bidirectional training."""
    iws = inp_sent.split(" ")[:MAX_WORDS]
    ows = out_sent.split(" ")[:MAX_WORDS] if out_sent is not None else None
    n_w = len(iws)

    partial_mode = (ows is not None) and (rng is not None) and (cmlm_prob > 0.0) and (rng.random() < cmlm_prob)
    p_mask = rng.uniform(cmlm_min_mask, cmlm_max_mask) if partial_mode else 1.0
    reveal_tail = bool(partial_mode and rng.random() < cmlm_reveal_tail_prob)

    toks = [ROW_ID]
    roles = [0]
    widxs = [0]
    cidxs = [0]
    cums = [0]
    wlens = [0]
    rcidxs = [0]
    tgt_tok = [-100]
    loss_w = [0.0]

    eq_positions: list[int] = []
    eq_true_lens: list[int] = []
    word_spans: list[tuple[int, int]] = []
    last_slot_start = 0
    last_eq_pos = 0

    cum = 0
    for k, wi in enumerate(iws):
        is_last = k == (n_w - 1)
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
        tgt_tok.append(-100)
        loss_w.append(0.0)

        for j, ch in enumerate(wi):
            toks.append(char_to_id(ch))
            roles.append(1)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(min(cum + j, MAX_CUM_CHARS))
            wlens.append(wl)
            rcidxs.append(min(max(0, len(wi) - 1 - j), MAX_REV_CHAR))
            tgt_tok.append(-100)
            loss_w.append(0.0)

        eq_pos = len(toks)
        toks.append(EQ_ID)
        roles.append(0)
        widxs.append(k)
        cidxs.append(0)
        cums.append(cum_c)
        wlens.append(wl)
        rcidxs.append(0)
        tgt_tok.append(-100)
        loss_w.append(0.0)

        n_slots = MAX_OUT_SLOTS if is_last else min(MAX_OUT_SLOTS, max(14, len(wi) + 6))
        if ows is not None:
            wo = ows[k]
            lo = min(len(wo), n_slots - 1)
            eq_positions.append(eq_pos)
            eq_true_lens.append(max(1, min(len(wo), MAX_OUT_SLOTS)))
        else:
            wo = ""
            lo = 0

        slot_start_k = len(toks)
        word_spans.append((slot_start_k, n_slots))
        if is_last:
            last_eq_pos = eq_pos
            last_slot_start = slot_start_k

        masked_chars: set[int] | None = None
        if partial_mode and ows is not None and lo > 0:
            if not is_last and p_mask < 0.35 and rng.random() < 0.25:
                n_mask_c = 0
            else:
                n_mask_c = max(1, min(lo, int(round(p_mask * lo))))
            masked_chars = set(rng.sample(range(lo), n_mask_c)) if n_mask_c > 0 else set()

        cur_w = last_word_weight if is_last else word_weight
        for j in range(n_slots):
            tok_j = MASK_ID
            tgt_j = -100
            lw_j = 0.0
            if ows is not None:
                if j < lo:
                    ch_id = char_to_id(wo[j])
                    if masked_chars is None or (j in masked_chars):
                        tok_j = MASK_ID
                        tgt_j = ch_id
                        lw_j = cur_w
                    else:
                        tok_j = ch_id
                        tgt_j = -100
                        lw_j = 0.0
                else:
                    if reveal_tail:
                        tok_j = ENDROW_ID
                        tgt_j = -100
                        lw_j = 0.0
                    else:
                        tok_j = MASK_ID
                        tgt_j = ENDROW_ID
                        lw_j = cur_w if j == lo else 0.15 * cur_w

            toks.append(tok_j)
            roles.append(2)
            widxs.append(k)
            cidxs.append(min(j, MAX_CHAR_POS))
            cums.append(cum_c)
            wlens.append(wl)
            rcidxs.append(min(max(0, n_slots - 1 - j), MAX_REV_CHAR))
            tgt_tok.append(tgt_j)
            loss_w.append(lw_j)

        cum += len(wi)

    toks.append(ENDROW_ID)
    roles.append(0)
    widxs.append(max(0, n_w - 1))
    cidxs.append(0)
    cums.append(min(cum, MAX_CUM_CHARS))
    wlens.append(0)
    rcidxs.append(0)
    tgt_tok.append(-100)
    loss_w.append(0.0)

    return toks, roles, widxs, cidxs, cums, wlens, rcidxs, tgt_tok, loss_w, last_eq_pos, last_slot_start, MAX_OUT_SLOTS, word_spans, reveal_tail


def build_episode_tensors(
    supports: list[tuple[str, str]],
    q_in: str,
    q_out: str | None = None,
    rng: random.Random | None = None,
    cmlm_prob: float = 0.0,
    cmlm_min_mask: float = 0.15,
    cmlm_max_mask: float = 0.90,
    cmlm_reveal_tail_prob: float = 0.75,
) -> tuple[Any, ...]:
    sup_seqs = [encode_observed_row(si, so) for si, so in supports]
    q_pack = encode_masked_query_row(
        q_in,
        q_out,
        rng=rng,
        cmlm_prob=cmlm_prob,
        cmlm_min_mask=cmlm_min_mask,
        cmlm_max_mask=cmlm_max_mask,
        cmlm_reveal_tail_prob=cmlm_reveal_tail_prob,
    )
    qt, qr, qw, qc, qcm, qwl, qrc, qtgt, qlw, q_eq_pos, q_slot_start, q_slots, word_spans, reveal_tail = q_pack

    max_sup_budget = MAX_SEQ_LEN - 1 - len(qt)
    kept = []
    cur_len = 0
    for seq in reversed(sup_seqs):
        if cur_len + len(seq[0]) <= max_sup_budget:
            kept.append(seq)
            cur_len += len(seq[0])
    kept.reverse()

    toks, roles, widxs, cidxs, cums, wlens, rcidxs = [BOS_ID], [0], [0], [0], [0], [0], [0]
    tgt_tok = [-100]
    loss_w = [0.0]
    for st, sr, sw, sc, scum, swl, src in kept:
        toks.extend(st)
        roles.extend(sr)
        widxs.extend(sw)
        cidxs.extend(sc)
        cums.extend(scum)
        wlens.extend(swl)
        rcidxs.extend(src)
        tgt_tok.extend([-100] * len(st))
        loss_w.extend([0.0] * len(st))

    q_offset = len(toks)
    toks.extend(qt)
    roles.extend(qr)
    widxs.extend(qw)
    cidxs.extend(qc)
    cums.extend(qcm)
    wlens.extend(qwl)
    rcidxs.extend(qrc)
    tgt_tok.extend(qtgt)
    loss_w.extend(qlw)

    q_word_spans = [(q_offset + s, ns) for (s, ns) in word_spans if q_offset + s + ns <= MAX_SEQ_LEN]
    # Disable len_head loss when ENDROW_ID tail is already visible to prevent trivial length shortcutting
    len_target = 0 if (q_out is None or reveal_tail) else max(1, min(len(q_out.split(" ")[-1]), MAX_OUT_SLOTS))
    return (
        toks[:MAX_SEQ_LEN],
        roles[:MAX_SEQ_LEN],
        widxs[:MAX_SEQ_LEN],
        cidxs[:MAX_SEQ_LEN],
        cums[:MAX_SEQ_LEN],
        wlens[:MAX_SEQ_LEN],
        rcidxs[:MAX_SEQ_LEN],
        tgt_tok[:MAX_SEQ_LEN],
        loss_w[:MAX_SEQ_LEN],
        q_offset + q_eq_pos,
        q_offset + q_slot_start,
        len_target,
        q_word_spans,
    )


class EncoderOnlyDataset(IterableDataset):
    def __init__(
        self,
        task_ids: list[str],
        task_groups: dict[str, list[tuple[int, str, str]]],
        samples_needed: int,
        seed: int = 42,
        cmlm_prob: float = 0.0,
        cmlm_min_mask: float = 0.15,
        cmlm_max_mask: float = 0.90,
        cmlm_reveal_tail_prob: float = 0.75,
    ) -> None:
        super().__init__()
        self.task_ids = task_ids
        self.task_groups = task_groups
        self.samples_needed = samples_needed
        self.seed = seed
        self.cmlm_prob = cmlm_prob
        self.cmlm_min_mask = cmlm_min_mask
        self.cmlm_max_mask = cmlm_max_mask
        self.cmlm_reveal_tail_prob = cmlm_reveal_tail_prob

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
                k = rng.randint(7, min(10, n_rows - 1))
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

            supports = [(rows[si][1], rows[si][2]) for si in sup_idx]
            yield build_episode_tensors(
                supports,
                q_in,
                q_out,
                rng=rng,
                cmlm_prob=self.cmlm_prob,
                cmlm_min_mask=self.cmlm_min_mask,
                cmlm_max_mask=self.cmlm_max_mask,
                cmlm_reveal_tail_prob=self.cmlm_reveal_tail_prob,
            )


def collate_encoder_batch(batch):
    B = len(batch)
    L = max(len(b[0]) for b in batch)
    tok = torch.zeros((B, L), dtype=torch.long)
    role = torch.zeros((B, L), dtype=torch.long)
    widx = torch.zeros((B, L), dtype=torch.long)
    cidx = torch.zeros((B, L), dtype=torch.long)
    cum = torch.zeros((B, L), dtype=torch.long)
    wl = torch.zeros((B, L), dtype=torch.long)
    rc = torch.zeros((B, L), dtype=torch.long)
    tgt_y = torch.full((B, L), -100, dtype=torch.long)
    loss_w = torch.zeros((B, L), dtype=torch.float32)
    eq_pos = torch.zeros((B,), dtype=torch.long)
    len_tgt = torch.zeros((B,), dtype=torch.long)

    for i, b in enumerate(batch):
        m = len(b[0])
        tok[i, :m] = torch.tensor(b[0], dtype=torch.long)
        role[i, :m] = torch.tensor(b[1], dtype=torch.long)
        widx[i, :m] = torch.tensor(b[2], dtype=torch.long)
        cidx[i, :m] = torch.tensor(b[3], dtype=torch.long)
        cum[i, :m] = torch.tensor(b[4], dtype=torch.long)
        wl[i, :m] = torch.tensor(b[5], dtype=torch.long)
        rc[i, :m] = torch.tensor(b[6], dtype=torch.long)
        tgt_y[i, :m] = torch.tensor(b[7], dtype=torch.long)
        loss_w[i, :m] = torch.tensor(b[8], dtype=torch.float32)
        eq_pos[i] = min(b[9], m - 1)
        len_tgt[i] = b[11]

    return tok, role, widx, cidx, cum, wl, rc, tgt_y, loss_w, eq_pos, len_tgt


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 2560, base: float = 10000.0) -> None:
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


class BidirectionalSelfAttention(nn.Module):
    """Pure bidirectional self-attention (is_causal=False, no causal or decoder mask)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, pos_ids: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q = rope.apply_rotary(qkv[:, :, 0].transpose(1, 2), pos_ids)
        k = rope.apply_rotary(qkv[:, :, 1].transpose(1, 2), pos_ids)
        v = qkv[:, :, 2].transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask, dropout_p=drop_p, is_causal=False)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, pos_ids: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), rope=rope, pos_ids=pos_ids, key_mask=key_mask))
        x = x + self.ffn(self.norm2(x))
        return x


class AlignedBidirectionalEncoder(nn.Module):
    """100% Encoder-Only Transformer (zero decoder, zero causal masking, zero cross-attention)."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 10,
        d_ff: int = 1408,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.cfg = {"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff, "dropout": dropout}
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        self.widx_emb = nn.Embedding(MAX_WORDS, d_model)
        self.cidx_emb = nn.Embedding(MAX_CHAR_POS + 1, d_model)
        self.cum_emb = nn.Embedding(MAX_CUM_CHARS + 1, d_model)
        self.wl_emb = nn.Embedding(MAX_WLEN + 1, d_model)
        self.rc_emb = nn.Embedding(MAX_REV_CHAR + 1, d_model)
        self.emb_drop = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(d_model // n_heads, max_len=2560)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.mlm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.len_head = nn.Linear(d_model, MAX_OUT_SLOTS + 1, bias=False)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = tok.shape
        pos_ids = torch.arange(T, device=tok.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        key_mask = (tok != PAD_ID).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T) bool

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
        for blk in self.blocks:
            x = blk(x, self.rope, pos_ids, key_mask)
        h = self.norm_f(x)
        return self.mlm_head(h), self.len_head(h)


def _exact_topk_for_length(slot_logp: np.ndarray, L: int, top_k: int = 6) -> list[tuple[float, str]]:
    """Return exact top-K strings of length L from independent per-slot log-probs via A* search."""
    top_chars = []
    for t in range(L):
        order = np.argsort(-slot_logp[t, CHAR_BASE:VOCAB_SIZE])[:4]
        top_chars.append([(float(slot_logp[t, CHAR_BASE + c]), chr(97 + int(c))) for c in order])

    max_tail = np.zeros(L + 1, dtype=np.float64)
    for t in range(L - 1, -1, -1):
        max_tail[t] = max_tail[t + 1] + top_chars[t][0][0]

    init_g = sum(top_chars[t][0][0] for t in range(L))
    start_idx = (0,) * L
    pq = [(-init_g, start_idx)]
    seen = {start_idx}
    out: list[tuple[float, str]] = []
    while pq and len(out) < top_k:
        neg_sc, idxs = heapq.heappop(pq)
        w = "".join(top_chars[t][idxs[t]][1] for t in range(L))
        out.append((-neg_sc, w))
        for t in range(L):
            if idxs[t] + 1 < len(top_chars[t]):
                nxt = list(idxs)
                nxt[t] += 1
                nt = tuple(nxt)
                if nt not in seen:
                    seen.add(nt)
                    delta = top_chars[t][nt[t]][0] - top_chars[t][idxs[t]][0]
                    heapq.heappush(pq, (neg_sc - delta, nt))
    return out


@torch.no_grad()
def predict_batch_encoder_beams(
    model: AlignedBidirectionalEncoder,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    beam_size: int = 6,
    refine_steps: int = 1,
    refine_len_beam: int = 2,
    refine_blend: float = 0.75,
) -> list[list[tuple[str, float]]]:
    use_amp = amp_dtype is not None
    B = len(episodes)
    packs = [build_episode_tensors(sup, q_in, None) for sup, q_in in episodes]
    L_max = max(len(p[0]) for p in packs)

    tok = torch.zeros((B, L_max), dtype=torch.long, device=device)
    role = torch.zeros((B, L_max), dtype=torch.long, device=device)
    widx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cidx = torch.zeros((B, L_max), dtype=torch.long, device=device)
    cum = torch.zeros((B, L_max), dtype=torch.long, device=device)
    wl = torch.zeros((B, L_max), dtype=torch.long, device=device)
    rc = torch.zeros((B, L_max), dtype=torch.long, device=device)

    for i, p in enumerate(packs):
        lp = len(p[0])
        tok[i, :lp] = torch.tensor(p[0], dtype=torch.long, device=device)
        role[i, :lp] = torch.tensor(p[1], dtype=torch.long, device=device)
        widx[i, :lp] = torch.tensor(p[2], dtype=torch.long, device=device)
        cidx[i, :lp] = torch.tensor(p[3], dtype=torch.long, device=device)
        cum[i, :lp] = torch.tensor(p[4], dtype=torch.long, device=device)
        wl[i, :lp] = torch.tensor(p[5], dtype=torch.long, device=device)
        rc[i, :lp] = torch.tensor(p[6], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        mlm_logits, len_logits = model(tok, role, widx, cidx, cum, wl, rc)

    mlm_lp = F.log_softmax(mlm_logits.float(), dim=-1).cpu().numpy()
    len_lp = F.log_softmax(len_logits.float()[:, :, 1:], dim=-1).cpu().numpy()  # idx 0 -> len 1

    per_item_lens: list[list[tuple[float, int, float]]] = []
    for i, p in enumerate(packs):
        eq_pos = p[9]
        slot_start = p[10]
        slot_lp = mlm_lp[i, slot_start : slot_start + MAX_OUT_SLOTS]
        l_lp = len_lp[i, eq_pos]

        len_scores = []
        for L in range(1, MAX_OUT_SLOTS):
            end_lp = float(slot_lp[L, ENDROW_ID])
            len_scores.append((0.65 * float(l_lp[L - 1]) + 0.65 * end_lp, L, end_lp))
        len_scores.sort(key=lambda x: -x[0])
        per_item_lens.append(len_scores)

    refined_maps: list[dict[int, np.ndarray]] = [{} for _ in range(B)]
    if refine_steps >= 2:
        hyps: list[dict[str, Any]] = []
        for i, p in enumerate(packs):
            slot_start = p[10]
            word_spans = p[12]
            prev_spans = word_spans[:-1] if len(word_spans) > 1 else []
            len_scores = per_item_lens[i]

            base_prev = []
            for ps, ns in prev_spans:
                plp = mlm_lp[i, ps : ps + ns].copy()
                arg_t = np.argmax(plp, axis=-1)
                end_hits = [j for j in range(1, ns) if int(arg_t[j]) == ENDROW_ID]
                lp_est = end_hits[0] if end_hits else max(1, min(ns - 1, int((arg_t >= CHAR_BASE).sum())))
                base_prev.append((ps, ns, lp_est, plp))

            chosen_ls = [len_scores[0][1]]
            for kl in range(1, min(refine_len_beam, len(len_scores))):
                if (len_scores[0][0] - len_scores[kl][0]) <= 3.5:
                    chosen_ls.append(len_scores[kl][1])

            for L in chosen_ls:
                hyps.append({
                    "parent_i": i,
                    "L": L,
                    "last_start": slot_start,
                    "last_lp": mlm_lp[i, slot_start : slot_start + L].copy(),
                    "prev_states": [[ps, ns, lp_est, plp.copy()] for ps, ns, lp_est, plp in base_prev],
                })

        if hyps:
            p_idx_t = torch.tensor([h["parent_i"] for h in hyps], dtype=torch.long, device=device)
            tok_base = tok[p_idx_t].cpu().numpy()
            role_r = role[p_idx_t]
            widx_r = widx[p_idx_t]
            cidx_r = cidx[p_idx_t]
            cum_r = cum[p_idx_t]
            wl_r = wl[p_idx_t]
            rc_r = rc[p_idx_t]

            for step_r in range(1, refine_steps):
                mask_frac = 1.0 - float(step_r) / float(refine_steps)
                tok_np = tok_base.copy()
                hyp_masks: list[tuple[list[int], list[tuple[int, np.ndarray, list[int]]]]] = []

                for hi, h in enumerate(hyps):
                    prev_rec: list[tuple[int, np.ndarray, list[int]]] = []
                    for st_prev in h["prev_states"]:
                        ps, ns, lp_est, plp = st_prev
                        tok_np[hi, ps + lp_est : ps + ns] = ENDROW_ID
                        char_scores = plp[:lp_est, CHAR_BASE:VOCAB_SIZE]
                        best_c = np.argmax(char_scores, axis=-1) + CHAR_BASE
                        conf_c = np.max(char_scores, axis=-1)
                        n_keep_p = min(lp_est, max(0, int(round((1.0 - mask_frac) * lp_est))))
                        keep_order = np.argsort(-conf_c)
                        kept_p = set(int(j) for j in keep_order[:n_keep_p])
                        masked_p: list[int] = []
                        for j in range(lp_est):
                            if j in kept_p:
                                tok_np[hi, ps + j] = int(best_c[j])
                            else:
                                tok_np[hi, ps + j] = MASK_ID
                                masked_p.append(j)
                        prev_rec.append((ps, plp, masked_p))

                    L = h["L"]
                    ls = h["last_start"]
                    tok_np[hi, ls + L : ls + MAX_OUT_SLOTS] = ENDROW_ID
                    c_scores = h["last_lp"][:L, CHAR_BASE:VOCAB_SIZE]
                    best_c = np.argmax(c_scores, axis=-1) + CHAR_BASE
                    conf_c = np.max(c_scores, axis=-1)
                    n_keep = min(L - 1, max(0, int(round((1.0 - mask_frac) * L))))
                    keep_order = np.argsort(-conf_c)
                    kept_l = set(int(j) for j in keep_order[:n_keep])
                    masked_l: list[int] = []
                    for j in range(L):
                        if j in kept_l:
                            tok_np[hi, ls + j] = int(best_c[j])
                        else:
                            tok_np[hi, ls + j] = MASK_ID
                            masked_l.append(j)
                    hyp_masks.append((masked_l, prev_rec))

                tok_r = torch.from_numpy(tok_np).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mlm_ref, _ = model(tok_r, role_r, widx_r, cidx_r, cum_r, wl_r, rc_r)
                ref_lp = F.log_softmax(mlm_ref.float(), dim=-1).cpu().numpy()

                for hi, (h, (masked_l, prev_rec)) in enumerate(zip(hyps, hyp_masks)):
                    ls = h["last_start"]
                    for j in masked_l:
                        h["last_lp"][j] = ref_lp[hi, ls + j]
                    for ps, plp, masked_p in prev_rec:
                        for j in masked_p:
                            plp[j] = ref_lp[hi, ps + j]

            for h in hyps:
                i = h["parent_i"]
                L = h["L"]
                ls = h["last_start"]
                pass0_sub = mlm_lp[i, ls : ls + L]
                refined_maps[i][L] = (1.0 - refine_blend) * pass0_sub + refine_blend * h["last_lp"]

    results: list[list[tuple[str, float]]] = []
    for i, p in enumerate(packs):
        slot_start = p[10]
        slot_lp = mlm_lp[i, slot_start : slot_start + MAX_OUT_SLOTS]
        len_scores = per_item_lens[i]
        rmap = refined_maps[i]

        pool: dict[str, float] = {}
        for l_sc, L, _ in len_scores[:6]:
            slp = rmap.get(L, slot_lp)
            for w_sc, w in _exact_topk_for_length(slp, L, top_k=beam_size):
                tot = l_sc + w_sc
                if w not in pool or tot > pool[w]:
                    pool[w] = tot

        items = sorted(pool.items(), key=lambda x: -x[1])[:beam_size]
        if not items:
            results.append([("a", 0.5), ("b", 0.1)])
            continue
        # Convert log-probs into normalized probability masses
        max_sc = items[0][1]
        exps = [(w, math.exp(max(-40.0, sc - max_sc))) for w, sc in items]
        # Keep true probability estimate capped in (0, 1]
        norm_items = [(w, min(1.0, math.exp(max(-40.0, sc)))) for w, sc in items]
        if norm_items[0][1] < 1e-4:
            s_ex = sum(e for _, e in exps)
            norm_items = [(w, e / max(1e-9, s_ex)) for w, e in exps]
        results.append(norm_items)
    return results


@torch.no_grad()
def predict_episodes_tta(
    model: AlignedBidirectionalEncoder,
    episodes: list[tuple[list[tuple[str, str]], str]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int = 32,
    beam_size: int = 6,
    tta: int = 5,
    refine_steps: int = 1,
    refine_len_beam: int = 2,
    refine_blend: float = 0.75,
) -> tuple[list[tuple[str, str]], list[list[tuple[str, float]]]]:
    model.eval()
    n = len(episodes)
    agg_scores: list[dict[str, float]] = [{} for _ in range(n)]

    for t in range(tta):
        rng = random.Random(1000 + t)
        tta_eps = []
        for sup, q_in in episodes:
            s2 = list(sup)
            if t > 0:
                rng.shuffle(s2)
            if len(s2) > 10:
                s2 = s2[:10]
            tta_eps.append((s2, q_in))

        order = sorted(range(n), key=lambda idx: sum(len(s[0]) + len(s[1]) for s in tta_eps[idx][0]) + len(tta_eps[idx][1]))
        for start in range(0, n, batch_size):
            chunk_idx = order[start : start + batch_size]
            chunk_eps = [tta_eps[j] for j in chunk_idx]
            beams = predict_batch_encoder_beams(
                model,
                chunk_eps,
                device=device,
                amp_dtype=amp_dtype,
                beam_size=beam_size,
                refine_steps=refine_steps,
                refine_len_beam=refine_len_beam,
                refine_blend=refine_blend,
            )
            for j, bm in zip(chunk_idx, beams):
                d = agg_scores[j]
                for w, p in bm:
                    d[w] = d.get(w, 0.0) + p

    preds: list[tuple[str, str]] = []
    top_beams: list[list[tuple[str, float]]] = []
    for i, d in enumerate(agg_scores):
        in_last = episodes[i][1].split(" ")[-1]
        items = sorted([(w, sc) for w, sc in d.items() if w and w != in_last], key=lambda x: -x[1])
        if not items:
            items = sorted(d.items(), key=lambda x: -x[1])
        p1 = items[0][0] if items else "a"
        p2 = items[1][0] if len(items) > 1 else ("b" if p1 == "a" else "a")
        if p2 == p1:
            p2 = "b" if p1 == "a" else "a"
        preds.append((p1, p2))
        top_beams.append(items[:beam_size])
    return preds, top_beams


def score_preds(targets: list[str], preds: list[tuple[str, str]]) -> dict[str, Any]:
    n = len(targets)
    h1 = sum(1 for t, (a, _) in zip(targets, preds) if t == a)
    h2 = sum(1 for t, (a, b) in zip(targets, preds) if t == a or t == b)
    return {"n": n, "hits_at_1": h1, "hits_at_2": h2, "acc_at_1": h1 / max(1, n), "acc_at_2": h2 / max(1, n)}


def run_bidirectional_unit_test(model: AlignedBidirectionalEncoder, device: torch.device) -> None:
    """Verify exact padding invariance and strictly bidirectional (non-causal) information flow."""
    model.eval()
    B, T = 2, 16
    tok = torch.randint(CHAR_BASE, VOCAB_SIZE, (B, T), device=device)
    tok[:, 10:] = PAD_ID
    role = torch.ones((B, T), dtype=torch.long, device=device)
    widx = torch.zeros((B, T), dtype=torch.long, device=device)
    cidx = torch.arange(T, device=device).unsqueeze(0).expand(B, T).clone()
    cum = torch.zeros((B, T), dtype=torch.long, device=device)
    wl = torch.full((B, T), 5, dtype=torch.long, device=device)
    rc = torch.zeros((B, T), dtype=torch.long, device=device)

    with torch.no_grad():
        out_pad, _ = model(tok, role, widx, cidx, cum, wl, rc)
        out_trim, _ = model(tok[:, :10], role[:, :10], widx[:, :10], cidx[:, :10], cum[:, :10], wl[:, :10], rc[:, :10])
        diff = float((out_pad[:, :10] - out_trim).abs().max().item())
        assert diff < 1e-4, f"Padding leak in bidirectional attention: {diff}"

        # Verify token at position 0 attends bidirectionally to position 9 (proves zero causal mask)
        tok2 = tok[:, :10].clone()
        tok2[:, 9] = (tok2[:, 9] - CHAR_BASE + 1) % 26 + CHAR_BASE
        out_mut, _ = model(tok2, role[:, :10], widx[:, :10], cidx[:, :10], cum[:, :10], wl[:, :10], rc[:, :10])
        bidir_delta = float((out_trim[:, 0] - out_mut[:, 0]).abs().max().item())
        assert bidir_delta > 1e-6, "Attention appears causal instead of bidirectional!"

        # Verify CMLM partial masking & multi-pass Mask-Predict inference cleanly
        test_rng = random.Random(7)
        pack_cmlm = build_episode_tensors(
            [("kata satu", "taka tasu"), ("baju biru", "juba urib")],
            "matahari terbit",
            "irahatam tibret",
            rng=test_rng,
            cmlm_prob=1.0,
            cmlm_reveal_tail_prob=1.0,
        )
        assert pack_cmlm[11] == 0, "Tail-revealed CMLM episode must disable len_target to prevent leakage!"
        assert MASK_ID in pack_cmlm[0] and ENDROW_ID in pack_cmlm[0], "CMLM episode must include masked & unmasked tokens!"
        bm_ref = predict_batch_encoder_beams(
            model,
            [([("kata satu", "taka tasu")], "matahari terbit")],
            device=device,
            amp_dtype=None,
            beam_size=6,
            refine_steps=3,
            refine_len_beam=2,
        )
        assert len(bm_ref) == 1 and len(bm_ref[0]) >= 2, f"Mask-Predict beam output invalid: {bm_ref}"

    # Verify all parameters receive non-None grads even when len_tgt == 0 (DDP safety check)
    model.train()
    model.zero_grad(set_to_none=True)
    m_l, l_l = model(tok[:, :10], role[:, :10], widx[:, :10], cidx[:, :10], cum[:, :10], wl[:, :10], rc[:, :10])
    dummy_loss = 0.0 * m_l.sum() + 0.0 * l_l[:, 0].sum()
    dummy_loss.backward()
    missing_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, f"Missing gradients for DDP: {missing_grads}"
    model.zero_grad(set_to_none=True)
    print(f"Unit test PASSED: pure bidirectional + CMLM Mask-Predict | pad_diff={diff:.2e} | rev_attn_delta={bidir_delta:.2e}", flush=True)


def locate_files(smoke: bool, fold: int, data_dir_arg: str = "", out_dir_arg: str = "") -> dict[str, Path]:
    if data_dir_arg:
        dd = Path(data_dir_arg)
        tr = dd / "train.csv"
        te = dd / "test.csv"
        fl = dd / "folds_task_strat5_seed42.csv"
        assert tr.exists() and fl.exists(), f"Missing train.csv or folds_task_strat5_seed42.csv in {dd}"
        od = Path(out_dir_arg) if out_dir_arg else Path(f"/content/out_enc_f{fold}")
        return {"train": tr, "test": te, "folds": fl, "out_dir": od}
    local_proj = Path(__file__).resolve().parent.parent
    local_tr = local_proj / "task-3-datavidia-11-0" / "train.csv"
    local_te = local_proj / "task-3-datavidia-11-0" / "test.csv"
    local_fl = local_proj / "artifacts" / "evidence" / "folds_task_strat5_seed42.csv"
    if local_tr.exists() and local_fl.exists():
        od = Path(out_dir_arg) if out_dir_arg else (local_proj / "artifacts" / "scratch" / (f"enc_smoke_f{fold}" if smoke else f"enc_local_f{fold}"))
        return {
            "train": local_tr,
            "test": local_te,
            "folds": local_fl,
            "out_dir": od,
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
        found["out_dir"] = Path(out_dir_arg) if out_dir_arg else Path("/kaggle/working")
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
            od = Path(out_dir_arg) if out_dir_arg else Path(f"/content/out_enc_f{fold}")
            return {"train": tr, "test": base / "test.csv", "folds": fl, "out_dir": od}
    raise FileNotFoundError("Could not locate train.csv and folds_task_strat5_seed42.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--run-id", type=str, default="enc_only_v1")
    parser.add_argument("--max-hours", type=float, default=3.8)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=10)
    parser.add_argument("--d-ff", type=int, default=1408)
    parser.add_argument("--eval-every-sec", type=float, default=900.0)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--eval-full", action="store_true")
    parser.add_argument("--eval-tta", type=int, default=3)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--test-tta", type=int, default=5)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--cmlm-prob", type=float, default=0.0, help="Fraction of training episodes using uniform partial CMLM masking")
    parser.add_argument("--cmlm-min-mask", type=float, default=0.15)
    parser.add_argument("--cmlm-max-mask", type=float, default=0.90)
    parser.add_argument("--cmlm-reveal-tail-prob", type=float, default=0.75)
    parser.add_argument("--refine-steps", type=int, default=1, help="Iterative Mask-Predict passes at inference (>=2 enables unmasking)")
    parser.add_argument("--refine-len-beam", type=int, default=2, help="Top length hypotheses refined in parallel per query")
    parser.add_argument("--refine-blend", type=float, default=0.75, help="Weight on refined Mask-Predict slot log-probs vs Pass 0")
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--warmstart-ckpt", type=str, default="", help="Load model weights only and reset step/optimizer for CMLM training")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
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
            cap = torch.cuda.get_device_capability(local_rank)
            amp_dtype = torch.bfloat16 if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        else:
            amp_dtype = None
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    elif args.amp == "bf16":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    seed = 42 + args.fold + 100 * rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    paths = locate_files(args.smoke, args.fold, data_dir_arg=args.data_dir, out_dir_arg=args.out_dir)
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
        args.n_layers = 2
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

    raw_model = AlignedBidirectionalEncoder(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff, dropout=0.05
    ).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())

    if is_main:
        print(
            f"{args.run_id} f{args.fold} | device={device} | world={world_size} | amp={amp_dtype} | "
            f"params={n_params:,} | train_tasks={len(train_tids)} | pilot_q={len(val_episodes_2k)}",
            flush=True,
        )
        run_bidirectional_unit_test(raw_model, device)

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

    best_ckpt = out_dir / f"model_{args.run_id}_f{args.fold}.pt"
    latest_ckpt = out_dir / f"latest_{args.run_id}_f{args.fold}.pt"

    if args.auto_resume and not args.resume_ckpt:
        if latest_ckpt.exists():
            args.resume_ckpt = str(latest_ckpt)
        elif best_ckpt.exists():
            args.resume_ckpt = str(best_ckpt)

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        start_step = int(ck.get("step", 0))
        if not args.eval_only and "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            for g in optimizer.param_groups:
                g["lr"] = args.lr * lr_lambda(start_step)
        scheduler.last_epoch = start_step
        best_acc2 = float(ck.get("best_acc2", ck.get("fast_acc2", -1.0)))
        best_step = int(ck.get("best_step", start_step))
        if is_main:
            print(f"Resumed from {args.resume_ckpt} at step={start_step}, best_acc2={best_acc2:.5f}", flush=True)
    elif args.warmstart_ckpt and Path(args.warmstart_ckpt).exists():
        ck = torch.load(args.warmstart_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        if is_main:
            print(f"Warm-started model weights from {args.warmstart_ckpt} (step reset 0 -> CMLM schedule)", flush=True)

    train_model: nn.Module = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model
    t_global = time.time()
    opt_step = start_step

    if not args.eval_only:
        samples_per_step = args.batch_size * args.grad_accum
        rem_steps = max(1, args.max_steps - start_step)
        ds = EncoderOnlyDataset(
            train_tids,
            task_groups,
            samples_needed=rem_steps * samples_per_step + 100,
            seed=seed,
            cmlm_prob=args.cmlm_prob,
            cmlm_min_mask=args.cmlm_min_mask,
            cmlm_max_mask=args.cmlm_max_mask,
            cmlm_reveal_tail_prob=args.cmlm_reveal_tail_prob,
        )
        dl = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_encoder_batch, num_workers=0 if args.smoke else 2)

        t_train_start = time.time()
        last_eval_t = t_train_start
        max_sec = args.max_hours * 3600.0
        accum_cnt = 0
        running_loss = 0.0
        log_steps = 0
        optimizer.zero_grad(set_to_none=True)
        flags = torch.zeros(2, dtype=torch.long, device=device)

        for batch in dl:
            tok, role, widx, cidx, cum, wl, rc, tgt_y, loss_w, eq_pos, len_tgt = [x.to(device) for x in batch]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                mlm_logits, len_logits = train_model(tok, role, widx, cidx, cum, wl, rc)
                flat_l = F.cross_entropy(mlm_logits.view(-1, VOCAB_SIZE), tgt_y.view(-1), ignore_index=-100, reduction="none")
                flat_w = loss_w.view(-1)
                mlm_loss = (flat_l * flat_w).sum() / flat_w.sum().clamp(min=1.0)

                b_idx = torch.arange(tok.shape[0], device=device)
                eq_logits = len_logits[b_idx, eq_pos]
                # Keep mlm_head and len_head in the graph every micro-batch for PyTorch DDP reducer sync
                len_loss = F.cross_entropy(eq_logits, len_tgt.clamp(min=0, max=MAX_OUT_SLOTS), ignore_index=0) if (len_tgt > 0).any() else (0.0 * eq_logits.sum())
                loss = mlm_loss + 0.0 * mlm_logits.sum() + 0.35 * len_loss
                scaled = loss / args.grad_accum

            scaler.scale(scaled).backward()
            running_loss += float(loss.item())
            accum_cnt += 1

            if accum_cnt == args.grad_accum:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                opt_step += 1
                log_steps += 1

                if is_main and (opt_step == start_step + 1 or opt_step % 50 == 0 or opt_step >= args.max_steps):
                    avg_l = running_loss / max(1, log_steps * args.grad_accum)
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"Step {opt_step}/{args.max_steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | elapsed={time.time()-t_train_start:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    log_steps = 0

                now = time.time()
                if is_main:
                    do_eval_i = int(
                        (not args.smoke)
                        and (
                            (now - last_eval_t >= args.eval_every_sec)
                            or (opt_step >= args.max_steps)
                            or (now - t_train_start >= max_sec)
                        )
                    )
                    do_stop_i = int((opt_step >= args.max_steps) or ((now - t_train_start) >= max_sec))
                    flags[0] = do_eval_i
                    flags[1] = do_stop_i
                    if do_eval_i:
                        last_eval_t = now
                if is_ddp:
                    dist.broadcast(flags, src=0)

                if int(flags[0].item()) == 1:
                    if is_main:
                        fast_n = min(350, len(val_episodes_2k))
                        t_e = time.time()
                        preds_fast, _ = predict_episodes_tta(
                            raw_model, val_episodes_2k[:fast_n], device=device, amp_dtype=amp_dtype,
                            batch_size=args.eval_batch_size, beam_size=4, tta=1,
                            refine_steps=args.refine_steps, refine_len_beam=args.refine_len_beam, refine_blend=args.refine_blend,
                        )
                        mf = score_preds(val_targets_2k[:fast_n], preds_fast)
                        print(
                            f"  [VAL @ step {opt_step}, {now-t_train_start:.0f}s] ({time.time()-t_e:.1f}s) "
                            f"n={mf['n']} Acc@1={mf['acc_at_1']:.5f} Acc@2={mf['acc_at_2']:.5f}",
                            flush=True,
                        )
                        payload = {
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "step": opt_step,
                            "best_step": best_step if mf["acc_at_2"] < best_acc2 else opt_step,
                            "fast_acc2": max(best_acc2, mf["acc_at_2"]),
                            "cfg": raw_model.cfg,
                            "args": vars(args),
                        }
                        torch.save(payload, latest_ckpt)
                        if mf["acc_at_2"] >= best_acc2:
                            best_acc2 = mf["acc_at_2"]
                            best_step = opt_step
                            payload["best_step"] = best_step
                            payload["fast_acc2"] = best_acc2
                            torch.save(payload, best_ckpt)
                            print(f"  -> Saved BEST checkpoint {best_ckpt} ({best_acc2:.5f})", flush=True)
                        raw_model.train()
                    if is_ddp:
                        dist.barrier()

                if int(flags[1].item()) == 1:
                    if is_main:
                        print(f"Stopping at step {opt_step} (elapsed={time.time()-t_train_start:.1f}s)", flush=True)
                    break

        if args.smoke and is_main:
            torch.save({"model": raw_model.state_dict(), "step": opt_step, "cfg": raw_model.cfg}, best_ckpt)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return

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
            batch_size=8 if args.smoke else args.eval_batch_size, beam_size=args.beam_size, tta=1,
            refine_steps=args.refine_steps, refine_len_beam=args.refine_len_beam, refine_blend=args.refine_blend,
        )
        m_2k = score_preds(val_targets_2k, preds_2k)
        print(f"\n[FINAL PILOT n={m_2k['n']}] ({time.time()-t_eval:.1f}s) Acc@1={m_2k['acc_at_1']:.5f} Acc@2={m_2k['acc_at_2']:.5f}", flush=True)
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
                sup_by_task[tid] = [(inp, out) for _, inp, out in task_groups[tid]]
        te_eps = [(sup_by_task[r.task_id], r.input) for r in q_df.itertuples(index=False)]
        preds_te, beams_te = predict_episodes_tta(
            raw_model, te_eps, device=device, amp_dtype=amp_dtype,
            batch_size=args.eval_batch_size, beam_size=args.beam_size, tta=args.test_tta,
            refine_steps=args.refine_steps, refine_len_beam=args.refine_len_beam, refine_blend=args.refine_blend,
        )
        np.save(out_dir / f"test_{args.run_id}_f{args.fold}.npy", np.array(preds_te, dtype="<U64"))
        (out_dir / f"test_{args.run_id}_f{args.fold}_beams.json").write_text(json.dumps(beams_te), encoding="utf-8")
        sub = pd.DataFrame({"row_id": q_df["row_id"].values, "pred_1": [p[0] for p in preds_te], "pred_2": [p[1] for p in preds_te]})
        sub.to_csv(out_dir / f"sub_{args.run_id}_f{args.fold}.csv", index=False)
        print(f"Saved test submission {out_dir / f'sub_{args.run_id}_f{args.fold}.csv'}: shape={sub.shape}", flush=True)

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
            batch_size=args.eval_batch_size, beam_size=args.beam_size, tta=args.eval_tta,
            refine_steps=args.refine_steps, refine_len_beam=args.refine_len_beam, refine_blend=args.refine_blend,
        )
        m_full = score_preds(all_tg, preds_full)
        np.save(out_dir / f"oof_{args.run_id}_f{args.fold}.npy", np.array(preds_full, dtype="<U64"))
        (out_dir / f"oof_{args.run_id}_f{args.fold}_beams.json").write_text(json.dumps(beams_full), encoding="utf-8")
        metrics["full_oof"] = m_full
        print(f"[FULL FOLD {args.fold} n={m_full['n']}] Acc@1={m_full['acc_at_1']:.5f} Acc@2={m_full['acc_at_2']:.5f}", flush=True)

    (out_dir / f"metrics_{args.run_id}_f{args.fold}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Done cleanly.", flush=True)


if __name__ == "__main__":
    main()
