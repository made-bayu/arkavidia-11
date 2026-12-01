from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from utils import INPUT_CHARS, OUTPUT_CHARS, VOWELS

OUT_IDX = {c: i for i, c in enumerate(OUTPUT_CHARS)}
N_OUT = len(OUTPUT_CHARS)
EPS = 1e-12


def _last_vowel(w: str) -> str:
    for ch in reversed(w):
        if ch in VOWELS:
            return ch
    return w[-1] if w else "a"


def _first_syllable(w: str) -> str:
    for i, ch in enumerate(w):
        if ch in VOWELS:
            return w[: i + 1]
    return w[:1]


def apply_core_transform(w: str, mode: str) -> str:
    n = len(w)
    if n == 0 or mode == "identity":
        return w
    if mode == "reverse":
        return w[::-1]
    if mode == "rot_l1":
        k = 1 % n
        return w[k:] + w[:k]
    if mode == "rot_l2":
        k = 2 % n
        return w[k:] + w[:k]
    if mode == "rot_l3":
        k = 3 % n
        return w[k:] + w[:k]
    if mode == "rot_r1":
        k = 1 % n
        return w[-k:] + w[:-k] if k else w
    if mode == "rot_r2":
        k = 2 % n
        return w[-k:] + w[:-k] if k else w
    return w


CORE_MODES = ("identity", "reverse", "rot_l1", "rot_l2", "rot_l3", "rot_r1", "rot_r2")
STATE_MODES = ("none", "pos", "pos_mod2", "pos_mod3", "pos_mod4", "prev_last_char")


def strip_wrapper(wi: str, wo: str, wrapper: tuple[str, Any]) -> str | None:
    kind, param = wrapper
    ni, no = len(wi), len(wo)
    if kind == "none":
        return wo if no == ni else None
    if kind == "palindrome_2n_1":
        if no == 2 * ni - 1 and ni >= 1 and wo == wo[::-1]:
            return wo[:ni]
        return None
    if kind == "palindrome_2n":
        if no == 2 * ni and ni >= 1 and wo == wo[::-1]:
            return wo[:ni]
        return None
    if kind == "fixed_suffix":
        k = len(param)
        if no == ni + k and wo.endswith(param):
            return wo[:-k]
        return None
    if kind == "fixed_prefix":
        k = len(param)
        if no == ni + k and wo.startswith(param):
            return wo[k:]
        return None
    if kind == "circumfix":
        pref, suf = param
        kp, ks = len(pref), len(suf)
        if no == ni + kp + ks and wo.startswith(pref) and wo.endswith(suf):
            return wo[kp : no - ks]
        return None
    if kind == "vowel_char_suffix":
        exp = _last_vowel(wi) + param
        if no == ni + 2 and wo.endswith(exp):
            return wo[:-2]
        return None
    if kind == "first_char_const_suffix":
        if ni >= 1:
            exp = wi[0] + param
            if no == ni + 2 and wo.endswith(exp):
                return wo[:-2]
        return None
    if kind == "first_prefix_copy_suffix":
        if param == "k1" and ni >= 1 and no == ni + 1 and wo.endswith(wi[:1]):
            return wo[:-1]
        if param == "k2" and ni >= 2 and no == ni + 2 and wo.endswith(wi[:2]):
            return wo[:-2]
        if param == "k3" and ni >= 3 and no == ni + 3 and wo.endswith(wi[:3]):
            return wo[:-3]
        if param == "syl":
            fs = _first_syllable(wi)
            if fs and no == ni + len(fs) and wo.endswith(fs):
                return wo[: -len(fs)]
        return None
    return None


def apply_wrapper(wi: str, core_out: str, wrapper: tuple[str, Any]) -> str:
    kind, param = wrapper
    if kind == "none":
        return core_out
    if kind == "palindrome_2n_1":
        return core_out + core_out[:-1][::-1]
    if kind == "palindrome_2n":
        return core_out + core_out[::-1]
    if kind == "fixed_suffix":
        return core_out + param
    if kind == "fixed_prefix":
        return param + core_out
    if kind == "circumfix":
        pref, suf = param
        return pref + core_out + suf
    if kind == "vowel_char_suffix":
        return core_out + _last_vowel(wi) + param
    if kind == "first_char_const_suffix":
        return core_out + (wi[0] if wi else "a") + param
    if kind == "first_prefix_copy_suffix":
        if param == "k1":
            return core_out + wi[:1]
        if param == "k2":
            return core_out + (wi[:2] if len(wi) >= 2 else wi)
        if param == "k3":
            return core_out + (wi[:3] if len(wi) >= 3 else wi)
        if param == "syl":
            return core_out + _first_syllable(wi)
    return core_out


def propose_wrappers(word_pairs: list[tuple[str, str]]) -> list[tuple[str, Any]]:
    n_p = len(word_pairs)
    wrappers: list[tuple[str, Any]] = [("none", None)]
    if n_p == 0:
        return wrappers

    pal_2n1 = sum(1 for wi, wo in word_pairs if len(wo) == 2 * len(wi) - 1 and wo == wo[::-1])
    if pal_2n1 >= max(2, int(0.35 * n_p)):
        wrappers.append(("palindrome_2n_1", None))

    pal_2n = sum(1 for wi, wo in word_pairs if len(wo) == 2 * len(wi) and wo == wo[::-1])
    if pal_2n >= max(2, int(0.35 * n_p)):
        wrappers.append(("palindrome_2n", None))

    for k in (1, 2, 3, 4):
        c = collections.Counter(wo[-k:] for wi, wo in word_pairs if len(wo) - len(wi) == k and len(wo) >= k)
        for suf, cnt in c.most_common(2):
            if cnt >= max(2, int(0.25 * n_p)):
                wrappers.append(("fixed_suffix", suf))

    for k in (1, 2, 3):
        c = collections.Counter(wo[:k] for wi, wo in word_pairs if len(wo) - len(wi) == k and len(wo) >= k)
        for pref, cnt in c.most_common(2):
            if cnt >= max(2, int(0.25 * n_p)):
                wrappers.append(("fixed_prefix", pref))

    for kp, ks in ((1, 1), (1, 2), (2, 1)):
        c = collections.Counter(
            (wo[:kp], wo[-ks:])
            for wi, wo in word_pairs
            if len(wo) - len(wi) == kp + ks and len(wo) >= kp + ks
        )
        for ps, cnt in c.most_common(1):
            if cnt >= max(2, int(0.30 * n_p)):
                wrappers.append(("circumfix", ps))

    vc = collections.Counter(
        wo[-1]
        for wi, wo in word_pairs
        if len(wo) - len(wi) == 2 and len(wo) >= 2 and wo[-2] == _last_vowel(wi)
    )
    for ch, cnt in vc.most_common(2):
        if cnt >= max(2, int(0.25 * n_p)):
            wrappers.append(("vowel_char_suffix", ch))

    fc = collections.Counter(
        wo[-1]
        for wi, wo in word_pairs
        if len(wo) - len(wi) == 2 and len(wi) >= 1 and len(wo) >= 2 and wo[-2] == wi[0]
    )
    for ch, cnt in fc.most_common(2):
        if cnt >= max(2, int(0.25 * n_p)):
            wrappers.append(("first_char_const_suffix", ch))

    for mode in ("k1", "k2", "k3", "syl"):
        hits = sum(1 for wi, wo in word_pairs if strip_wrapper(wi, wo, ("first_prefix_copy_suffix", mode)) is not None)
        if hits >= max(2, int(0.25 * n_p)):
            wrappers.append(("first_prefix_copy_suffix", mode))

    seen = set()
    uniq = []
    for w in wrappers:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq


def _beam_decode_probs(char_probs: list[list[float]], beam_width: int = 6, top_k: int = 4) -> list[tuple[str, float]]:
    if not char_probs:
        return [("", 0.0)]
    beam: list[tuple[str, float]] = [("", 0.0)]
    for p in char_probs:
        # Take top beam_width indices via partial sort in pure Python
        scored = sorted(((math.log(v if v > EPS else EPS), i) for i, v in enumerate(p)), reverse=True)[:beam_width]
        nxt: list[tuple[str, float]] = []
        for pref, sc in beam:
            for lp, idx in scored:
                nxt.append((pref + OUTPUT_CHARS[idx], sc + lp))
        nxt.sort(key=lambda x: x[1], reverse=True)
        beam = nxt[:beam_width]
    return beam[:top_k]


def _extract_word_states(words_in: list[str]) -> list[dict[str, Any]]:
    states = []
    for pos, w in enumerate(words_in):
        states.append(
            {
                "none": 0,
                "pos": pos,
                "pos_mod2": pos % 2,
                "pos_mod3": pos % 3,
                "pos_mod4": pos % 4,
                "prev_last_char": words_in[pos - 1][-1] if pos > 0 else "^",
            }
        )
    return states


# Sparse table helpers: entry = [total_int, {out_idx: count_int}]
def _sp_add(tbl: dict[Any, list], key: Any, idx: int) -> None:
    ent = tbl.get(key)
    if ent is None:
        tbl[key] = [1, {idx: 1}]
    else:
        ent[0] += 1
        d = ent[1]
        d[idx] = d.get(idx, 0) + 1


def _sp_blend_loso(
    p: list[float],
    tot_tbl: dict[Any, list],
    sent_tbl: dict[Any, list],
    key: Any,
    smooth_k: float,
) -> list[float]:
    tot_ent = tot_tbl.get(key)
    if tot_ent is None:
        return p
    sent_ent = sent_tbl.get(key)
    s_tot = sent_ent[0] if sent_ent is not None else 0
    n = tot_ent[0] - s_tot
    if n <= 0:
        return p
    w_emp = n / (n + smooth_k)
    w_prior = 1.0 - w_emp
    inv_n = w_emp / n
    out = [v * w_prior for v in p]
    tot_d = tot_ent[1]
    sent_d = sent_ent[1] if sent_ent is not None else None
    if sent_d is None:
        for idx, cnt in tot_d.items():
            out[idx] += cnt * inv_n
    else:
        for idx, cnt in tot_d.items():
            c = cnt - sent_d.get(idx, 0)
            if c > 0:
                out[idx] += c * inv_n
    return out


def _sp_blend_two_loso(
    p: list[float],
    tot1: dict[Any, list],
    sent1: dict[Any, list],
    key1: Any,
    tot2: dict[Any, list],
    sent2: dict[Any, list],
    key2: Any,
    smooth_k: float,
) -> list[float]:
    e1 = tot1.get(key1)
    e2 = tot2.get(key2)
    s1 = sent1.get(key1) if e1 is not None else None
    s2 = sent2.get(key2) if e2 is not None else None
    n1 = (e1[0] - (s1[0] if s1 is not None else 0)) if e1 is not None else 0
    n2 = (e2[0] - (s2[0] if s2 is not None else 0)) if e2 is not None else 0
    if n1 <= 0 and n2 <= 0:
        return p
    if n1 > 0 and n2 > 0:
        neff = 0.5 * (n1 + n2)
        w_emp = neff / (neff + smooth_k)
        w_prior = 1.0 - w_emp
        out = [v * w_prior for v in p]
        h1 = 0.5 * w_emp / n1
        sd1 = s1[1] if s1 is not None else None
        for idx, cnt in e1[1].items():
            c = cnt - (sd1.get(idx, 0) if sd1 is not None else 0)
            if c > 0:
                out[idx] += c * h1
        h2 = 0.5 * w_emp / n2
        sd2 = s2[1] if s2 is not None else None
        for idx, cnt in e2[1].items():
            c = cnt - (sd2.get(idx, 0) if sd2 is not None else 0)
            if c > 0:
                out[idx] += c * h2
        return out
    if n1 > 0:
        return _sp_blend_loso(p, tot1, sent1, key1, smooth_k)
    return _sp_blend_loso(p, tot2, sent2, key2, smooth_k)


def _sp_blend_full(p: list[float], tbl: dict[Any, list], key: Any, smooth_k: float) -> list[float]:
    ent = tbl.get(key)
    if ent is None or ent[0] <= 0:
        return p
    n = ent[0]
    w_emp = n / (n + smooth_k)
    w_prior = 1.0 - w_emp
    inv_n = w_emp / n
    out = [v * w_prior for v in p]
    for idx, cnt in ent[1].items():
        out[idx] += cnt * inv_n
    return out


def _sp_blend_two_full(
    p: list[float],
    tbl1: dict[Any, list],
    key1: Any,
    tbl2: dict[Any, list],
    key2: Any,
    smooth_k: float,
) -> list[float]:
    e1 = tbl1.get(key1)
    e2 = tbl2.get(key2)
    n1 = e1[0] if e1 is not None else 0
    n2 = e2[0] if e2 is not None else 0
    if n1 <= 0 and n2 <= 0:
        return p
    if n1 > 0 and n2 > 0:
        neff = 0.5 * (n1 + n2)
        w_emp = neff / (neff + smooth_k)
        w_prior = 1.0 - w_emp
        out = [v * w_prior for v in p]
        h1 = 0.5 * w_emp / n1
        for idx, cnt in e1[1].items():
            out[idx] += cnt * h1
        h2 = 0.5 * w_emp / n2
        for idx, cnt in e2[1].items():
            out[idx] += cnt * h2
        return out
    if n1 > 0:
        return _sp_blend_full(p, tbl1, key1, smooth_k)
    return _sp_blend_full(p, tbl2, key2, smooth_k)


class UnigramCharReference:
    """Reference 1: Fold-smoothed per-task unigram character substitution transducer."""

    def __init__(self, alpha: float = 1.0, beam_width: int = 4) -> None:
        self.alpha = alpha
        self.beam_width = beam_width
        self.global_prior: dict[str, list[float]] = {}
        self.default_prior: list[float] = [1.0 / N_OUT] * N_OUT

    def fit(self, train_df: Any) -> "UnigramCharReference":
        counts: dict[str, np.ndarray] = {}
        total = np.full(N_OUT, 1.0, dtype=np.float64)
        for inp, out in zip(train_df["input"], train_df["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                if len(wi) != len(wo):
                    continue
                for ci, co in zip(wi, wo):
                    idx = OUT_IDX.get(co)
                    if idx is None:
                        continue
                    arr = counts.get(ci)
                    if arr is None:
                        arr = np.zeros(N_OUT, dtype=np.float64)
                        counts[ci] = arr
                    arr[idx] += 1.0
                    total[idx] += 1.0
        def_arr = total / total.sum()
        self.default_prior = def_arr.tolist()
        self.global_prior = {}
        for ci in INPUT_CHARS:
            arr = counts.get(ci)
            if arr is None:
                self.global_prior[ci] = self.default_prior[:]
            else:
                sm = arr + 1.0 * def_arr
                self.global_prior[ci] = (sm / sm.sum()).tolist()
        return self

    def predict_task(self, support_pairs: list[tuple[str, str]], query_inputs: list[str]) -> list[tuple[str, str]]:
        task_counts: dict[str, np.ndarray] = {}
        n_eq = 0
        for inp, out in support_pairs:
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                if len(wi) == len(wo):
                    n_eq += 1
                    for ci, co in zip(wi, wo):
                        idx = OUT_IDX.get(co)
                        if idx is not None:
                            arr = task_counts.setdefault(ci, np.zeros(N_OUT, dtype=np.float64))
                            arr[idx] += 1.0
        if n_eq == 0:
            for inp, out in support_pairs:
                for wi, wo in zip(inp.split(" "), out.split(" ")):
                    m = min(len(wi), len(wo))
                    for ci, co in zip(wi[:m], wo[:m]):
                        idx = OUT_IDX.get(co)
                        if idx is not None:
                            arr = task_counts.setdefault(ci, np.zeros(N_OUT, dtype=np.float64))
                            arr[idx] += 1.0

        probs_map: dict[str, list[float]] = {}
        for ci in set(INPUT_CHARS) | set(task_counts.keys()):
            prior = self.global_prior.get(ci, self.default_prior)
            cnt = task_counts.get(ci)
            if cnt is None:
                probs_map[ci] = prior
            else:
                sm = cnt + self.alpha * np.asarray(prior, dtype=np.float64)
                probs_map[ci] = (sm / sm.sum()).tolist()

        preds: list[tuple[str, str]] = []
        for q in query_inputs:
            lw = q.split(" ")[-1]
            cands = _beam_decode_probs(
                [probs_map.get(ch, self.default_prior) for ch in lw],
                beam_width=self.beam_width,
                top_k=2,
            )
            p1 = cands[0][0]
            p2 = cands[1][0] if len(cands) > 1 else p1
            preds.append((p1, p2))
        return preds


class PerTaskTransducerBaseline:
    """Structural wrapper + core-transform + state-aware character transducer baseline."""

    def __init__(self, beam_width: int = 8) -> None:
        self.beam_width = beam_width
        self.global_uni: dict[str, list[float]] = {}
        self.global_pos: dict[tuple[str, bool, bool], list[float]] = {}
        self.global_pos_argmax: dict[tuple[str, bool, bool], tuple[int, float]] = {}
        self.default_prior: list[float] = [1.0 / N_OUT] * N_OUT
        self.default_argmax: tuple[int, float] = (0, 1.0 / N_OUT)

    def fit(self, train_df: Any) -> "PerTaskTransducerBaseline":
        uni_counts: dict[str, np.ndarray] = {}
        pos_counts: dict[tuple[str, bool, bool], np.ndarray] = {}
        total = np.full(N_OUT, 1.0, dtype=np.float64)

        for inp, out in zip(train_df["input"], train_df["output"]):
            for wi, wo in zip(inp.split(" "), out.split(" ")):
                if len(wi) != len(wo) or not wi:
                    continue
                L = len(wi)
                for i, (ci, co) in enumerate(zip(wi, wo)):
                    idx = OUT_IDX.get(co)
                    if idx is None:
                        continue
                    arr_u = uni_counts.get(ci)
                    if arr_u is None:
                        arr_u = np.zeros(N_OUT, dtype=np.float64)
                        uni_counts[ci] = arr_u
                    arr_u[idx] += 1.0

                    pk = (ci, i == 0, i == L - 1)
                    arr_p = pos_counts.get(pk)
                    if arr_p is None:
                        arr_p = np.zeros(N_OUT, dtype=np.float64)
                        pos_counts[pk] = arr_p
                    arr_p[idx] += 1.0
                    total[idx] += 1.0

        def_arr = total / total.sum()
        self.default_prior = def_arr.tolist()
        def_i = int(np.argmax(def_arr))
        self.default_argmax = (def_i, float(def_arr[def_i]))
        self.global_uni = {}
        uni_arrs: dict[str, np.ndarray] = {}
        for ci in INPUT_CHARS:
            arr = uni_counts.get(ci)
            if arr is None:
                u = def_arr.copy()
            else:
                sm = arr + 1.0 * def_arr
                u = sm / sm.sum()
            uni_arrs[ci] = u
            self.global_uni[ci] = u.tolist()

        self.global_pos = {}
        self.global_pos_argmax = {}
        for ci in INPUT_CHARS:
            u = uni_arrs[ci]
            for is_f in (False, True):
                for is_l in (False, True):
                    arr = pos_counts.get((ci, is_f, is_l))
                    if arr is None:
                        vec = u
                    else:
                        sm = arr + 5.0 * u
                        vec = sm / sm.sum()
                    self.global_pos[(ci, is_f, is_l)] = vec.tolist()
                    mi = int(np.argmax(vec))
                    self.global_pos_argmax[(ci, is_f, is_l)] = (mi, float(vec[mi]))
        return self

    def _prior_vec(self, ci: str, is_f: bool, is_l: bool) -> list[float]:
        return self.global_pos.get((ci, is_f, is_l), self.global_uni.get(ci, self.default_prior))

    def _prior_argmax(self, ci: str, is_f: bool, is_l: bool) -> tuple[int, float]:
        res = self.global_pos_argmax.get((ci, is_f, is_l))
        if res is not None:
            return res
        p = self._prior_vec(ci, is_f, is_l)
        mi = 0
        mv = p[0]
        for j in range(1, N_OUT):
            if p[j] > mv:
                mv = p[j]
                mi = j
        return mi, mv

    def _fast_core_prescreen(
        self,
        stripped_sents: list[list[tuple[str, str]]],
        core_mode: str,
    ) -> int:
        """Fast unigram consistency count to pre-rank core transforms before LOSO."""
        uni_counts: dict[str, dict[str, int]] = {}
        for s in stripped_sents:
            for wi, co in s:
                ci_t = apply_core_transform(wi, core_mode)
                for ca, cb in zip(ci_t, co):
                    d = uni_counts.get(ca)
                    if d is None:
                        uni_counts[ca] = {cb: 1}
                    else:
                        d[cb] = d.get(cb, 0) + 1
        return sum(max(d.values()) for d in uni_counts.values())

    def _score_wrapper_core_loso(
        self,
        stripped_sents: list[list[tuple[str, str]]],
        n_aligned: int,
        total_words: int,
        core_mode: str,
    ) -> tuple[float, int]:
        aligned_sents: list[list[tuple[str, str]]] = [
            [(apply_core_transform(wi, core_mode), co) for wi, co in s]
            for s in stripped_sents
        ]

        tot_edge: dict[tuple[str, bool, bool], list] = {}
        tot_uni: dict[str, list] = {}
        sent_edge: list[dict[tuple[str, bool, bool], list]] = []
        sent_uni: list[dict[str, list]] = []

        for asent in aligned_sents:
            se: dict[tuple[str, bool, bool], list] = {}
            su: dict[str, list] = {}
            for ci_t, co in asent:
                L = len(ci_t)
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    ek = (ca, i == 0, i == L - 1)
                    _sp_add(tot_edge, ek, idx)
                    _sp_add(se, ek, idx)
                    _sp_add(tot_uni, ca, idx)
                    _sp_add(su, ca, idx)
            sent_edge.append(se)
            sent_uni.append(su)

        char_hits = 0
        char_tot = 0
        word_hits = 0
        logp_sum = 0.0

        for s_idx, asent in enumerate(aligned_sents):
            se = sent_edge[s_idx]
            su = sent_uni[s_idx]
            for ci_t, co in asent:
                L = len(ci_t)
                all_ok = True
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    is_f = i == 0
                    is_l = i == L - 1
                    prior = self._prior_vec(ca, is_f, is_l)
                    base_mi, base_mv = self._prior_argmax(ca, is_f, is_l)

                    tu = tot_uni.get(ca)
                    su_e = su.get(ca)
                    nu = (tu[0] - (su_e[0] if su_e is not None else 0)) if tu is not None else 0

                    ek = (ca, is_f, is_l)
                    te = tot_edge.get(ek)
                    se_e = se.get(ek)
                    ne = (te[0] - (se_e[0] if se_e is not None else 0)) if te is not None else 0

                    if nu <= 0 and ne <= 0:
                        best_i = base_mi
                        pv = prior[idx]
                    else:
                        wu = (nu / (nu + 1.5)) if nu > 0 else 0.0
                        we = (ne / (ne + 2.0)) if ne > 0 else 0.0
                        w_base = (1.0 - we) * (1.0 - wu)
                        w_u_eff = (1.0 - we) * wu
                        bonuses: dict[int, float] = {}
                        if nu > 0:
                            inv_u = w_u_eff / nu
                            sd = su_e[1] if su_e is not None else None
                            for k_i, cnt in tu[1].items():
                                c = cnt - (sd.get(k_i, 0) if sd is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = c * inv_u
                        if ne > 0:
                            inv_e = we / ne
                            sd = se_e[1] if se_e is not None else None
                            for k_i, cnt in te[1].items():
                                c = cnt - (sd.get(k_i, 0) if sd is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = bonuses.get(k_i, 0.0) + c * inv_e

                        best_i = base_mi
                        best_v = base_mv * w_base + bonuses.get(base_mi, 0.0)
                        for k_i, bon in bonuses.items():
                            val = prior[k_i] * w_base + bon
                            if val > best_v:
                                best_v = val
                                best_i = k_i
                        pv = prior[idx] * w_base + bonuses.get(idx, 0.0)

                    char_tot += 1
                    if best_i == idx:
                        char_hits += 1
                    else:
                        all_ok = False
                    logp_sum += math.log(pv if pv > EPS else EPS)
                if all_ok:
                    word_hits += 1

        if char_tot == 0:
            return -1e9, n_aligned
        cov = n_aligned / total_words
        c_acc = char_hits / char_tot
        w_acc = word_hits / n_aligned
        mean_lp = logp_sum / char_tot
        score = cov * (c_acc + 0.35 * w_acc + 0.05 * mean_lp) - 0.15 * (1.0 - cov)
        return float(score), n_aligned

    def _build_aligned_records(
        self,
        sent_words: list[list[tuple[str, str]]],
        wrapper: tuple[str, Any],
        core_mode: str,
        allow_fallback_truncate: bool = False,
    ) -> list[list[tuple[str, str, dict[str, Any]]]]:
        recs_by_sent: list[list[tuple[str, str, dict[str, Any]]]] = []
        for s in sent_words:
            states = _extract_word_states([wi for wi, _ in s])
            s_recs = []
            for (wi, wo), st in zip(s, states):
                co = strip_wrapper(wi, wo, wrapper)
                if co is not None and len(co) == len(wi) and len(co) >= 1:
                    s_recs.append((apply_core_transform(wi, core_mode), co, st))
                elif allow_fallback_truncate and len(wi) >= 1 and len(wo) >= 1:
                    m = min(len(wi), len(wo))
                    s_recs.append((apply_core_transform(wi, core_mode)[:m], wo[:m], st))
            recs_by_sent.append(s_recs)
        return recs_by_sent

    def _select_best_state_mode_and_tables(
        self,
        recs_by_sent: list[list[tuple[str, str, dict[str, Any]]]],
    ) -> tuple[str, float, dict[str, dict[Any, list]]]:
        """Precompute state-independent LOSO base_p ONCE, then evaluate all state_modes via subtract-from-total."""
        tot_uni: dict[str, list] = {}
        tot_edge: dict[tuple[str, bool, bool], list] = {}
        tot_prev: dict[tuple[str, str], list] = {}
        tot_next: dict[tuple[str, str], list] = {}

        sent_uni: list[dict[str, list]] = []
        sent_edge: list[dict[tuple[str, bool, bool], list]] = []
        sent_prev: list[dict[tuple[str, str], list]] = []
        sent_next: list[dict[tuple[str, str], list]] = []

        # Flat list of character records grouped by word for fast evaluation
        flat_words: list[tuple[int, dict[str, Any], list[tuple[str, str, str, bool, bool, int, list[float]]]]] = []

        for s_recs in recs_by_sent:
            su: dict[str, list] = {}
            se: dict[tuple[str, bool, bool], list] = {}
            sp: dict[tuple[str, str], list] = {}
            sn: dict[tuple[str, str], list] = {}
            for ci_t, co, _ in s_recs:
                L = len(ci_t)
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    pc = ci_t[i - 1] if i > 0 else "^"
                    nc = ci_t[i + 1] if i + 1 < L else "$"
                    ek = (ca, i == 0, i == L - 1)
                    _sp_add(tot_uni, ca, idx)
                    _sp_add(su, ca, idx)
                    _sp_add(tot_edge, ek, idx)
                    _sp_add(se, ek, idx)
                    _sp_add(tot_prev, (ca, pc), idx)
                    _sp_add(sp, (ca, pc), idx)
                    _sp_add(tot_next, (ca, nc), idx)
                    _sp_add(sn, (ca, nc), idx)
            sent_uni.append(su)
            sent_edge.append(se)
            sent_prev.append(sp)
            sent_next.append(sn)

        # Compute base_p (state-independent LOSO) once per character + precompute (base_mi, base_mv)
        for s_idx, s_recs in enumerate(recs_by_sent):
            su = sent_uni[s_idx]
            se = sent_edge[s_idx]
            sp = sent_prev[s_idx]
            sn = sent_next[s_idx]
            for ci_t, co, st_dict in s_recs:
                L = len(ci_t)
                char_entries = []
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    pc = ci_t[i - 1] if i > 0 else "^"
                    nc = ci_t[i + 1] if i + 1 < L else "$"
                    is_f = i == 0
                    is_l = i == L - 1
                    p = self._prior_vec(ca, is_f, is_l)
                    p = _sp_blend_loso(p, tot_uni, su, ca, 1.2)
                    p = _sp_blend_loso(p, tot_edge, se, (ca, is_f, is_l), 1.8)
                    p = _sp_blend_two_loso(p, tot_prev, sp, (ca, pc), tot_next, sn, (ca, nc), 2.5)
                    bmi = 0
                    bmv = p[0]
                    for j in range(1, N_OUT):
                        if p[j] > bmv:
                            bmv = p[j]
                            bmi = j
                    char_entries.append((ca, pc, nc, idx, p, bmi, bmv))
                if char_entries:
                    flat_words.append((s_idx, st_dict, char_entries))

        n_sents = len(recs_by_sent)
        best_mode = "none"
        best_score = -1e9
        best_state_tables: tuple[dict, dict, dict] = ({}, {}, {})

        for mode in STATE_MODES:
            if mode == "none":
                c_hits = 0
                c_tot = 0
                w_hits = 0
                w_tot = 0
                lp_sum = 0.0
                for _, _, char_entries in flat_words:
                    all_ok = True
                    for _, _, _, idx, base_p, bmi, _ in char_entries:
                        c_tot += 1
                        if bmi == idx:
                            c_hits += 1
                        else:
                            all_ok = False
                        pv = base_p[idx]
                        lp_sum += math.log(pv if pv > EPS else EPS)
                    w_tot += 1
                    if all_ok:
                        w_hits += 1
                if c_tot > 0:
                    sc = (c_hits / c_tot) + 0.35 * (w_hits / max(1, w_tot)) + 0.05 * (lp_sum / c_tot) + 1e-4
                    if sc > best_score:
                        best_score = sc
                        best_mode = "none"
                        best_state_tables = ({}, {}, {})
                continue

            tot_st: dict[tuple[Any, str], list] = {}
            tot_stp: dict[tuple[Any, str, str], list] = {}
            tot_stn: dict[tuple[Any, str, str], list] = {}
            s_st_list: list[dict[tuple[Any, str], list]] = [{} for _ in range(n_sents)]
            s_stp_list: list[dict[tuple[Any, str, str], list]] = [{} for _ in range(n_sents)]
            s_stn_list: list[dict[tuple[Any, str, str], list]] = [{} for _ in range(n_sents)]

            for s_idx, st_dict, char_entries in flat_words:
                st = st_dict[mode]
                sst = s_st_list[s_idx]
                sstp = s_stp_list[s_idx]
                sstn = s_stn_list[s_idx]
                for ca, pc, nc, idx, _, _, _ in char_entries:
                    _sp_add(tot_st, (st, ca), idx)
                    _sp_add(sst, (st, ca), idx)
                    _sp_add(tot_stp, (st, ca, pc), idx)
                    _sp_add(sstp, (st, ca, pc), idx)
                    _sp_add(tot_stn, (st, ca, nc), idx)
                    _sp_add(sstn, (st, ca, nc), idx)

            c_hits = 0
            c_tot = 0
            w_hits = 0
            w_tot = 0
            lp_sum = 0.0

            for s_idx, st_dict, char_entries in flat_words:
                st = st_dict[mode]
                sst = s_st_list[s_idx]
                sstp = s_stp_list[s_idx]
                sstn = s_stn_list[s_idx]
                all_ok = True
                for ca, pc, nc, idx, base_p, bmi, bmv in char_entries:
                    tst = tot_st.get((st, ca))
                    ss = sst.get((st, ca))
                    ns = (tst[0] - (ss[0] if ss is not None else 0)) if tst is not None else 0

                    ep = tot_stp.get((st, ca, pc))
                    en = tot_stn.get((st, ca, nc))
                    sp_e = sstp.get((st, ca, pc)) if ep is not None else None
                    sn_e = sstn.get((st, ca, nc)) if en is not None else None
                    n1 = (ep[0] - (sp_e[0] if sp_e is not None else 0)) if ep is not None else 0
                    n2 = (en[0] - (sn_e[0] if sn_e is not None else 0)) if en is not None else 0

                    if ns <= 0 and n1 <= 0 and n2 <= 0:
                        best_i = bmi
                        pv = base_p[idx]
                    else:
                        ws = (ns / (ns + 1.2)) if ns > 0 else 0.0
                        if n1 > 0 and n2 > 0:
                            neff = 0.5 * (n1 + n2)
                            wc = neff / (neff + 1.8)
                        elif n1 > 0:
                            wc = n1 / (n1 + 1.8)
                        elif n2 > 0:
                            wc = n2 / (n2 + 1.8)
                        else:
                            wc = 0.0

                        w_base = (1.0 - wc) * (1.0 - ws)
                        w_s_eff = (1.0 - wc) * ws
                        bonuses: dict[int, float] = {}
                        if ns > 0:
                            inv_s = w_s_eff / ns
                            sd = ss[1] if ss is not None else None
                            for k_i, cnt in tst[1].items():
                                c = cnt - (sd.get(k_i, 0) if sd is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = c * inv_s
                        if n1 > 0 and n2 > 0:
                            h1 = 0.5 * wc / n1
                            sd1 = sp_e[1] if sp_e is not None else None
                            for k_i, cnt in ep[1].items():
                                c = cnt - (sd1.get(k_i, 0) if sd1 is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = bonuses.get(k_i, 0.0) + c * h1
                            h2 = 0.5 * wc / n2
                            sd2 = sn_e[1] if sn_e is not None else None
                            for k_i, cnt in en[1].items():
                                c = cnt - (sd2.get(k_i, 0) if sd2 is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = bonuses.get(k_i, 0.0) + c * h2
                        elif n1 > 0:
                            h1 = wc / n1
                            sd1 = sp_e[1] if sp_e is not None else None
                            for k_i, cnt in ep[1].items():
                                c = cnt - (sd1.get(k_i, 0) if sd1 is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = bonuses.get(k_i, 0.0) + c * h1
                        elif n2 > 0:
                            h2 = wc / n2
                            sd2 = sn_e[1] if sn_e is not None else None
                            for k_i, cnt in en[1].items():
                                c = cnt - (sd2.get(k_i, 0) if sd2 is not None else 0)
                                if c > 0:
                                    bonuses[k_i] = bonuses.get(k_i, 0.0) + c * h2

                        best_i = bmi
                        best_v = bmv * w_base + bonuses.get(bmi, 0.0)
                        for k_i, bon in bonuses.items():
                            val = base_p[k_i] * w_base + bon
                            if val > best_v:
                                best_v = val
                                best_i = k_i
                        pv = base_p[idx] * w_base + bonuses.get(idx, 0.0)

                    c_tot += 1
                    if best_i == idx:
                        c_hits += 1
                    else:
                        all_ok = False
                    lp_sum += math.log(pv if pv > EPS else EPS)
                w_tot += 1
                if all_ok:
                    w_hits += 1

            if c_tot == 0:
                continue
            sc = (c_hits / c_tot) + 0.35 * (w_hits / max(1, w_tot)) + 0.05 * (lp_sum / c_tot)
            if sc > best_score:
                best_score = sc
                best_mode = mode
                best_state_tables = (tot_st, tot_stp, tot_stn)

        tables = {
            "uni": tot_uni,
            "edge": tot_edge,
            "prev": tot_prev,
            "next": tot_next,
            "state": best_state_tables[0],
            "state_prev": best_state_tables[1],
            "state_next": best_state_tables[2],
        }
        return best_mode, best_score, tables

    def _char_dist_full(
        self,
        tables: dict[str, dict[Any, list]],
        ca: str,
        pc: str,
        nc: str,
        is_f: bool,
        is_l: bool,
        st: Any,
    ) -> list[float]:
        p = self._prior_vec(ca, is_f, is_l)
        p = _sp_blend_full(p, tables["uni"], ca, 1.2)
        p = _sp_blend_full(p, tables["edge"], (ca, is_f, is_l), 1.8)
        p = _sp_blend_two_full(p, tables["prev"], (ca, pc), tables["next"], (ca, nc), 2.5)
        p = _sp_blend_full(p, tables["state"], (st, ca), 1.2)
        p = _sp_blend_two_full(p, tables["state_prev"], (st, ca, pc), tables["state_next"], (st, ca, nc), 1.8)
        return p

    def _predict_word_candidates(
        self,
        tables: dict[str, dict[Any, list]],
        wrapper: tuple[str, Any],
        core_mode: str,
        state_mode: str,
        q_words: list[str],
        top_k: int = 4,
    ) -> list[tuple[str, float]]:
        lw = q_words[-1]
        st_dict = _extract_word_states(q_words)[-1]
        st = st_dict[state_mode]
        ci_t = apply_core_transform(lw, core_mode)
        L = len(ci_t)
        probs = []
        for i, ca in enumerate(ci_t):
            pc = ci_t[i - 1] if i > 0 else "^"
            nc = ci_t[i + 1] if i + 1 < L else "$"
            probs.append(self._char_dist_full(tables, ca, pc, nc, i == 0, i == L - 1, st))
        core_cands = _beam_decode_probs(probs, beam_width=self.beam_width, top_k=top_k)
        return [(apply_wrapper(lw, core_str, wrapper), lp) for core_str, lp in core_cands]

    def predict_task(self, support_pairs: list[tuple[str, str]], query_inputs: list[str]) -> list[tuple[str, str]]:
        sent_words: list[list[tuple[str, str]]] = []
        flat_pairs: list[tuple[str, str]] = []
        for inp, out in support_pairs:
            sw = list(zip(inp.split(" "), out.split(" ")))
            sent_words.append(sw)
            flat_pairs.extend(sw)

        wrappers = propose_wrappers(flat_pairs)
        total_words = len(flat_pairs)

        hyps: list[tuple[float, tuple[str, Any], str]] = []
        min_aligned = max(2, int(0.25 * total_words))
        for w in wrappers:
            stripped_sents: list[list[tuple[str, str]]] = []
            n_aligned = 0
            for s in sent_words:
                asent = []
                for wi, wo in s:
                    co = strip_wrapper(wi, wo, w)
                    if co is not None and len(co) == len(wi) and len(co) >= 1:
                        asent.append((wi, co))
                        n_aligned += 1
                stripped_sents.append(asent)
            if n_aligned < min_aligned:
                continue

            # Pre-rank CORE_MODES by unigram hit count; run full LOSO on 'identity' + top-2 others
            other_scores = sorted(
                ((self._fast_core_prescreen(stripped_sents, cm), cm) for cm in CORE_MODES if cm != "identity"),
                reverse=True,
            )
            cand_cms = ["identity", other_scores[0][1], other_scores[1][1]]
            for cm in cand_cms:
                sc, _ = self._score_wrapper_core_loso(stripped_sents, n_aligned, total_words, cm)
                if sc > -1e8:
                    hyps.append((sc, w, cm))

        if not hyps:
            recs = self._build_aligned_records(sent_words, ("none", None), "identity", allow_fallback_truncate=True)
            _, _, tables = self._select_best_state_mode_and_tables(recs)
            res = []
            for q in query_inputs:
                cands = self._predict_word_candidates(tables, ("none", None), "identity", "none", q.split(" "), top_k=2)
                p1 = cands[0][0] if cands else q.split(" ")[-1]
                p2 = cands[1][0] if len(cands) > 1 else p1
                res.append((p1, p2))
            return res

        hyps.sort(key=lambda x: x[0], reverse=True)
        top_hyps = [hyps[0]]
        for h in hyps[1:]:
            if (h[1], h[2]) != (hyps[0][1], hyps[0][2]):
                if h[0] >= hyps[0][0] - 0.15:
                    top_hyps.append(h)
                break

        fitted_hyps = []
        for sc_base, w, cm in top_hyps:
            recs = self._build_aligned_records(sent_words, w, cm, allow_fallback_truncate=False)
            st_mode, sc_state, tables = self._select_best_state_mode_and_tables(recs)
            fitted_hyps.append((sc_base + 0.15 * sc_state, w, cm, st_mode, tables))

        fitted_hyps.sort(key=lambda x: x[0], reverse=True)
        best = fitted_hyps[0]
        runner = fitted_hyps[1] if len(fitted_hyps) > 1 else None

        preds: list[tuple[str, str]] = []
        for q in query_inputs:
            q_words = q.split(" ")
            cands1 = self._predict_word_candidates(best[4], best[1], best[2], best[3], q_words, top_k=4)
            p1 = cands1[0][0]
            pool: list[tuple[str, float]] = list(cands1)
            if runner is not None:
                cands2 = self._predict_word_candidates(runner[4], runner[1], runner[2], runner[3], q_words, top_k=2)
                margin_penalty = max(0.0, (best[0] - runner[0]) * 8.0)
                for s_cand, lp in cands2:
                    pool.append((s_cand, lp - margin_penalty - 0.3))

            pool.sort(key=lambda x: x[1], reverse=True)
            p2 = None
            for s_cand, _ in pool:
                if s_cand and s_cand != p1:
                    p2 = s_cand
                    break
            if not p2:
                p2 = p1
            preds.append((p1, p2))
        return preds


def eval_task_batch_worker(args: tuple[Any, list[tuple[str, list[tuple[str, str]], list[str]]]]) -> list[tuple[str, list[tuple[str, str]]]]:
    model, tasks = args
    out = []
    for tid, sup, qs in tasks:
        out.append((tid, model.predict_task(sup, qs)))
    return out
