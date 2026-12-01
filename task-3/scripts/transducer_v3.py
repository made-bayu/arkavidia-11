from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from transducer_model import (
    EPS,
    N_OUT,
    OUT_IDX,
    _beam_decode_probs,
    _extract_word_states,
    _sp_add,
    _sp_blend_full,
    _sp_blend_loso,
    _sp_blend_two_full,
    _sp_blend_two_loso,
    apply_wrapper as _base_apply_wrapper,
    strip_wrapper as _base_strip_wrapper,
)
from transducer_v2 import (
    CORE_MODES_V2,
    REDUP_MODES,
    STATE_MODES_V2,
    PerTaskTransducerV2,
    _propose_outers,
    _redup_len,
    apply_core_transform_v2,
    first_syl_coda,
)
from utils import OUTPUT_CHARS, VOWELS

ALPHA_IDX = {chr(97 + i): i for i in range(26)}

CORE_MODES_V3 = CORE_MODES_V2 + ("rev_vowels", "rot_vow_l1", "rot_vow_r1", "rev_cons")


def _first_cons(w: str) -> str:
    """Return the first consonant in `w`, falling back to `w[0]` or `'a'`."""
    for ch in w:
        if ch not in VOWELS:
            return ch
    return w[0] if w else "a"


def _char_shift(ca: str, cb: str) -> int | None:
    """Return modular 26 Caesar shift `(cb - ca) % 26` for lowercase ASCII letters."""
    ia, ib = ALPHA_IDX.get(ca), ALPHA_IDX.get(cb)
    if ia is None or ib is None:
        return None
    return (ib - ia) % 26


def _apply_shift(ca: str, sh: int) -> int | None:
    """Return `OUT_IDX` for `ca` shifted forward by `sh` mod 26."""
    ia = ALPHA_IDX.get(ca)
    if ia is None:
        return None
    return OUT_IDX.get(chr(97 + ((ia + sh) % 26)))


def apply_core_transform_v3(w: str, mode: str) -> str:
    """Apply whole-word, syllable-pivot, or vowel/consonant permutation core transform."""
    if mode in ("rev_vowels", "rot_vow_l1", "rot_vow_r1"):
        v_pos = [i for i, c in enumerate(w) if c in VOWELS]
        if len(v_pos) <= 1:
            return w
        vs = [w[i] for i in v_pos]
        if mode == "rev_vowels":
            vs = vs[::-1]
        elif mode == "rot_vow_l1":
            vs = vs[1:] + vs[:1]
        else:
            vs = vs[-1:] + vs[:-1]
        out = list(w)
        for pos, ch in zip(v_pos, vs):
            out[pos] = ch
        return "".join(out)
    if mode == "rev_cons":
        c_pos = [i for i, c in enumerate(w) if c not in VOWELS]
        if len(c_pos) <= 1:
            return w
        cs = [w[i] for i in c_pos][::-1]
        out = list(w)
        for pos, ch in zip(c_pos, cs):
            out[pos] = ch
        return "".join(out)
    return apply_core_transform_v2(w, mode)


def _strip_outer_v3(wi: str, wo: str, outer: tuple[str, Any]) -> str | None:
    kind, param = outer
    if kind == "first_cons_const_suffix":
        if len(wi) >= 1 and len(wo) == len(wi) + 2 and wo.endswith(_first_cons(wi) + param):
            return wo[:-2]
        return None
    if kind == "first_prefix_copy_suffix" and param == "syl_coda":
        sc = first_syl_coda(wi)
        if sc and len(wo) == len(wi) + len(sc) and wo.endswith(sc):
            return wo[: -len(sc)]
        return None
    return _base_strip_wrapper(wi, wo, outer)


def _apply_outer_v3(wi: str, core_out: str, outer: tuple[str, Any]) -> str:
    kind, param = outer
    if kind == "first_cons_const_suffix":
        return core_out + _first_cons(wi) + param
    if kind == "first_prefix_copy_suffix" and param == "syl_coda":
        return core_out + first_syl_coda(wi)
    return _base_apply_wrapper(wi, core_out, outer)


def strip_wrapper_v3(wi: str, wo: str, wrapper: tuple[str, tuple[str, Any]]) -> str | None:
    """Strip leading reduplication + v3 outer wrapper, returning stripped core or `None`."""
    rmode, outer = wrapper
    if rmode == "none":
        return _strip_outer_v3(wi, wo, outer)
    k = _redup_len(wi, rmode)
    if k <= 0 or len(wo) < 2 * k or wo[:k] != wo[k : 2 * k]:
        return None
    return _strip_outer_v3(wi, wo[k:], outer)


def apply_wrapper_v3(wi: str, core_out: str, wrapper: tuple[str, tuple[str, Any]]) -> str:
    """Re-apply leading reduplication + v3 outer wrapper to `core_out`."""
    rmode, outer = wrapper
    mid = core_out
    if rmode != "none":
        k = min(_redup_len(wi, rmode), len(core_out))
        mid = core_out[:k] + core_out
    return _apply_outer_v3(wi, mid, outer)


def _propose_outers_v3(word_pairs: list[tuple[str, str]]) -> list[tuple[str, Any]]:
    outers = _propose_outers(word_pairs)
    if not word_pairs:
        return outers
    n_p = len(word_pairs)
    fcc = collections.Counter(
        wo[-1]
        for wi, wo in word_pairs
        if len(wi) >= 1 and len(wo) == len(wi) + 2 and wo[-2] == _first_cons(wi)
    )
    for ch, cnt in fcc.most_common(2):
        if cnt >= max(2, int(0.25 * n_p)):
            outers.append(("first_cons_const_suffix", ch))
    seen = set()
    return [o for o in outers if not (o in seen or seen.add(o))]


def propose_wrappers_v3(word_pairs: list[tuple[str, str]]) -> list[tuple[str, tuple[str, Any]]]:
    """Propose up to 12 composable reduplication + outer wrapper hypotheses."""
    n_p = len(word_pairs)
    if n_p == 0:
        return [("none", ("none", None))]
    candidates = []
    for outer in _propose_outers_v3(word_pairs):
        hits = sum(1 for wi, wo in word_pairs if _strip_outer_v3(wi, wo, outer) is not None)
        candidates.append((hits, ("none", outer)))
    for rmode in REDUP_MODES:
        if rmode == "none":
            continue
        unred_pairs = []
        for wi, wo in word_pairs:
            k = _redup_len(wi, rmode)
            if k > 0 and len(wo) >= 2 * k and wo[:k] == wo[k : 2 * k]:
                unred_pairs.append((wi, wo[k:]))
        if len(unred_pairs) >= max(2, int(0.25 * n_p)):
            for outer in _propose_outers_v3(unred_pairs):
                comp = (rmode, outer)
                hits = sum(1 for wi, wo in word_pairs if strip_wrapper_v3(wi, wo, comp) is not None)
                if hits >= max(2, int(0.25 * n_p)):
                    candidates.append((hits, comp))
    candidates.sort(key=lambda x: x[0], reverse=True)
    seen = {("none", ("none", None))}
    out: list[tuple[str, tuple[str, Any]]] = [("none", ("none", None))]
    for _, comp in candidates:
        if comp not in seen:
            seen.add(comp)
            out.append(comp)
            if len(out) >= 12:
                break
    return out


class PerTaskTransducerV3(PerTaskTransducerV2):
    """Per-task symbolic & stateful transducer v3 (`first_cons` wrappers, vowel permutations, word-inner position/vowel-ord, task shift priors & rolling Caesar shifts)."""

    def _fast_core_prescreen_v3(self, stripped_sents: list[list[tuple[str, str]]], core_mode: str) -> int:
        uni_counts: dict[str, dict[str, int]] = {}
        for s in stripped_sents:
            for wi, co in s:
                ci_t = apply_core_transform_v3(wi, core_mode)
                for ca, cb in zip(ci_t, co):
                    d = uni_counts.get(ca)
                    if d is None:
                        uni_counts[ca] = {cb: 1}
                    else:
                        d[cb] = d.get(cb, 0) + 1
        return sum(max(d.values()) for d in uni_counts.values())

    def _score_wrapper_core_loso_v3(
        self, stripped_sents: list[list[tuple[str, str]]], n_aligned: int, total_words: int, core_mode: str
    ) -> tuple[float, int]:
        aligned_sents = [[(apply_core_transform_v3(wi, core_mode), co) for wi, co in s] for s in stripped_sents]
        tot_edge: dict[tuple[str, bool, bool], list] = {}
        tot_uni: dict[str, list] = {}
        sent_edge: list[dict[tuple[str, bool, bool], list]] = []
        sent_uni: list[dict[str, list]] = []
        for asent in aligned_sents:
            se, su = {}, {}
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

        char_hits = char_tot = word_hits = 0
        logp_sum = 0.0
        for s_idx, asent in enumerate(aligned_sents):
            se, su = sent_edge[s_idx], sent_uni[s_idx]
            for ci_t, co in asent:
                L = len(ci_t)
                all_ok = True
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    is_f, is_l = i == 0, i == L - 1
                    prior = self._prior_vec(ca, is_f, is_l)
                    base_mi, base_mv = self._prior_argmax(ca, is_f, is_l)
                    tu, su_e = tot_uni.get(ca), su.get(ca)
                    nu = (tu[0] - (su_e[0] if su_e is not None else 0)) if tu is not None else 0
                    ek = (ca, is_f, is_l)
                    te, se_e = tot_edge.get(ek), se.get(ek)
                    ne = (te[0] - (se_e[0] if se_e is not None else 0)) if te is not None else 0
                    if nu <= 0 and ne <= 0:
                        best_i, pv = base_mi, prior[idx]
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
                        best_i, best_v = base_mi, base_mv * w_base + bonuses.get(base_mi, 0.0)
                        for k_i, bon in bonuses.items():
                            val = prior[k_i] * w_base + bon
                            if val > best_v:
                                best_v, best_i = val, k_i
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
        return float(cov * (c_acc + 0.35 * w_acc + 0.05 * mean_lp) - 0.15 * (1.0 - cov)), n_aligned

    @staticmethod
    def _compute_sent_shift_stats(s_recs: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
        c_sh: collections.Counter = collections.Counter()
        v_sh: collections.Counter = collections.Counter()
        v_co: collections.Counter = collections.Counter()
        c_tot = v_tot = 0
        for ci_t, co, _ in s_recs:
            for ca, cb in zip(ci_t, co):
                idx = OUT_IDX.get(cb)
                if idx is None:
                    continue
                sh = _char_shift(ca, cb)
                if ca in VOWELS:
                    v_tot += 1
                    v_co[idx] += 1
                    if sh is not None:
                        v_sh[sh] += 1
                else:
                    c_tot += 1
                    if sh is not None:
                        c_sh[sh] += 1
        return {"c_tot": c_tot, "v_tot": v_tot, "c_sh": c_sh, "v_sh": v_sh, "v_co": v_co}

    def _prior_with_task(self, ca: str, is_f: bool, is_l: bool, task_stats: dict[str, Any]) -> list[float]:
        base = self._prior_vec(ca, is_f, is_l)
        is_v = ca in VOWELS
        tot = task_stats["v_tot"] if is_v else task_stats["c_tot"]
        if tot < 4:
            return base
        out = [0.25 * v for v in base]
        w_t = 0.75
        if is_v:
            _, top_c = task_stats["v_co"].most_common(1)[0]
            if top_c / tot >= 0.45:
                w_col = 0.65
                for idx_k, cnt in task_stats["v_co"].items():
                    out[idx_k] += w_t * w_col * (cnt / tot)
                w_rem = w_t * (1.0 - w_col)
            else:
                w_rem = w_t
            sh_sum = sum(task_stats["v_sh"].values())
            for sh, cnt in task_stats["v_sh"].items():
                ti = _apply_shift(ca, sh)
                if ti is not None:
                    out[ti] += w_rem * (cnt / max(1, sh_sum))
        else:
            sh_sum = sum(task_stats["c_sh"].values())
            for sh, cnt in task_stats["c_sh"].items():
                ti = _apply_shift(ca, sh)
                if ti is not None:
                    out[ti] += w_t * (cnt / max(1, sh_sum))
        s = sum(out)
        if s > 0:
            inv_s = 1.0 / s
            out = [v * inv_s for v in out]
        return out

    def _select_and_fit_v3(
        self, recs_by_sent: list[list[tuple[str, str, dict[str, Any]]]]
    ) -> tuple[str, float, dict[str, Any]]:
        tot_uni: dict[str, list] = {}
        tot_edge: dict[tuple[str, bool, bool], list] = {}
        tot_prev: dict[tuple[str, str], list] = {}
        tot_next: dict[tuple[str, str], list] = {}
        tot_vo: dict[tuple[str, int], list] = {}
        tot_cp: dict[tuple[str, int], list] = {}
        sent_uni, sent_edge, sent_prev, sent_next, sent_vo, sent_cp = [], [], [], [], [], []
        flat_words = []

        per_sent_stats = [self._compute_sent_shift_stats(s_recs) for s_recs in recs_by_sent]
        all_stats = {
            "c_tot": sum(x["c_tot"] for x in per_sent_stats),
            "v_tot": sum(x["v_tot"] for x in per_sent_stats),
            "c_sh": sum((x["c_sh"] for x in per_sent_stats), collections.Counter()),
            "v_sh": sum((x["v_sh"] for x in per_sent_stats), collections.Counter()),
            "v_co": sum((x["v_co"] for x in per_sent_stats), collections.Counter()),
        }

        for s_recs in recs_by_sent:
            su, se, sp, sn, svo, scp = {}, {}, {}, {}, {}, {}
            for ci_t, co, _ in s_recs:
                L = len(ci_t)
                vo = 0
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
                    if ca in VOWELS:
                        _sp_add(tot_vo, (ca, min(vo, 3)), idx)
                        _sp_add(svo, (ca, min(vo, 3)), idx)
                        vo += 1
                    _sp_add(tot_cp, (ca, min(i, 4)), idx)
                    _sp_add(scp, (ca, min(i, 4)), idx)
            sent_uni.append(su)
            sent_edge.append(se)
            sent_prev.append(sp)
            sent_next.append(sn)
            sent_vo.append(svo)
            sent_cp.append(scp)

        excl_stats_list: list[dict[str, Any]] = []
        for s_idx, s_recs in enumerate(recs_by_sent):
            ex_s = per_sent_stats[s_idx]
            excl = {
                "c_tot": all_stats["c_tot"] - ex_s["c_tot"],
                "v_tot": all_stats["v_tot"] - ex_s["v_tot"],
                "c_sh": all_stats["c_sh"] - ex_s["c_sh"],
                "v_sh": all_stats["v_sh"] - ex_s["v_sh"],
                "v_co": all_stats["v_co"] - ex_s["v_co"],
            }
            excl_stats_list.append(excl)
            su, se, sp, sn = sent_uni[s_idx], sent_edge[s_idx], sent_prev[s_idx], sent_next[s_idx]
            for ci_t, co, st_dict in s_recs:
                L = len(ci_t)
                ces = []
                vo = 0
                for i, (ca, cb) in enumerate(zip(ci_t, co)):
                    idx = OUT_IDX.get(cb)
                    if idx is None:
                        continue
                    pc = ci_t[i - 1] if i > 0 else "^"
                    nc = ci_t[i + 1] if i + 1 < L else "$"
                    is_f, is_l = (i == 0), (i == L - 1)
                    p = self._prior_with_task(ca, is_f, is_l, excl)
                    p = _sp_blend_loso(p, tot_uni, su, ca, 1.2)
                    p = _sp_blend_two_loso(p, tot_prev, sp, (ca, pc), tot_next, sn, (ca, nc), 2.5)
                    p = _sp_blend_loso(p, tot_edge, se, (ca, is_f, is_l), 1.6)
                    vtag = min(vo, 3) if ca in VOWELS else -1
                    if ca in VOWELS:
                        vo += 1
                    ces.append((ca, pc, nc, vtag, min(i, 4), idx, p, int(np.argmax(p))))
                if ces:
                    flat_words.append((s_idx, st_dict, ces))

        n_sents = len(recs_by_sent)
        best_mode = "none"
        best_score = -1e9
        best_tables: tuple[dict, dict, dict] = ({}, {}, {})

        modes = list(STATE_MODES_V2) + ["vowel_ord", "char_pos"]
        for mode in modes:
            if mode == "none":
                c_h = c_t = w_h = w_t = 0
                lp = 0.0
                for _, _, ces in flat_words:
                    ok = True
                    for _, _, _, _, _, idx, bp, bmi in ces:
                        c_t += 1
                        if bmi == idx:
                            c_h += 1
                        else:
                            ok = False
                        lp += math.log(bp[idx] if bp[idx] > EPS else EPS)
                    w_t += 1
                    if ok:
                        w_h += 1
                if c_t > 0:
                    sc = (c_h / c_t) + 0.35 * (w_h / max(1, w_t)) + 0.05 * (lp / c_t) + 1e-4
                    if sc > best_score:
                        best_score, best_mode, best_tables = sc, "none", ({}, {}, {})
                continue

            if mode in ("vowel_ord", "char_pos"):
                tbl = tot_vo if mode == "vowel_ord" else tot_cp
                stbl = sent_vo if mode == "vowel_ord" else sent_cp
                sm_k = 1.0 if mode == "vowel_ord" else 1.5
                c_h = c_t = w_h = w_t = 0
                lp = 0.0
                for s_idx, _, ces in flat_words:
                    ok = True
                    for ca, _, _, vt, cpi, idx, bp, _ in ces:
                        kt = vt if mode == "vowel_ord" else cpi
                        p = _sp_blend_loso(bp, tbl, stbl[s_idx], (ca, kt), sm_k) if kt >= 0 else bp
                        c_t += 1
                        if int(np.argmax(p)) == idx:
                            c_h += 1
                        else:
                            ok = False
                        lp += math.log(p[idx] if p[idx] > EPS else EPS)
                    w_t += 1
                    if ok:
                        w_h += 1
                if c_t > 0:
                    sc = (c_h / c_t) + 0.35 * (w_h / max(1, w_t)) + 0.05 * (lp / c_t)
                    if sc > best_score:
                        best_score, best_mode, best_tables = sc, mode, (tbl, {}, {})
                continue

            tot_st, tot_stp, tot_stn = {}, {}, {}
            s_st = [{} for _ in range(n_sents)]
            s_stp = [{} for _ in range(n_sents)]
            s_stn = [{} for _ in range(n_sents)]
            for s_idx, st_dict, ces in flat_words:
                st = st_dict[mode]
                for ca, pc, nc, _, _, idx, _, _ in ces:
                    _sp_add(tot_st, (st, ca), idx)
                    _sp_add(s_st[s_idx], (st, ca), idx)
                    _sp_add(tot_stp, (st, ca, pc), idx)
                    _sp_add(s_stp[s_idx], (st, ca, pc), idx)
                    _sp_add(tot_stn, (st, ca, nc), idx)
                    _sp_add(s_stn[s_idx], (st, ca, nc), idx)
            c_h = c_t = w_h = w_t = 0
            lp = 0.0
            for s_idx, st_dict, ces in flat_words:
                st = st_dict[mode]
                ok = True
                for ca, pc, nc, _, _, idx, bp, _ in ces:
                    p = _sp_blend_loso(bp, tot_st, s_st[s_idx], (st, ca), 1.2)
                    p = _sp_blend_two_loso(p, tot_stp, s_stp[s_idx], (st, ca, pc), tot_stn, s_stn[s_idx], (st, ca, nc), 1.8)
                    c_t += 1
                    if int(np.argmax(p)) == idx:
                        c_h += 1
                    else:
                        ok = False
                    lp += math.log(p[idx] if p[idx] > EPS else EPS)
                w_t += 1
                if ok:
                    w_h += 1
            if c_t > 0:
                sc = (c_h / c_t) + 0.35 * (w_h / max(1, w_t)) + 0.05 * (lp / c_t)
                if sc > best_score:
                    best_score, best_mode, best_tables = sc, mode, (tot_st, tot_stp, tot_stn)

        # Rolling Caesar-shift evaluation across sentence prefix states
        tot_rc: dict[str, dict[Any, collections.Counter]] = {
            "pos": collections.defaultdict(collections.Counter),
            "sent_c8": collections.defaultdict(collections.Counter),
        }
        sent_rc: list[dict[str, dict[Any, collections.Counter]]] = [
            {"pos": collections.defaultdict(collections.Counter), "sent_c8": collections.defaultdict(collections.Counter)}
            for _ in range(n_sents)
        ]
        for s_idx, s_recs in enumerate(recs_by_sent):
            cum_c = 0
            for ci_t, co, st_dict in s_recs:
                pos_k = st_dict["pos"]
                c8_k = cum_c // 8
                cum_c += len(ci_t) + 1
                for ca, cb in zip(ci_t, co):
                    if ca not in VOWELS:
                        sh = _char_shift(ca, cb)
                        if sh is not None:
                            tot_rc["pos"][pos_k][sh] += 1
                            sent_rc[s_idx]["pos"][pos_k][sh] += 1
                            tot_rc["sent_c8"][c8_k][sh] += 1
                            sent_rc[s_idx]["sent_c8"][c8_k][sh] += 1

        roll_table: dict[Any, dict[int, int]] = {}
        for rmode in ("roll:pos", "roll:sent_c8"):
            raw = rmode.split(":")[1]
            c_h = c_t = w_h = w_t = 0
            lp = 0.0
            for s_idx, s_recs in enumerate(recs_by_sent):
                su, se = sent_uni[s_idx], sent_edge[s_idx]
                excl = excl_stats_list[s_idx]
                cum_c = 0
                for ci_t, co, st_dict in s_recs:
                    st_k = st_dict["pos"] if raw == "pos" else (cum_c // 8)
                    cum_c += len(ci_t) + 1
                    ex_sh = tot_rc[raw][st_k] - sent_rc[s_idx][raw][st_k]
                    sh_tot = sum(ex_sh.values())
                    L = len(ci_t)
                    ok = True
                    for i, (ca, cb) in enumerate(zip(ci_t, co)):
                        idx = OUT_IDX.get(cb)
                        if idx is None:
                            continue
                        is_f, is_l = (i == 0), (i == L - 1)
                        p = self._prior_with_task(ca, is_f, is_l, excl)
                        if ca not in VOWELS and sh_tot >= 2:
                            top_cnt = ex_sh.most_common(1)[0][1]
                            if top_cnt / sh_tot >= 0.45:
                                w_r = 0.70
                                rp = [p[j] * (1.0 - w_r) for j in range(N_OUT)]
                                for sh, cnt in ex_sh.items():
                                    ti = _apply_shift(ca, sh)
                                    if ti is not None:
                                        rp[ti] += w_r * (cnt / sh_tot)
                                p = rp
                        p = _sp_blend_loso(p, tot_uni, su, ca, 1.4)
                        p = _sp_blend_loso(p, tot_edge, se, (ca, is_f, is_l), 1.8)
                        c_t += 1
                        if int(np.argmax(p)) == idx:
                            c_h += 1
                        else:
                            ok = False
                        lp += math.log(p[idx] if p[idx] > EPS else EPS)
                    w_t += 1
                    if ok:
                        w_h += 1
            if c_t > 0:
                rsc = (c_h / c_t) + 0.35 * (w_h / max(1, w_t)) + 0.05 * (lp / c_t)
                if rsc > best_score:
                    best_score = rsc
                    best_mode = rmode
                    best_tables = ({}, {}, {})
                    roll_table = {k: dict(v) for k, v in tot_rc[raw].items()}

        tables = {
            "uni": tot_uni,
            "edge": tot_edge,
            "prev": tot_prev,
            "next": tot_next,
            "vo": tot_vo,
            "cp": tot_cp,
            "state": best_tables[0],
            "state_prev": best_tables[1],
            "state_next": best_tables[2],
            "roll_c": roll_table,
            "task_stats": all_stats,
        }
        return best_mode, best_score, tables

    def _predict_word_candidates_v3(
        self,
        tables: dict[str, Any],
        wrapper: tuple[str, tuple[str, Any]],
        core_mode: str,
        state_mode: str,
        q_words: list[str],
        top_k: int = 4,
    ) -> list[tuple[str, float]]:
        lw = q_words[-1]
        ci_t = apply_core_transform_v3(lw, core_mode)
        L = len(ci_t)
        probs = []

        if state_mode.startswith("roll:"):
            raw = state_mode.split(":")[1]
            st_k = (len(q_words) - 1) if raw == "pos" else (sum(len(w) + 1 for w in q_words[:-1]) // 8)
            ex_sh = tables.get("roll_c", {}).get(st_k, {})
            sh_tot = sum(ex_sh.values()) if ex_sh else 0
            for i, ca in enumerate(ci_t):
                is_f, is_l = (i == 0), (i == L - 1)
                p = self._prior_with_task(ca, is_f, is_l, tables["task_stats"])
                if ca not in VOWELS and sh_tot >= 2:
                    top_cnt = max(ex_sh.values())
                    if top_cnt / sh_tot >= 0.45:
                        w_r = 0.70
                        rp = [p[j] * (1.0 - w_r) for j in range(N_OUT)]
                        for sh, cnt in ex_sh.items():
                            ti = _apply_shift(ca, sh)
                            if ti is not None:
                                rp[ti] += w_r * (cnt / sh_tot)
                        p = rp
                p = _sp_blend_full(p, tables["uni"], ca, 1.4)
                p = _sp_blend_full(p, tables["edge"], (ca, is_f, is_l), 1.8)
                probs.append(p)
        else:
            st = _extract_word_states(q_words)[-1].get(state_mode, 0)
            vo = 0
            for i, ca in enumerate(ci_t):
                pc = ci_t[i - 1] if i > 0 else "^"
                nc = ci_t[i + 1] if i + 1 < L else "$"
                is_f, is_l = (i == 0), (i == L - 1)
                p = self._prior_with_task(ca, is_f, is_l, tables["task_stats"])
                p = _sp_blend_full(p, tables["uni"], ca, 1.2)
                p = _sp_blend_two_full(p, tables["prev"], (ca, pc), tables["next"], (ca, nc), 2.5)
                p = _sp_blend_full(p, tables["edge"], (ca, is_f, is_l), 1.6)
                if state_mode == "vowel_ord" and ca in VOWELS:
                    p = _sp_blend_full(p, tables["vo"], (ca, min(vo, 3)), 1.0)
                    vo += 1
                elif state_mode == "char_pos":
                    p = _sp_blend_full(p, tables["cp"], (ca, min(i, 4)), 1.5)
                elif state_mode not in ("none", "vowel_ord", "char_pos"):
                    p = _sp_blend_full(p, tables["state"], (st, ca), 1.2)
                    p = _sp_blend_two_full(
                        p, tables["state_prev"], (st, ca, pc), tables["state_next"], (st, ca, nc), 1.8
                    )
                else:
                    if ca in VOWELS:
                        vo += 1
                probs.append(p)

        core_cands = _beam_decode_probs(probs, beam_width=self.beam_width, top_k=top_k)
        return [(apply_wrapper_v3(lw, cs, wrapper), lp) for cs, lp in core_cands]

    def predict_task(self, support_pairs: list[tuple[str, str]], query_inputs: list[str]) -> list[tuple[str, str]]:
        sent_words = [list(zip(inp.split(" "), out.split(" "))) for inp, out in support_pairs]
        flat_pairs = [p for s in sent_words for p in s]
        wrappers = propose_wrappers_v3(flat_pairs)
        total_words = len(flat_pairs)
        min_aligned = max(2, int(0.25 * total_words))

        hyps: list[tuple[float, tuple[str, tuple[str, Any]], str]] = []
        for w in wrappers:
            stripped_sents = []
            n_aligned = 0
            for s in sent_words:
                asent = []
                for wi, wo in s:
                    co = strip_wrapper_v3(wi, wo, w)
                    if co is not None and len(co) == len(wi) and len(co) >= 1:
                        asent.append((wi, co))
                        n_aligned += 1
                stripped_sents.append(asent)
            if n_aligned < min_aligned:
                continue
            other = sorted(
                ((self._fast_core_prescreen_v3(stripped_sents, cm), cm) for cm in CORE_MODES_V3 if cm != "identity"),
                reverse=True,
            )
            for cm in ("identity", other[0][1], other[1][1], other[2][1]):
                sc, _ = self._score_wrapper_core_loso_v3(stripped_sents, n_aligned, total_words, cm)
                if sc > -1e8:
                    hyps.append((sc, w, cm))

        if not hyps:
            fw = ("none", ("none", None))
            recs = self._build_aligned_records(sent_words, fw, "identity", allow_fallback_truncate=True)
            _, _, tables = self._select_and_fit_v3(recs)
            out = []
            for q in query_inputs:
                c = self._predict_word_candidates_v3(tables, fw, "identity", "none", q.split(" "), top_k=2)
                p1 = c[0][0] if c else q.split(" ")[-1]
                p2 = c[1][0] if len(c) > 1 else p1
                out.append((p1, p2))
            return out

        hyps.sort(key=lambda x: x[0], reverse=True)
        top_hyps = [hyps[0]]
        for h in hyps[1:]:
            if (h[1], h[2]) != (hyps[0][1], hyps[0][2]):
                if h[0] >= hyps[0][0] - 0.15:
                    top_hyps.append(h)
                break

        fitted = []
        for sc_base, w, cm in top_hyps:
            recs = []
            for s in sent_words:
                states = _extract_word_states([wi for wi, _ in s])
                sr = []
                for (wi, wo), st in zip(s, states):
                    co = strip_wrapper_v3(wi, wo, w)
                    if co is not None and len(co) == len(wi) and len(co) >= 1:
                        sr.append((apply_core_transform_v3(wi, cm), co, st))
                recs.append(sr)
            sm, sc_st, tbl = self._select_and_fit_v3(recs)
            fitted.append((sc_base + 0.15 * sc_st, w, cm, sm, tbl))

        fitted.sort(key=lambda x: x[0], reverse=True)
        best = fitted[0]
        runner = fitted[1] if len(fitted) > 1 else None

        preds: list[tuple[str, str]] = []
        for q in query_inputs:
            qw = q.split(" ")
            c1 = self._predict_word_candidates_v3(best[4], best[1], best[2], best[3], qw, top_k=4)
            p1 = c1[0][0]
            pool = list(c1)
            if runner is not None:
                c2 = self._predict_word_candidates_v3(runner[4], runner[1], runner[2], runner[3], qw, top_k=2)
                mp = max(0.0, (best[0] - runner[0]) * 8.0)
                for s_cand, lp in c2:
                    pool.append((s_cand, lp - mp - 0.3))
            pool.sort(key=lambda x: x[1], reverse=True)
            p2 = next((s_cand for s_cand, _ in pool if s_cand and s_cand != p1), p1)
            preds.append((p1, p2))
        return preds


def eval_task_batch_worker_v3(
    args: tuple[Any, list[tuple[str, list[tuple[str, str]], list[str]]]],
) -> list[tuple[str, list[tuple[str, str]]]]:
    model, tasks = args
    return [(tid, model.predict_task(sup, qs)) for tid, sup, qs in tasks]
