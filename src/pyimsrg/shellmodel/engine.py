"""Application of factorized operators to M-scheme vectors (torch, any device).

A word W of a species maps a determinant |s> of the source species space to +-|s'> of the target one.  For
every source sector the maps of all the words of a type are computed once (SpeciesMaps) and grouped by
target sector.  An operator (list of mscheme.Term) between a ket basis and a bra basis becomes a Plan: a list
of items, one per (ket block, word groups), each holding index tensors and a dense coefficient sub-matrix.

Applying an item (X the ket block, rows neutron determinants, columns proton determinants):
  cross:  Y[j, n', p] = s_j(n) X[n, p] (neutron word j, gather rows)  ->  Z = C Y (GEMM over the words)
          -> out^T[p', n'] += s_i(p) Z[i, n', p] (proton word i, scatter columns);
  n2/p2:  the same with a pair annihilation ('aa') gather and a pair creation ('cc') scatter on one axis;
  n1/p1:  weighted maps, out[n'] += w_j s_j(n) X[n] (or on the columns).
The columns (rows for the n2/p2 items on protons) are processed in chunks to bound the work arrays.
"""
import numpy as np
import torch

from .mscheme import WORD_SHAPES, Term, Words
from .space import popcount

CHUNK_ELEMENTS = 1 << 25          # bound on the elements of a work array (Y or Z) per chunk (CPU)
CHUNK_ELEMENTS_GPU = 1 << 27      # same on a GPU (1 GB per work array in float64)


def _apply_word(bits, cre, ann):
    """(dst bits, sign, ok) of the word a+_cre[0] a+_cre[1] .. a_ann[1] a_ann[0] on the determinants `bits`."""
    cur = bits.copy()
    sign = np.ones(len(bits), dtype=np.int64)
    ok = np.ones(len(bits), dtype=bool)
    for k in ann:                                   # a_ann[0] acts first
        bit = np.int64(1) << np.int64(k)
        ok &= (cur & bit) != 0
        sign *= 1 - 2 * (popcount(cur & (bit - 1)) & 1)
        cur = cur ^ bit
    for k in cre[::-1]:                             # then a+_cre[-1], ..., a+_cre[0]
        bit = np.int64(1) << np.int64(k)
        ok &= (cur & bit) == 0
        sign *= 1 - 2 * (popcount(cur & (bit - 1)) & 1)
        cur = cur | bit
    return cur, sign, ok


class SpeciesMaps:
    """Maps of the words `wids` (of a Words list) from the sectors of `src` to those of `dst`:
    maps[src key][dst key] = (word ids, src indices, dst indices, signs) (numpy).  One vectorized pass per word
    over all the determinants of `src`."""

    def __init__(self, src, dst, words, wids):
        nc, na = WORD_SHAPES[words.kind]
        assert dst.n == src.n + nc - na
        self.words = words
        cre, ann = words.cre[wids], words.ann[wids]
        bits = src.cat_bits
        parts = []
        for k in range(len(wids)):
            cur, sign, ok = _apply_word(bits, cre[k], ann[k])
            idx = np.flatnonzero(ok)
            if len(idx) == 0:
                continue
            cur = cur[idx]
            pos = np.searchsorted(dst.sorted_bits, cur)
            pos = np.minimum(pos, max(len(dst.sorted_bits) - 1, 0))
            found = dst.sorted_bits[pos] == cur if len(dst.sorted_bits) else np.zeros(len(cur), dtype=bool)
            idx, pos = idx[found], pos[found]
            if len(idx) == 0:
                continue
            parts.append((np.full(len(idx), wids[k], dtype=np.int64), src.cat_sector[idx], src.cat_local[idx],
                          dst.sorted_sector[pos], dst.sorted_local[pos], sign[idx]))
        self.maps = {}
        if not parts:
            return
        W, Ss, S, Ds, D, G = (np.concatenate([p[i] for p in parts]) for i in range(6))
        key = Ss * max(len(dst.keys), 1) + Ds
        order = np.argsort(key, kind="stable")
        W, Ss, S, Ds, D, G, key = W[order], Ss[order], S[order], Ds[order], D[order], G[order], key[order]
        bounds = np.flatnonzero(np.diff(key)) + 1
        for sl in np.split(np.arange(len(key)), bounds):
            skey, tkey = src.keys[Ss[sl[0]]], dst.keys[Ds[sl[0]]]
            self.maps.setdefault(skey, {})[tkey] = (W[sl], S[sl], D[sl], G[sl])


class _Cache:
    def __init__(self):
        self.spaces = {}
        self.maps = {}


def _maps(cache, src, dst, words, wids):
    key = (id(src), id(dst), words.kind, words.n, wids.tobytes())
    if key not in cache.maps:
        cache.maps[key] = SpeciesMaps(src, dst, words, wids)
    return cache.maps[key]


def _cat(parts, k, dtype=np.int64):
    return np.concatenate([p[k] for p in parts]).astype(dtype) if parts else np.zeros(0, dtype=dtype)


def _rowmap(src_segs, dst_segs, src_off=None):
    """(source rows, target rows) of the neutron sectors present in both segment tables; `src_off` replaces
    the source offsets (intermediate row spaces)."""
    rs, rd = [], []
    for kn, (r0, n) in dst_segs.items():
        if src_off is not None:
            if kn not in src_off:
                continue
            s0 = src_off[kn]
        elif kn in src_segs:
            s0 = src_segs[kn][0]
        else:
            continue
        rs.append(np.arange(s0, s0 + n))
        rd.append(np.arange(r0, r0 + n))
    if not rs:
        return None, None
    return np.concatenate(rs), np.concatenate(rd)


class Plan:
    """An operator (list of Terms) between ket basis `bk` and bra basis `bb` (same species m-states).

    `spaces(species, n, refined)` returns a SpeciesSpace (refined: with the truncation sums in the sector keys;
    the intermediate (N-2)/(Z-2) spaces of the two-body terms are not refined).  Items, per ket block:
      one_n  (rows):     out[jb][D] += c X[S]                             (all neutron segments merged)
      one_p  (columns):  out^T[jb][D, rb] += c X^T[S, rk]
      same_n (rows):     Y = gather(aa words) -> Z = C Y -> out[jb][Dl] += Z[il, Sl]
      same_p (columns):  the same on X^T, scattered into every target proton sector with its row map
      cross:             Y = gather(neutron words) into the concatenated target neutron sectors -> Z = C Y ->
                         out^T[jb][Dp, rb] += Z[ip, ri, Sp] for every target proton sector."""

    def __init__(self, terms, bk, bb, spaces, device, dtype=torch.float64, cache=None):
        self.bk, self.bb = bk, bb
        self.device, self.dtype = device, dtype
        self.chunk = CHUNK_ELEMENTS_GPU if torch.device(device).type == "cuda" else CHUNK_ELEMENTS
        self.items = []
        cache = cache if cache is not None else _Cache()
        pms, nms = bk.pspace.ms, bk.nspace.ms
        for t in terms:
            if t.kind in ("p1", "n1"):
                self._one(t, cache, pms if t.kind == "p1" else nms, t.kind == "p1")
            elif t.kind in ("p2", "n2"):
                self._same(t, cache, pms if t.kind == "p2" else nms, t.kind == "p2", spaces)
            else:
                self._cross(t, cache, pms, nms)

    def _t(self, x, dtype=torch.int64):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=self.device)

    def _rows(self, rk, rb, nk, nb):
        """Row maps as tensors, None when the rows are identical."""
        if rk is None:
            return None
        if len(rk) == nk == nb and np.array_equal(rk, np.arange(nk)) and np.array_equal(rb, rk):
            return None
        return (self._t(rk), self._t(rb))

    # ---------------------------------------------------------------- one-body, one species
    def _one(self, t, cache, ms, proton):
        words = Words(ms.n, "ca")
        wids = np.flatnonzero(t.C != 0)
        if len(wids) == 0:
            return
        bk, bb = self.bk, self.bb
        if proton:
            mp = _maps(cache, bk.pspace, bb.pspace, words, wids)
            for ib, (kp, segs, off, nr, npr) in enumerate(bk.blocks):
                for tkey, (W, S, D, G) in mp.maps.get(kp, {}).items():
                    jb = bb.index.get(tkey)
                    if jb is None:
                        continue
                    rk, rb = _rowmap(segs, bb.blocks[jb][1])
                    if rk is None:
                        continue
                    self.items.append(("one_p", ib, jb, self._t(S), self._t(D), self._t(t.C[W] * G, self.dtype),
                                       self._rows(rk, rb, nr, bb.blocks[jb][3])))
        else:
            mp = _maps(cache, bk.nspace, bb.nspace, words, wids)
            for ib, (kp, segs, off, nr, npr) in enumerate(bk.blocks):
                jb = bb.index.get(kp)
                if jb is None:
                    continue
                tsegs = bb.blocks[jb][1]
                parts = []
                for kn, (r0, n) in segs.items():
                    for tkey, (W, S, D, G) in mp.maps.get(kn, {}).items():
                        if tkey in tsegs:
                            parts.append((r0 + S, tsegs[tkey][0] + D, t.C[W] * G))
                if parts:
                    self.items.append(("one_n", ib, jb, self._t(_cat(parts, 0)), self._t(_cat(parts, 1)),
                                       self._t(_cat(parts, 2, np.float64), self.dtype)))

    # ---------------------------------------------------------------- two-body, one species
    def _same(self, t, cache, ms, proton, spaces):
        species = "p" if proton else "n"
        bk, bb = self.bk, self.bb
        sp_k = bk.pspace if proton else bk.nspace
        sp_b = bb.pspace if proton else bb.nspace
        if sp_k.n < 2:
            return
        mid = spaces(species, sp_k.n - 2, False)
        cw, aw = Words(ms.n, "cc"), Words(ms.n, "aa")
        rows_nz = np.flatnonzero(np.any(t.C != 0, axis=1))
        cols_nz = np.flatnonzero(np.any(t.C != 0, axis=0))
        right = _maps(cache, sp_k, mid, aw, cols_nz)
        left = _maps(cache, mid, sp_b, cw, rows_nz)
        for ib, (kp, segs, off, nr, npr) in enumerate(bk.blocks):
            if proton:
                for mkey, (Wr, Sr, Dr, Gr) in right.maps.get(kp, {}).items():
                    targets = []
                    lwords = []
                    for tkey, (Wl, Sl, Dl, Gl) in left.maps.get(mkey, {}).items():
                        jb = bb.index.get(tkey)
                        if jb is None:
                            continue
                        rk, rb = _rowmap(segs, bb.blocks[jb][1])
                        if rk is None:
                            continue
                        targets.append((jb, Wl, Sl, Dl, Gl, rk, rb))
                        lwords.append(Wl)
                    if not targets:
                        continue
                    ur, ir = np.unique(Wr, return_inverse=True)
                    ul = np.unique(np.concatenate(lwords))
                    C = t.C[np.ix_(ul, ur)]
                    if not np.any(C):
                        continue
                    tg = []
                    for jb, Wl, Sl, Dl, Gl, rk, rb in targets:
                        il = np.searchsorted(ul, Wl)
                        tg.append((jb, self._t(il), self._t(Sl), self._t(Dl), self._t(Gl, self.dtype),
                                   self._rows(rk, rb, nr, bb.blocks[jb][3])))
                    self.items.append(("same_p", ib, mid.size(mkey), self._t(ir), self._t(Sr), self._t(Dr),
                                       self._t(Gr, self.dtype), self._t(C, self.dtype), tg))
            else:
                jb = bb.index.get(kp)
                if jb is None:
                    continue
                tsegs = bb.blocks[jb][1]
                rparts = {}
                for kn, (r0, n) in segs.items():
                    for mkey, (Wr, Sr, Dr, Gr) in right.maps.get(kn, {}).items():
                        rparts.setdefault(mkey, []).append((Wr, r0 + Sr, Dr, Gr))
                for mkey, parts in rparts.items():
                    lparts = []
                    for tkey, (Wl, Sl, Dl, Gl) in left.maps.get(mkey, {}).items():
                        if tkey in tsegs:
                            lparts.append((Wl, Sl, tsegs[tkey][0] + Dl, Gl))
                    if not lparts:
                        continue
                    Wr, Sr, Dr, Gr = (_cat(parts, i) for i in range(4))
                    Wl, Sl, Dl, Gl = (_cat(lparts, i) for i in range(4))
                    ur, ir = np.unique(Wr, return_inverse=True)
                    ul, il = np.unique(Wl, return_inverse=True)
                    C = t.C[np.ix_(ul, ur)]
                    if not np.any(C):
                        continue
                    self.items.append(("same_n", ib, jb, mid.size(mkey),
                                       self._t(ir), self._t(Sr), self._t(Dr), self._t(Gr, self.dtype),
                                       self._t(C, self.dtype),
                                       self._t(il), self._t(Sl), self._t(Dl), self._t(Gl, self.dtype)))

    # ---------------------------------------------------------------- proton word x neutron word
    def _cross(self, t, cache, pms, nms):
        bk, bb = self.bk, self.bb
        pw, nw = Words(pms.n, t.ptype), Words(nms.n, t.ntype)
        rows_nz = np.flatnonzero(np.any(t.C != 0, axis=1))
        cols_nz = np.flatnonzero(np.any(t.C != 0, axis=0))
        nmaps = _maps(cache, bk.nspace, bb.nspace, nw, cols_nz)
        pmaps = _maps(cache, bk.pspace, bb.pspace, pw, rows_nz)
        n_nops = sum(WORD_SHAPES[t.ntype])
        sgn = -1.0 if (n_nops * bk.Z) % 2 else 1.0
        for ib, (kp, segs, off, nr, npr) in enumerate(bk.blocks):
            # neutron words: group the targets by (2M, parity); intermediate rows = their sectors concatenated
            groups = {}
            for kn, (r0, n) in segs.items():
                for tkey, (W, S, D, G) in nmaps.maps.get(kn, {}).items():
                    groups.setdefault(tkey[:2], {}).setdefault(tkey, []).append((W, r0 + S, D, G))
            pt = pmaps.maps.get(kp, {})
            for mp_key, per in groups.items():
                ioff, nint = {}, 0
                for tkey in sorted(per):
                    ioff[tkey] = nint
                    nint += bb.nspace.size(tkey)
                parts = [(W, S, ioff[tkey] + D, G) for tkey, lst in per.items() for (W, S, D, G) in lst]
                Wn, Sn, Dn, Gn = (_cat(parts, i) for i in range(4))
                targets, pwords = [], []
                for pkey, (Wp, Sp, Dp, Gp) in pt.items():
                    if pkey[:2] != (bb.M2 - mp_key[0], (bb.parity - mp_key[1]) % 2):
                        continue
                    jb = bb.index.get(pkey)
                    if jb is None:
                        continue
                    ri, rb = _rowmap(None, bb.blocks[jb][1], src_off=ioff)
                    if ri is None:
                        continue
                    targets.append((jb, Wp, Sp, Dp, Gp, ri, rb))
                    pwords.append(Wp)
                if not targets:
                    continue
                un, in_ = np.unique(Wn, return_inverse=True)
                up = np.unique(np.concatenate(pwords))
                C = t.C[np.ix_(up, un)] * sgn
                if not np.any(C):
                    continue
                tg = []
                for jb, Wp, Sp, Dp, Gp, ri, rb in targets:
                    order = np.argsort(Sp, kind="stable")
                    ip = np.searchsorted(up, Wp)
                    tg.append((jb, self._t(ip[order]), self._t(Sp[order]), self._t(Dp[order]),
                               self._t(Gp[order], self.dtype), self._rows(ri, rb, nint, bb.blocks[jb][3])))
                self.items.append(("cross", ib, nint, self._t(in_), self._t(Sn), self._t(Dn),
                                   self._t(Gn, self.dtype), self._t(C, self.dtype), tg))

    # ---------------------------------------------------------------- application
    def apply(self, x, out=None):
        bk, bb = self.bk, self.bb
        if out is None:
            out = torch.zeros(bb.dim, dtype=self.dtype, device=self.device)
        outT = {}
        XT = {}

        def xt(ib):
            if ib not in XT:
                XT[ib] = bk.view(x, ib).T.contiguous()
            return XT[ib]

        def ot(jb):
            if jb not in outT:
                _, _, _, nr, npr = bb.blocks[jb]
                outT[jb] = torch.zeros((npr, nr), dtype=self.dtype, device=self.device)
            return outT[jb]

        def put(tgt, D, rows, vals):
            """tgt[D, rows] += vals (all the columns when rows is None)."""
            if rows is None:
                tgt.index_add_(0, D, vals)
            else:
                rk, rb = rows
                tgt.index_put_((D[:, None], rb[None, :]), vals[:, rk], accumulate=True)

        for it in self.items:
            kind = it[0]
            if kind == "one_n":
                _, ib, jb, S, D, coef = it
                bb.view(out, jb).index_add_(0, D, bk.view(x, ib)[S] * coef[:, None])
            elif kind == "one_p":
                _, ib, jb, S, D, coef, rows = it
                put(ot(jb), D, rows, xt(ib)[S] * coef[:, None])
            elif kind == "same_n":
                _, ib, jb, nmid, ir, Sr, Dr, Gr, C, il, Sl, Dl, Gl = it
                X = bk.view(x, ib)
                tgt = bb.view(out, jb)
                nr, nl = C.shape[1], C.shape[0]
                ncol = X.shape[1]
                cw = max(1, min(ncol, self.chunk // max(1, max(nr, nl) * nmid)))
                for c0 in range(0, ncol, cw):
                    c1 = min(ncol, c0 + cw)
                    Y = torch.zeros((nr * nmid, c1 - c0), dtype=self.dtype, device=self.device)
                    Y.index_copy_(0, ir * nmid + Dr, X[Sr, c0:c1] * Gr[:, None])
                    Z = (C @ Y.view(nr, -1)).view(nl * nmid, c1 - c0)
                    tgt[:, c0:c1].index_add_(0, Dl, Z[il * nmid + Sl] * Gl[:, None])
            elif kind == "same_p":
                _, ib, nmid, ir, Sr, Dr, Gr, C, tg = it
                X = xt(ib)                       # [proton, ket rows]
                nr, nl = C.shape[1], C.shape[0]
                ncol = X.shape[1]
                cw = max(1, min(ncol, self.chunk // max(1, max(nr, nl) * nmid)))
                for c0 in range(0, ncol, cw):
                    c1 = min(ncol, c0 + cw)
                    Y = torch.zeros((nr * nmid, c1 - c0), dtype=self.dtype, device=self.device)
                    Y.index_copy_(0, ir * nmid + Dr, X[Sr, c0:c1] * Gr[:, None])
                    Z = (C @ Y.view(nr, -1)).view(nl * nmid, c1 - c0)
                    for jb, il, Sl, Dl, Gl, rows in tg:
                        vals = Z[il * nmid + Sl] * Gl[:, None]
                        if rows is None and c1 - c0 == ncol:
                            ot(jb).index_add_(0, Dl, vals)
                        else:
                            rk, rb = rows if rows is not None else (None, None)
                            if rk is None:
                                ot(jb)[:, c0:c1].index_add_(0, Dl, vals)
                            else:
                                m = (rk >= c0) & (rk < c1)
                                ot(jb).index_put_((Dl[:, None], rb[m][None, :]), vals[:, rk[m] - c0],
                                                  accumulate=True)
            else:
                _, ib, nint, in_, Sn, Dn, Gn, C, tg = it
                X = bk.view(x, ib)
                nr, nl = C.shape[1], C.shape[0]
                ncol = X.shape[1]
                cw = max(1, min(ncol, self.chunk // max(1, max(nr, nl) * nint)))
                for c0 in range(0, ncol, cw):
                    c1 = min(ncol, c0 + cw)
                    Y = torch.zeros((nr * nint, c1 - c0), dtype=self.dtype, device=self.device)
                    Y.index_copy_(0, in_ * nint + Dn, X[Sn, c0:c1] * Gn[:, None])
                    Z = (C @ Y.view(nr, -1)).view(nl, nint, c1 - c0)
                    for jb, ip, Sp, Dp, Gp, rows in tg:
                        if cw < ncol:
                            e0 = int(torch.searchsorted(Sp, torch.tensor(c0, device=self.device)))
                            e1 = int(torch.searchsorted(Sp, torch.tensor(c1, device=self.device)))
                            ipk, Spk, Dpk, Gpk = ip[e0:e1], Sp[e0:e1] - c0, Dp[e0:e1], Gp[e0:e1]
                        else:
                            ipk, Spk, Dpk, Gpk = ip, Sp, Dp, Gp
                        put(ot(jb), Dpk, rows, Z[ipk, :, Spk] * Gpk[:, None])
        for jb, m in outT.items():
            bb.view(out, jb).add_(m.T)
        return out


def jplus_terms(pms, nms, sign=+1):
    """J_+ (sign +1) or J_- (sign -1) as one-body Terms of each species."""
    terms = []
    for kind, ms in (("p1", pms), ("n1", nms)):
        w = np.zeros(ms.n * ms.n)
        for k in range(ms.n):
            j2, m2 = int(ms.j2[k]), int(ms.m2[k])
            m2t = m2 + 2 * sign
            if abs(m2t) > j2:
                continue
            kt = ms.index[(int(ms.orbit[k]), m2t)]
            j, m = j2 / 2, m2 / 2
            w[kt * ms.n + k] = np.sqrt(j * (j + 1) - m * (m + sign))
        terms.append(Term(kind, w))
    return terms
