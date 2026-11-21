"""Particle-hole [X^(2), Y^(2)] term for a scalar X and a spherical tensor Y (Commutator::comm222_phst).

Port of comm222_phst (TensorCommutators.cc) and of the transforms it uses:

* DoPandyaTransformation_SingleChannel (Commutator.cc), "transpose" orientation, with the
  bra channel of opposite parity when X changes parity (InitializePandya);
* DoTensorPandyaTransformation_SingleChannel (TensorCommutators.cc);
* AddInverseTensorPandyaTransformation (TensorCommutators.cc).

As in pandya.py, each transform runs over one flat list of matrix elements and python
loops only over the intermediate angular momenta.  The flat lists are not stored: the
elements of a chunk are regenerated from compact per-block descriptors (the blocks are
contiguous ranges of the flat output), so memory stays bounded at large emax.

The 9j symbols {j1 j2 A; j3 j4 B; C D Lambda} come from NineJTable, a compact table over
the needed index ranges only (j-quadruple x A x B-A x C x D-C), computed once per model
space and Lambda from 6j symbols as in ModelSpace::GetNineJ.  Entries with |9j| < 1e-10 are
zeroed (imsrg++ skips them).  For Lambda = 0, imsrg++ uses the 6j reduction of the 9j, which
is the same number, so the same table is used.
"""
import math

import numpy as np
import torch

from .. import config
from ..angmom.wigner import sixj_array
from .tables import expand as _expand, gather as _g, get_tables, get_layout_tables

SQRT2 = math.sqrt(2.0)
CHUNK = 1 << 20
# Elements per chunk when expanded over an intermediate J.  On a CPU the size does not change the
# speed, so chunks stay small (less memory); on a GPU small chunks are dominated by kernel launches
# (2^16 -> 2^20 makes the E2 commutator 3x faster at emax 10 on an H100, for ~5 GB of temporaries).
ECHUNK = {"cpu": 1 << 16, "cuda": 1 << 20}


def _echunk():
    return ECHUNK.get(config.device.type, ECHUNK["cpu"])


def _sgn(n):
    """(-1)^n for integer tensors."""
    return 1.0 - 2.0 * torch.remainder(n, 2).to(config.DTYPE)


def _hsign(op):
    return 1 if op.herm == 1 else -1


def _chunks(n, size=CHUNK):
    for s in range(0, n, size):
        yield s, min(n, s + size)


def _hats(n):
    return torch.sqrt(2.0 * torch.arange(n, device=config.device, dtype=config.DTYPE) + 1.0)


def _chbase(tab, a, b):
    """Channel index of the pair (a, b) minus 6J."""
    return 2 * ((tab.tz2[a] + tab.tz2[b]) // 2 + 1) + (tab.l[a] + tab.l[b]) % 2


def _ccbase(tab, a, b):
    """Cross-coupled channel index of the pair (a, b) minus 6J."""
    return 2 * (torch.abs(tab.tz2[a] - tab.tz2[b]) // 2 + 1) + (tab.l[a] + tab.l[b]) % 2


def _locate(starts_t, s, e, ncols_t):
    """Block id, row and column of the flat positions s..e-1 of row-major blocks starting at starts_t."""
    pos = torch.arange(s, e, device=config.device)
    blk = torch.searchsorted(starts_t, pos, right=True) - 1
    loc = pos - starts_t[blk]
    nc = ncols_t[blk]
    row = loc // nc
    return blk, row, loc - row * nc, pos


# ----------------------------------------------------------------------------- 9j table

class NineJTable:
    """{j1 j2 A; j3 j4 B; C D Lam} for all orbit j's, |9j| < 1e-10 set to 0.

    Quad q = ((i1*nj + i2)*nj + i3)*nj + i4 (j = i + 1/2) owns a dense block [A, B-A+Lam, C, D-C+Lam]
    with A in j1 x j2 and C in j1 x j3, starting at ``off[q]``.
    9j = sum_x (-1)^(2x) (2x+1) {j1 j2 A; B Lam x} {j3 j4 B; j2 x D} {C D Lam; x j1 j3}  (ModelSpace::GetNineJ).
    """

    def __init__(self, ms, Lam):
        nj = (ms.one_body_jmax + 1) // 2
        W = 2 * Lam + 1
        JM = ms.Jmax + 1
        jj = 2 * np.arange(nj) + 1
        nmin = np.minimum(jj[:, None], jj[None, :]) + 1             # number of J in j_a x j_b
        size = nmin[:, :, None, None] * nmin[:, None, :, None] * W * W * np.ones((1, 1, 1, nj), dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(size.ravel())])
        self.nj, self.W, self.Lam = nj, W, Lam
        dx = np.arange(W) - Lam
        dB = np.arange(W) - Lam
        J = np.arange(JM)
        # T1[i1, i2, A, dB, dx] = {j1 j2 A; B Lam x},  x = j1 + dx
        i1, i2, A, b_, x_ = np.meshgrid(np.arange(nj), np.arange(nj), J, dB, dx, indexing="ij")
        T1 = sixj_array(jj[i1], jj[i2], 2 * A, 2 * (A + b_), 2 * Lam, jj[i1] + 2 * x_)
        # T3[i1, i3, C, dD, dx] = {C D Lam; x j1 j3},  D = C + dD
        i1, i3, C, d_, x_ = np.meshgrid(np.arange(nj), np.arange(nj), J, dB, dx, indexing="ij")
        T3 = sixj_array(2 * C, 2 * (C + d_), 2 * Lam, jj[i1] + 2 * x_, jj[i1], jj[i3])
        data = np.zeros(off[-1])
        nx = nj + Lam                                                # x can exceed the largest orbit j
        ii3, ii4, BB, XX, DD = np.meshgrid(np.arange(nj), np.arange(nj), J, np.arange(nx), J, indexing="ij")
        for i2 in range(nj):
            # T2[i3, i4, B, ix, D] = {j3 j4 B; j2 x D}
            T2 = sixj_array(jj[ii3], jj[ii4], 2 * BB, jj[i2], 2 * XX + 1, 2 * DD)
            for i1 in range(nj):
                Amin, nA = abs(jj[i1] - jj[i2]) // 2, nmin[i1, i2]
                A = Amin + np.arange(nA)[:, None]                    # [A, dB]
                B = A + dB[None, :]
                Bc = np.clip(B, 0, JM - 1)
                for i3 in range(nj):
                    Cmin, nC = abs(jj[i1] - jj[i3]) // 2, nmin[i1, i3]
                    Cv = Cmin + np.arange(nC)[:, None]               # [C, dD]
                    D = Cv + dB[None, :]
                    Dc = np.clip(D, 0, JM - 1)
                    ok = ((B >= 0) & (B < JM))[None, :, :, None, None] & ((D >= 0) & (D < JM))[None, None, None, :, :]
                    acc = np.zeros((nj, nA, W, nC, W))
                    for k in range(W):
                        x2 = jj[i1] + 2 * dx[k]
                        if x2 <= 0:
                            continue
                        t1 = T1[i1, i2, A, np.arange(W)[None, :], k]                 # [A, dB]
                        t3 = T3[i1, i3, Cv, np.arange(W)[None, :], k]                # [C, dD]
                        t2 = T2[i3][:, Bc[:, :, None, None], (x2 - 1) // 2, Dc[None, None, :, :]]
                        acc -= (x2 + 1) * t1[None, :, :, None, None] * t2 * t3[None, None, None, :, :]
                    acc = np.where(ok, acc, 0.0)
                    q0 = ((i1 * nj + i2) * nj + i3) * nj
                    data[off[q0]:off[q0 + nj]] = acc.ravel()
        data[np.abs(data) < 1e-10] = 0.0
        self.off = config.to_index(off[:-1])
        self.data = config.to_device(data)

    def base(self, tab, i1, i2, i3, i4, C, D):
        """Per-element (base, stride, Amin): 9j(A, B) = data[base + ((A - Amin)*W + B - A + Lam) * stride]."""
        nj, W = self.nj, self.W
        q = ((tab.jidx[i1] * nj + tab.jidx[i2]) * nj + tab.jidx[i3]) * nj + tab.jidx[i4]
        j1, j2, j3 = tab.j2[i1], tab.j2[i2], tab.j2[i3]
        Cmin = torch.abs(j1 - j3) // 2
        stride = (torch.minimum(j1, j3) + 1) * W
        base = self.off[q] + (C - Cmin) * W + (D - C + self.Lam)
        return base, stride, torch.abs(j1 - j2) // 2


def get_ninej_table(ms, Lam):
    key = ("ninej_table", Lam)
    if key not in ms.cache:
        with config.profiler.time("NineJTable"):
            ms.cache[key] = NineJTable(ms, Lam)
    return ms.cache[key]


# ----------------------------------------------------------------------------- channel structure

class _CCStructure:
    """Cross-coupled kets of all channels (concatenated), ph kets (hh then ph) and ket phase vectors."""

    def __init__(self, ms):
        cc = ms.cc_channels
        self.nch = len(cc)
        self.J = np.array([c.J for c in cc])
        self.parity = np.array([c.parity for c in cc])
        self.Tz = np.array([c.Tz for c in cc])
        self.nk = np.array([c.nkets for c in cc], dtype=np.int64)
        ph = [np.concatenate([c.kets_hh, c.kets_ph]).astype(np.int64) for c in cc]
        self.nph = np.array([len(x) for x in ph], dtype=np.int64)
        self.koff = np.concatenate([[0], np.cumsum(self.nk)])
        self.phoff = np.concatenate([[0], np.cumsum(self.nph)])
        cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64)
        P = cat([c.p for c in cc]).astype(np.int64)
        Q = cat([c.q for c in cc]).astype(np.int64)
        phP = cat([c.p[x] for c, x in zip(cc, ph)]).astype(np.int64)
        phQ = cat([c.q[x] for c, x in zip(cc, ph)]).astype(np.int64)
        ti = config.to_index
        self.P, self.Q, self.phP, self.phQ = ti(P), ti(Q), ti(phP), ti(phQ)
        sk = np.where(((ms.j2[P] + ms.j2[Q]) // 2) % 2 == 0, 1.0, -1.0)
        sph = np.where(((ms.j2[phP] + ms.j2[phQ]) // 2) % 2 == 0, 1.0, -1.0)
        self.sk = [config.to_device(sk[self.koff[c]:self.koff[c + 1]]) for c in range(self.nch)]
        self.sph = [config.to_device(sph[self.phoff[c]:self.phoff[c + 1]]) for c in range(self.nch)]

    def flip(self, ch, parity):
        """Channel with the same J, Tz and parity changed by ``parity``."""
        return ch - ch % 2 + (ch % 2 + parity) % 2


def _cc_structure(ms):
    if "tpandya_cc" not in ms.occ_cache:
        ms.occ_cache["tpandya_cc"] = _CCStructure(ms)
    return ms.occ_cache["tpandya_cc"]


def _gather(tab, lt, hsign, J1, J2, a, b, c, d):
    """Flat index and factor of the unnormalized <ab J1| O |cd J2> (TwoBodyME::GetTBME_J); J1, J2 python ints."""
    lb = tab.ket_local[J1][a, b]
    lk = tab.ket_local[J2][c, d]
    chb = tab.chan[J1][a, b]
    chk = tab.chan[J2][c, d]
    valid = (lb >= 0) & (lk >= 0)
    dir_ = lt.bid[chb, chk]
    tra_ = lt.bid[chk, chb]
    use_d = valid & (chb <= chk) & (dir_ >= 0)
    use_t = valid & (chb > chk) & (tra_ >= 0)
    ib = torch.where(use_d, dir_, torch.where(use_t, tra_, 0))
    row = torch.where(use_d, lb, lk)
    col = torch.where(use_d, lk, lb)
    ok = use_d | use_t
    flat = torch.where(ok, lt.offsets[ib] + row * lt.ncols[ib] + col, 0)
    fac = tab.pair_phase[J1][a, b] * tab.pair_phase[J2][c, d]
    if J1 != J2 or hsign != 1:
        fac = torch.where(use_t, fac * (hsign * (-1) ** (J1 - J2)), fac)
    fac = fac * torch.where(a == b, SQRT2, 1.0) * torch.where(c == d, SQRT2, 1.0)
    return flat, torch.where(ok, fac, 0.0)


# ----------------------------------------------------------------------------- scalar Pandya of X

def pandya_scalar_transpose(X, cs):
    """X_bar^T for every cc channel k: (nk, 2 nph(k')) block, k' = k with parity changed by X.

    Element (ket cd, bra ab) = hX (n_a - n_b) * (-sum_J (2J+1) {ja jb J_k; jc jd J} X^J_adcb)
    (DoPandyaTransformation_SingleChannel, orientation "transpose").  Returns (flat, offsets).
    """
    ms = X.ms
    tab = get_tables(ms)
    lt = get_layout_tables(X.layout)
    six = tab.sixj
    occ = config.to_device(ms.occ)
    hX = _hsign(X)
    kets = [k for k in ms.sorted_cc_channels]
    bras = [cs.flip(k, X.parity) for k in kets]
    sizes = np.array([cs.nk[k] * 2 * cs.nph[b] for k, b in zip(kets, bras)], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    xoff = -np.ones(cs.nch, dtype=np.int64)
    xoff[kets] = starts[:-1]
    out = torch.zeros(int(starts[-1]), dtype=config.DTYPE, device=config.device)
    if starts[-1] == 0:
        return out, xoff
    ti = config.to_index
    starts_t = ti(starts)
    ncols_t = ti(2 * cs.nph[bras])
    nph_t = ti(cs.nph[bras])
    kk_t = ti(np.array(kets))
    koff_t, phoff_t = ti(cs.koff[kets]), ti(cs.phoff[bras])
    for s, e in _chunks(int(starts[-1])):
        blk, iket, ibra, pos = _locate(starts_t, s, e, ncols_t)
        nph = nph_t[blk]
        swap = ibra >= nph
        iph = phoff_t[blk] + torch.where(swap, ibra - nph, ibra)
        pa, pb = cs.phP[iph], cs.phQ[iph]
        a, b = torch.where(swap, pb, pa), torch.where(swap, pa, pb)
        c, d = cs.P[koff_t[blk] + iket], cs.Q[koff_t[blk] + iket]
        Jcc = kk_t[blk] // 6
        ja, jb, jc, jd = tab.j2[a], tab.j2[b], tab.j2[c], tab.j2[d]
        ia, ib, ic, id_ = tab.jidx[a], tab.jidx[b], tab.jidx[c], tab.jidx[d]
        Jmin = torch.maximum(torch.abs(ja - jd), torch.abs(jc - jb)) // 2
        Jmax = torch.minimum(ja + jd, jc + jb) // 2
        acc = torch.zeros(e - s, dtype=config.DTYPE, device=config.device)
        for J in range(int(Jmin.min()), int(Jmax.max()) + 1):
            flat, fac = _gather(tab, lt, hX, J, J, a, d, c, b)
            w = torch.where((Jmin <= J) & (J <= Jmax), (2 * J + 1) * six[ia, ib, Jcc, ic, id_, J], 0.0)
            acc -= w * fac * X.two.data[flat]
        out[s:e] = hX * (occ[a] - occ[b]) * acc
    return out, xoff


# ----------------------------------------------------------------------------- tensor Pandya of Y

def pandya_tensor(Y, cs, tblocks, nine):
    """Y_bar for the cc channel pairs ``tblocks`` = [(r, c)]: (2 nph(r), nk(c)) blocks, flat.

    Element (bra ab, ket cd) = -sum_{J1 J2} hat(J1 J2 J_r J_c) (-1)^(jb+jd+J_c+J2)
    {ja jd J1; jb jc J2; J_r J_c Lam} Y^{J1 J2}_adcb  (DoTensorPandyaTransformation_SingleChannel).
    Each element is expanded over its own J1 range, the python loop runs over J2 - J1 only.
    """
    ms = Y.ms
    tab = get_tables(ms)
    lt = get_layout_tables(Y.layout)
    hY = _hsign(Y)
    Lam, W = Y.rank_J, 2 * Y.rank_J + 1
    N, nch = ms.norbits, ms.n_channels
    sizes = np.array([2 * cs.nph[r] * cs.nk[c] for r, c in tblocks], dtype=np.int64)
    for i, (r, c) in enumerate(tblocks):
        if (cs.parity[r] + cs.parity[c] + Y.parity) % 2 or not abs(cs.J[r] - cs.J[c]) <= Lam <= cs.J[r] + cs.J[c]:
            sizes[i] = 0  # early return of the C++ routine: block stays zero
    starts = np.concatenate([[0], np.cumsum(sizes)])
    out = torch.zeros(int(starts[-1]), dtype=config.DTYPE, device=config.device)
    if starts[-1] == 0:
        return out, starts
    ti = config.to_index
    rr = np.array([r for r, _ in tblocks])
    cc = np.array([c for _, c in tblocks])
    starts_t = ti(starts)
    ncols_t = ti(cs.nk[cc])
    nph_t = ti(cs.nph[rr])
    phoff_t, koff_t = ti(cs.phoff[rr]), ti(cs.koff[cc])
    Jr_t, Jc_t = ti(cs.J[rr]), ti(cs.J[cc])
    hat = _hats(ms.Jmax + 1)
    kl = tab.ket_local.reshape(-1)
    bid = lt.bid.reshape(-1)
    ydata = Y.two.data
    for s, e in _chunks(int(starts[-1]), _echunk()):
        blk, row, col, _ = _locate(starts_t, s, e, ncols_t)
        nph = nph_t[blk]
        swap = row >= nph
        iph = phoff_t[blk] + torch.where(swap, row - nph, row)
        pa, pb = cs.phP[iph], cs.phQ[iph]
        a, b = torch.where(swap, pb, pa), torch.where(swap, pa, pb)
        c, d = cs.P[koff_t[blk] + col], cs.Q[koff_t[blk] + col]
        Jr, Jc = Jr_t[blk], Jc_t[blk]
        ja, jb, jc, jd = tab.j2[a], tab.j2[b], tab.j2[c], tab.j2[d]
        base, stride, Amin = nine.base(tab, a, d, b, c, Jr, Jc)
        ei, J1 = _expand(Amin, (ja + jd) // 2 - Amin + 1)
        a_, b_, c_, d_ = _g(a, ei), _g(b, ei), _g(c, ei), _g(d, ei)
        jcb = (jc + jb) // 2
        Bmin, Bmax = _g(torch.abs(jc - jb) // 2, ei), _g(jcb, ei)
        stride_ = _g(stride, ei)
        n9base = _g(base - Amin * W * stride, ei) + J1 * W * stride_
        lb = _g(kl, (J1 * N + a_) * N + d_)
        chb = 6 * J1 + _g(_chbase(tab, a, d), ei)
        chbn = chb * nch
        bcb = _g(_chbase(tab, c, b), ei)
        cbn = c_ * N + b_
        pcb = _sgn(Bmax + 1 + J1)                          # exchange phase of (cb) at J1, times (-1)^(J2-J1)
        gt_cb = c_ > b_
        pc = {1: torch.where(gt_cb, pcb, 1.0), -1: torch.where(gt_cb, pcb, -1.0)}   # (-1)^(J2-J1) x cb phase
        lbok = lb >= 0
        acc = torch.zeros(len(ei), dtype=config.DTYPE, device=config.device)
        for k in range(W):
            sg = (-1) ** abs(k - Lam)                        # (-1)^(J2-J1)
            J2 = J1 + (k - Lam)
            ok = (Bmin <= J2) & (J2 <= Bmax) & lbok
            J2 = torch.where(ok, J2, 0)
            lk = _g(kl, J2 * (N * N) + cbn)
            chk = 6 * J2 + bcb
            le = chb <= chk                                  # stored block (chb, chk), else its transpose
            ib = _g(bid, torch.where(le, chbn + chk, chk * nch + chb))
            ok &= (lk >= 0) & (ib >= 0)
            ib = torch.where(ok, ib, 0)
            flat = _g(lt.offsets, ib) + torch.where(le, lb, lk) * _g(lt.ncols, ib) + torch.where(le, lk, lb)
            f = _g(nine.data, n9base + k * stride_) * _g(ydata, torch.where(ok, flat, 0)) * _g(hat, J2) * pc[sg]
            if hY * sg != 1:
                f = torch.where(le, f, -f)
            acc += torch.where(ok, f, 0.0)
        acc *= _g(hat, J1) * _sgn(J1) * torch.where(a_ > d_, _sgn(_g((ja + jd) // 2, ei) + 1 + J1), 1.0)
        el = torch.zeros(e - s, dtype=config.DTYPE, device=config.device).index_add_(0, ei, acc)
        norm = torch.where(a == d, SQRT2, 1.0) * torch.where(c == b, SQRT2, 1.0)
        out[s:e] = -el * norm * hat[Jr] * hat[Jc] * _sgn((jb + jd) // 2 + Jc)
    return out, starts


# ----------------------------------------------------------------------------- inverse tensor Pandya

def add_inverse_tensor_pandya(zflat, zoff, Z, nine):
    """Z += inverse Pandya transform of Z_bar (AddInverseTensorPandyaTransformation).

    zflat/zoff: Z_bar blocks (nk(lo), 2 nk(hi)) stored for cc channel pairs lo <= hi at zoff[lo, hi] (-1: absent).
    Only the upper triangle of channel-diagonal blocks is computed, the lower one is then set to hZ times it.
    Each element is expanded over its own J3 range, the python loop runs over J4 - J3 only.
    """
    ms = Z.ms
    tab = get_tables(ms)
    lay = Z.layout
    if lay.size == 0:
        return
    Lam, W = Z.rank_J, 2 * Z.rank_J + 1
    hZ = _hsign(Z)
    N, nch = ms.norbits, ms.n_channels
    ti = config.to_index
    chs = [c.nkets for c in ms.channels]
    noff = np.concatenate([[0], np.cumsum(chs)])
    nP = ti(np.concatenate([c.p for c in ms.channels]).astype(np.int64))
    nQ = ti(np.concatenate([c.q for c in ms.channels]).astype(np.int64))
    blocks = np.array(lay.blocks, dtype=np.int64).reshape(-1, 2)
    starts_t = ti(np.array(lay.offsets + [lay.size], dtype=np.int64))
    ncols_t = ti(np.array([s[1] for s in lay.shapes], dtype=np.int64))
    chb_t, chk_t = ti(blocks[:, 0]), ti(blocks[:, 1])
    boff_t, koff_t = ti(noff[blocks[:, 0]]), ti(noff[blocks[:, 1]])
    zs = zoff.copy()
    lo = np.tril_indices(nch, -1)
    zs[lo] = zoff.T[lo]
    zsym = ti(zs).reshape(-1)                                      # zoff[min(b, k), max(b, k)]
    nkcc = tab.cc_nkets
    cl = tab.cc_local.reshape(-1)
    hat = _hats(ms.Jmax + 1)
    data = Z.two.data
    for s, e in _chunks(lay.size, _echunk()):
        blk, row, col, pos = _locate(starts_t, s, e, ncols_t)
        chb, chk = chb_t[blk], chk_t[blk]
        sel = torch.nonzero((chb != chk) | (row <= col)).squeeze(1)
        blk, row, col, pos, chb, chk = blk[sel], row[sel], col[sel], pos[sel], chb[sel], chk[sel]
        i, j = nP[boff_t[blk] + row], nQ[boff_t[blk] + row]
        k, l = nP[koff_t[blk] + col], nQ[koff_t[blk] + col]
        J1, J2 = chb // 6, chk // 6
        ji, jj, jk, jl = tab.j2[i], tab.j2[j], tab.j2[k], tab.j2[l]
        sj = _sgn(Lam + (ji + jj + jk + jl) // 2)
        comm = []
        for p, q in ((i, j), (j, i)):
            jp, jq = tab.j2[p], tab.j2[q]
            base, stride, Amin = nine.base(tab, p, l, q, k, J1, J2)
            ei, J3 = _expand(Amin, (jp + jl) // 2 - Amin + 1)
            Bmin, Bmax = _g(torch.abs(jk - jq) // 2, ei), _g((jk + jq) // 2, ei)
            stride_ = _g(stride, ei)
            n9base = _g(base - Amin * W * stride, ei) + J3 * W * stride_
            cb = 6 * J3 + _g(_ccbase(tab, p, l), ei)
            cbn = cb * nch
            ipl = _g(cl, J3 * (N * N) + _g(torch.minimum(p, l) * N + torch.maximum(p, l), ei))
            nb = _g(nkcc, cb)
            bkq = _g(_ccbase(tab, k, q), ei)
            kqn = _g(torch.minimum(k, q) * N + torch.maximum(k, q), ei)
            ple, kle = _g(p <= l, ei), _g(k <= q, ei)
            fd = torch.where(ple, ~kle, kle).to(nb.dtype)
            ft = torch.where(kle, ~ple, ple).to(nb.dtype)
            ipld, iplt, nb2 = 2 * ipl + fd, ipl + nb * ft, 2 * nb    # direct: nk ipld + ikq, transposed: ikq nb2 + iplt
            sj_ = _g(sj, ei)
            A1, A2 = ple.to(config.DTYPE), torch.where(ple, 0.0, hZ * sj_)    # direct: A1 + A2 (-1)^(J3+J4)
            B1, B2 = torch.where(kle, float(hZ), 0.0), torch.where(kle, 0.0, sj_)  # transposed: B1 (-1)^(J3+J4) + B2
            phd = {1: A1 + A2, -1: A2 - A1}                                   # times (-1)^(J3+J4)
            pht = {1: B1 + B2, -1: B1 - B2}
            acc = torch.zeros(len(ei), dtype=config.DTYPE, device=config.device)
            for kk in range(W):
                sg = (-1) ** abs(kk - Lam)                   # (-1)^(J3+J4)
                J4 = J3 + (kk - Lam)
                ok = (Bmin <= J4) & (J4 <= Bmax)
                J4 = torch.where(ok, J4, 0)
                ck = 6 * J4 + bkq
                ikq = _g(cl, J4 * (N * N) + kqn)
                nk = _g(nkcc, ck)
                direct = cb <= ck
                zo = _g(zsym, cbn + ck)
                ok &= zo >= 0
                idx = zo + torch.where(direct, nk * ipld + ikq, ikq * nb2 + iplt)
                f = _g(nine.data, n9base + kk * stride_) * _g(zflat, torch.where(ok, idx, 0))
                acc += torch.where(ok, f * torch.where(direct, phd[sg], pht[sg]) * _g(hat, J4), 0.0)
            acc *= _g(hat, J3) * _sgn(J3)
            S = torch.zeros(len(i), dtype=config.DTYPE, device=config.device).index_add_(0, ei, acc)
            comm.append(S * hat[J1] * hat[J2] * _sgn((jq + jl) // 2 + J2))
        commij, commji = comm
        commji = torch.where(i == j, commij, commji)
        dbra, dket = i == j, k == l
        norm = torch.where(dbra == dket, 1.0 + dbra.to(config.DTYPE), SQRT2)
        data.index_add_(0, pos, (commij - _sgn((ji + jj) // 2 - J1) * commji) / norm)
        diag = chb == chk
        if bool(diag.any()):
            up = pos[diag]
            low = starts_t[blk[diag]] + col[diag] * ncols_t[blk[diag]] + row[diag]
            data[low] = hZ * data[up]


# ----------------------------------------------------------------------------- the commutator term

def _pairs(cs, Z, Xpar):
    """Z_bar channel pairs (bra <= ket) as in comm222_phst, with the intermediate channels ix, iy."""
    if Z.rank_T < 2:
        lookup = list(range(cs.nch))
    else:
        lookup = [c for c in range(cs.nch) if cs.Tz[c] == 1]  # ModelSpace::CalculatePandyaLookup
    out = []
    for b in lookup:
        if cs.nk[b] < 1:
            continue
        for k in lookup:
            if b > k or cs.nk[k] < 1:
                continue
            if (cs.parity[b] + cs.parity[k] + Z.parity) % 2:
                continue
            if not abs(cs.J[b] - cs.J[k]) <= Z.rank_J <= cs.J[b] + cs.J[k]:
                continue
            if not (cs.Tz[b] + cs.Tz[k] == Z.rank_T or abs(cs.Tz[b] - cs.Tz[k]) == Z.rank_T):
                continue
            out.append((b, k, cs.flip(b, Xpar), cs.flip(k, Xpar)))
    return out


def comm222_phst(X, Y, Z):
    """Z += particle-hole part of [X2, Y2] for scalar X (not reduced, parity may be odd), reduced tensor Y and Z.

    Port of Commutator::comm222_phst (TensorCommutators.cc).
    """
    ms = Z.ms
    cs = _cc_structure(ms)
    Lam = Y.rank_J
    hX, hY = _hsign(X), _hsign(Y)
    nine = get_ninej_table(ms, Lam)
    with config.profiler.time("_DoTensorPandyaTransformationX"):
        xflat, xoff = pandya_scalar_transpose(X, cs)
    pairs = _pairs(cs, Z, X.parity)
    # tensor Pandya blocks needed: T[u, v] = Ybar(flip(u), v) for (u, v) = (bra, ket) and (ket, bra)
    tidx = {}
    tblocks = []
    for b, k, ix, iy in pairs:
        for u, v, r in ((b, k, ix), (k, b, iy)):
            if (u, v) not in tidx:
                tidx[(u, v)] = len(tblocks)
                tblocks.append((r, v))
    with config.profiler.time("_DoTensorPandyaTransformationY"):
        yflat, ystarts = pandya_tensor(Y, cs, tblocks, nine)
    with config.profiler.time("_Build Z_bar_tensor"):
        zoff = -np.ones((cs.nch, cs.nch), dtype=np.int64)
        tot = 0
        for b, k, ix, iy in pairs:
            zoff[b, k] = tot
            tot += cs.nk[b] * 2 * cs.nk[k]
        zflat = torch.zeros(int(tot), dtype=config.DTYPE, device=config.device)

        def xmat(ch):
            n2 = 2 * cs.nph[cs.flip(ch, X.parity)]
            if n2 == 0:
                return torch.zeros((cs.nk[ch], 0), dtype=config.DTYPE, device=config.device)
            return xflat[xoff[ch]:xoff[ch] + cs.nk[ch] * n2].view(cs.nk[ch], n2)

        def ymat(u, v):
            t = tidx[(u, v)]
            r, c = tblocks[t]
            return yflat[ystarts[t]:ystarts[t + 1]].view(2 * cs.nph[r], cs.nk[c]) if ystarts[t + 1] > ystarts[t] \
                else torch.zeros((2 * cs.nph[r], cs.nk[c]), dtype=config.DTYPE, device=config.device)

        for b, k, ix, iy in pairs:
            Jb, Jk = int(cs.J[b]), int(cs.J[k])
            XJ1, XJ2 = xmat(b), xmat(k)
            YJ1J2, YJ2J1 = ymat(b, k), ymat(k, b)
            flipY = hY * (-1) ** (Jb - Jk)
            h, h2 = cs.nph[ix], cs.nph[iy]
            PhY = cs.sph[ix][:, None] * cs.sk[k][None, :] * (hY * (-1) ** (Jb + Jk + Lam))
            PhX = cs.sk[k][:, None] * cs.sph[iy][None, :] * (-hX)
            Mleft = torch.cat([XJ1, -flipY * YJ2J1.T], dim=1)
            top = torch.cat([YJ1J2, torch.cat([YJ1J2[h:] * PhY, YJ1J2[:h] * PhY], dim=0)], dim=1)
            bot = hX * torch.cat([XJ2, torch.cat([XJ2[:, h2:] * PhX, XJ2[:, :h2] * PhX], dim=1)], dim=0).T
            n = cs.nk[b] * 2 * cs.nk[k]
            zflat[zoff[b, k]:zoff[b, k] + n] = (Mleft @ torch.cat([top, bot], dim=0)).reshape(-1)
    with config.profiler.time("_AddInverseTensorPandya"):
        add_inverse_tensor_pandya(zflat, zoff, Z, nine)
