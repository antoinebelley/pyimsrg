"""Factorized double commutators [Eta, [Eta, Gamma]_3b]_{1b,2b} (IMSRG(3f2)) for a spherical tensor Gamma.

Eta is a scalar (anti-hermitian), Gamma and Z are tensors of rank Lambda with reduced matrix elements (the
conventions of commutator/tensor.py and of the tensor commutators of imsrg++).  The diagrams are those of the
scalar implementation (commutator/factorized.py), written for a tensor Gamma:

* the m-scheme expressions hold component by component, so each diagram is built from tensor products of
  two-body blocks (the scalar Eta conserves the channel), tensor partial traces, contractions of one-body
  intermediates and tensor Pandya transforms;
* where the scalar code obtains a "conjugate" diagram from the hermiticity of Gamma (h_Gamma times a transpose),
  the tensor code evaluates it with Gamma in its own position: for a diagram D(Gamma) the conjugate one is
  D(Gamma^dagger)^dagger, which in the m-scheme only needs the hermiticity of Eta.

Kernels (m-scheme forms, a, b, ... summed over orbits and projections):
    k1(V, Y):  Z_ij = sum_ab V_ab Y_{bi,aj}     V scalar one-body, Y two-body tensor
    k2(V, X):  Z_ij = sum_ab V_ab X_{bi,aj}     V one-body tensor, X two-body scalar
"""
import math

import numpy as np
import torch

from .. import config
from .. import devices as dv
from ..tensor_kernels import hsign, sixj_JJL, tbme_gather
from .tables import get_layout_tables, get_tables

SQRT2 = math.sqrt(2.0)
CHUNK = 1 << 21


def _phase_t(x):
    return torch.where(torch.remainder(x, 2) == 0, 1.0, -1.0).to(config.DTYPE)


def _sq2(x, y):
    return torch.where(x == y, SQRT2, 1.0)


# ----------------------------------------------------------------------------- full tensor two-body buffers

class FullLayout:
    """All (bra channel, ket channel) blocks of a two-body operator of rank (Lambda, T, parity), in both
    orientations (products of tensor blocks are not hermitian)."""

    def __init__(self, ms, Lam, rank_T, parity):
        self.ms, self.Lam = ms, Lam
        nch = len(ms.channels)
        bid = -np.ones((nch, nch), dtype=np.int64)
        self.blocks, offs, ncols = [], [], []
        off = 0
        for chb, tb in enumerate(ms.channels):
            if tb.nkets == 0:
                continue
            for chk, tk in enumerate(ms.channels):
                if tk.nkets == 0 or not (abs(tb.J - tk.J) <= Lam <= tb.J + tk.J):
                    continue
                if (tb.parity + tk.parity) % 2 != parity or abs(tb.Tz - tk.Tz) != rank_T:
                    continue
                bid[chb, chk] = len(self.blocks)
                self.blocks.append((chb, chk))
                offs.append(off)
                ncols.append(tk.nkets)
                off += tb.nkets * tk.nkets
        self.size = off
        self.offsets = offs
        self.bid_np = bid
        self.bid = config.to_index(bid)
        self.offsets_t = config.to_index(np.array(offs + [0], dtype=np.int64))
        self.ncols_t = config.to_index(np.array(ncols + [0], dtype=np.int64))
        self.shapes = [(ms.channels[b].nkets, ms.channels[k].nkets) for b, k in self.blocks]

    def view(self, buf, ib):
        nr, nc = self.shapes[ib]
        return buf[self.offsets[ib]:self.offsets[ib] + nr * nc].view(nr, nc)

    def gather(self, tab, Jb, Jk, a, b, c, d):
        """Flat index and factor of the unnormalized <ab Jb| O |cd Jk> (python ints Jb, Jk)."""
        lb = tab.ket_local[Jb][a, b]
        lk = tab.ket_local[Jk][c, d]
        chb = tab.chan[Jb][a, b]
        chk = tab.chan[Jk][c, d]
        valid = (lb >= 0) & (lk >= 0)
        ib = self.bid[torch.where(valid, chb, 0), torch.where(valid, chk, 0)]
        valid &= ib >= 0
        ib = torch.where(valid, ib, 0)
        flat = torch.where(valid, self.offsets_t[ib] + lb * self.ncols_t[ib] + lk, 0)
        fac = tab.pair_phase[Jb][a, b] * tab.pair_phase[Jk][c, d] * _sq2(a, b) * _sq2(c, d)
        return flat, torch.where(valid, fac, 0.0)


def full_layout(ms, Lam, rank_T=0, parity=0):
    key = ("f3f2_full", Lam, rank_T, parity)
    if key not in ms.cache:
        ms.cache[key] = FullLayout(ms, Lam, rank_T, parity)
    return ms.cache[key]


def _block_any(op, chb, chk):
    """Normalized dense block <chb| op |chk> for any orientation (scalar or tensor op)."""
    from ..tensor_kernels import block_any
    return block_any(op, chb, chk)


def full_from(op):
    """Full buffer (all orientations) of the normalized two-body blocks of op."""
    fl = full_layout(op.ms, op.rank_J, op.rank_T, op.parity)
    out = dv.zeros(fl.size)
    for ib, (chb, chk) in enumerate(fl.blocks):
        blk = _block_any(op, chb, chk)
        if blk is not None:
            fl.view(out, ib).copy_(blk)
    return fl, out


def pair_weights(ms, ch):
    """(n_p n_q, nbar_p nbar_q) of the kets of a channel."""
    tbc = ms.channels[ch]
    n = ms.occ
    return (config.to_device(n[tbc.p] * n[tbc.q]), config.to_device((1 - n[tbc.p]) * (1 - n[tbc.q])))


def product_scalar_left(E, fl, Gbuf, w):
    """M = E diag(w) G per block: E scalar (normalized blocks), G a full tensor buffer; w(ch) -> ket weights of
    the intermediate channel (the bra channel of the block).  Normalized result in the same full layout."""
    ms = E.ms
    out = dv.zeros_like(Gbuf)
    for ib, (chb, chk) in enumerate(fl.blocks):
        e = E.two.get_block(chb, chb)
        if e is None:
            continue
        dv.store(fl.view(out, ib), e @ (w(chb)[:, None] * dv.here(fl.view(Gbuf, ib))))
    return out


def product_scalar_right(fl, Gbuf, E, w):
    """M = G diag(w) E per block (E scalar on the ket side)."""
    out = dv.zeros_like(Gbuf)
    for ib, (chb, chk) in enumerate(fl.blocks):
        e = E.two.get_block(chk, chk)
        if e is None:
            continue
        dv.store(fl.view(out, ib), dv.here(fl.view(Gbuf, ib)) @ (w(chk)[:, None] * e))
    return out


# ----------------------------------------------------------------------------- one-body kernels

def _pairs(mask):
    i, j = np.nonzero(mask)
    return config.to_index(i), config.to_index(j)


def k1(V, fl, Ybuf, Lam, zmask, vmask=None):
    """Z_ij = sum_ab V_ab Y_{bi,aj} (m-scheme) with V a scalar one-body matrix (j_a = j_b) and Y a two-body
    tensor (full buffer, normalized blocks):
        Z_ij = sum_ab V_ab sum_J1J2 (-1)^(jj+ja+J1+Lam) hat(J1 J2) {J1 J2 Lam; jj ji ja} Y^J1J2_{bi,aj}
    for the (i, j) of zmask (numpy bool N x N).  Returns an N x N tensor."""
    ms = fl.ms
    N = ms.norbits
    tab = get_tables(ms)
    S = sixj_JJL(ms, Lam)[1]
    vm = (V != 0).cpu().numpy() if vmask is None else vmask
    zi, zj = np.nonzero(zmask)
    va, vb = np.nonzero(vm)
    out = torch.zeros(N * N, dtype=config.DTYPE, device=config.device)
    if len(zi) == 0 or len(va) == 0:
        return out.view(N, N)
    nz, nv = len(zi), len(va)
    per = max(1, CHUNK // nv)
    VA, VB = config.to_index(va), config.to_index(vb)
    for s in range(0, nz, per):
        e = min(nz, s + per)
        I = config.to_index(np.repeat(zi[s:e], nv))
        Jo = config.to_index(np.repeat(zj[s:e], nv))
        A = VA.repeat(e - s)
        B = VB.repeat(e - s)
        ji, jj, ja, jb = tab.j2[I], tab.j2[Jo], tab.j2[A], tab.j2[B]
        xi, xj, xa = tab.jidx[I], tab.jidx[Jo], tab.jidx[A]
        lo1, hi1 = torch.abs(jb - ji) // 2, (jb + ji) // 2
        lo2, hi2 = torch.abs(ja - jj) // 2, (ja + jj) // 2
        pbase = (jj + ja) // 2 + Lam
        acc = torch.zeros(len(I), dtype=config.DTYPE, device=config.device)
        for J1 in range(int(lo1.min()), int(hi1.max()) + 1):
            ok1 = (lo1 <= J1) & (J1 <= hi1)
            c1 = _phase_t(pbase + J1)
            for J2 in range(abs(J1 - Lam), min(ms.Jmax, J1 + Lam) + 1):
                ok = ok1 & (lo2 <= J2) & (J2 <= hi2)
                if not bool(ok.any()):
                    continue
                f, g = fl.gather(tab, J1, J2, B, I, A, Jo)
                coeff = c1 * math.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * S[xj, xi, xa, J1, J2]
                acc += torch.where(ok, coeff * g * dv.take(Ybuf, f), 0.0)
        out.index_add_(0, I * N + Jo, V[A, B] * acc)
    return out.view(N, N)


def k2(V, X, Lam, zmask, vmask=None):
    """Z_ij = sum_ab V_ab X_{bi,aj} (m-scheme) with V a one-body tensor and X a scalar two-body operator:
        Z_ij = - sum_ab V_ab sum_J (2J+1) {ji jj Lam; ja jb J} X^J_{ib,aj}   (comm121st, term B)."""
    ms = X.ms
    N = ms.norbits
    tab = get_tables(ms)
    lt = get_layout_tables(X.layout)
    six = tab.sixj
    hx = hsign(X)
    vm = (V != 0).cpu().numpy() if vmask is None else vmask
    zi, zj = np.nonzero(zmask)
    va, vb = np.nonzero(vm)
    out = torch.zeros(N * N, dtype=config.DTYPE, device=config.device)
    if len(zi) == 0 or len(va) == 0:
        return out.view(N, N)
    nz, nv = len(zi), len(va)
    per = max(1, CHUNK // nv)
    VA, VB = config.to_index(va), config.to_index(vb)
    for s in range(0, nz, per):
        e = min(nz, s + per)
        I = config.to_index(np.repeat(zi[s:e], nv))
        Jo = config.to_index(np.repeat(zj[s:e], nv))
        A = VA.repeat(e - s)
        B = VB.repeat(e - s)
        ji, jj, ja, jb = tab.j2[I], tab.j2[Jo], tab.j2[A], tab.j2[B]
        xi, xj, xa, xb = tab.jidx[I], tab.jidx[Jo], tab.jidx[A], tab.jidx[B]
        lo = torch.maximum(torch.abs(ji - jb), torch.abs(jj - ja)) // 2
        hi = torch.minimum(ji + jb, jj + ja) // 2
        acc = torch.zeros(len(I), dtype=config.DTYPE, device=config.device)
        for J in range(int(lo.min()), int(hi.max()) + 1):
            f, g = tbme_gather(tab, lt, J, J, I, B, A, Jo, hx)
            w = torch.where((lo <= J) & (J <= hi), (2 * J + 1) * six[xi, xj, Lam, xa, xb, J], 0.0)
            acc -= w * g * X.two.data[f] * _sq2(I, B) * _sq2(A, Jo)
        out.index_add_(0, I * N + Jo, V[A, B] * acc)
    return out.view(N, N)


# ----------------------------------------------------------------------------- [Eta,[Eta,Gamma]_3b]_1b

def _chi_goose_tank(Eta):
    """Diagram I intermediate (scalar, from Eta only), as in factorized.comm223_231_chi1b."""
    from .factorized import _diag, _pair_weights
    from ..kernels import get_contraction12
    ms = Eta.ms
    lay = Eta.layout
    K_diag = get_contraction12(lay, (0, 0), "diag")
    Y = torch.zeros_like(Eta.two.data)
    for ib, (chb, chk) in enumerate(lay.blocks):
        tbc = ms.channels[chb]
        E = Eta.two.block(ib)
        P, Q = _pair_weights(ms, tbc)
        Ennnn = P[:, None] * E * Q[None, :] - Q[:, None] * E * P[None, :]
        tmp = 2 * (Ennnn @ E)
        off = lay.offsets[ib]
        Y[off:off + E.numel()] = (tmp + tmp.T).reshape(-1)
    return K_diag(Y, _diag(np.ones(ms.norbits)))


def comm223_231_chi1b(Eta, Gamma, Z):
    """Diagrams I (goose tank) and III of the one-body part, one-body intermediates, tensor Gamma.

    I:   Z_pq += 1/2 sum_de Chi_a(d,e) Gamma_{ep,dq}                       (Chi_a scalar, from Eta)
    III: Z_pq += 1/2 sum_de [Chi_b(d,e) + Chi_b'(d,e)] Eta_{ep,dq},
         Chi_b(d,e)  = sum_a [nbar_a nbar_e (Gamma P Eta)_{ad,ae} - n_a n_e (Gamma Q Eta)_{ad,ae}],
         Chi_b'(d,e) = sum_a [nbar_a nbar_d (Eta P Gamma)_{ad,ae} - n_a n_d (Eta Q Gamma)_{ad,ae}]
    (P, Q: n n and nbar nbar of the summed pair; Chi_b' is the conjugate diagram D(Gamma^dagger)^dagger)."""
    from . import factorized as Fs
    ms = Z.ms
    Lam = Gamma.rank_J
    zmask = ms.one_body_mask(Lam, Gamma.rank_T, Gamma.parity)
    fl, G = full_from(Gamma)
    chi_a = _chi_goose_tank(Eta)
    Z.one += 0.5 * k1(chi_a, fl, G, Lam, zmask)
    if Fs.use_goose_tank_only_1b:
        return
    n = config.to_device(ms.occ)
    nbar = 1 - n
    w2P = (lambda ch: 2 * pair_weights(ms, ch)[0])
    w2Q = (lambda ch: 2 * pair_weights(ms, ch)[1])
    Dn, Dnb = torch.diag(n), torch.diag(nbar)
    # one product buffer alive at a time (each is as large as G)
    chi = k1(Dnb, fl, product_scalar_right(fl, G, Eta, w2P), Lam, zmask) * nbar[None, :]
    chi = chi - k1(Dn, fl, product_scalar_right(fl, G, Eta, w2Q), Lam, zmask) * n[None, :]
    chi = chi + nbar[:, None] * k1(Dnb, fl, product_scalar_left(Eta, fl, G, w2P), Lam, zmask)
    chi = chi - n[:, None] * k1(Dn, fl, product_scalar_left(Eta, fl, G, w2Q), Lam, zmask)
    Z.one += 0.5 * k2(chi, Eta, Lam, zmask)


# ----------------------------------------------------------------------------- cross-coupled (ph) tensors

def cc_tz_allowed(Tr, Tc, rank_T):
    """CC channels carry |Tz| = |tz_a - tz_b| / 2 and hold both orderings (a b̄), (b ā): a block (r, c) of an
    operator of isospin rank T can be nonzero if some signs give |(+-Tr) - (+-Tc)| = T."""
    return any(abs(sr - sc) == rank_T for sr in {Tr, -Tr} for sc in {Tc, -Tc})


class FullCC:
    """Doubled cross-coupled blocks (r, c) of a rank (Lambda, T, parity) tensor: rows are the kets (a, b) of CC
    channel r and then the swapped (b, a) (zero for a == b), columns likewise for channel c.  For T > 0 the blocks
    join CC channels of different |Tz| (cc_tz_allowed); the elements that violate the signed rule stay zero."""

    def __init__(self, ms, Lam, parity, rank_T=0):
        self.ms, self.Lam, self.rank_T = ms, Lam, rank_T
        cc = ms.cc_channels
        self.blocks, self.offsets, self.shapes = [], [], []
        self.index = {}
        off = 0
        for r, tr in enumerate(cc):
            if tr.nkets == 0:
                continue
            for c, tc in enumerate(cc):
                if tc.nkets == 0 or not (abs(tr.J - tc.J) <= Lam <= tr.J + tc.J):
                    continue
                if (tr.parity + tc.parity + parity) % 2 or not cc_tz_allowed(tr.Tz, tc.Tz, rank_T):
                    continue
                self.index[(r, c)] = len(self.blocks)
                self.blocks.append((r, c))
                self.offsets.append(off)
                self.shapes.append((2 * tr.nkets, 2 * tc.nkets))
                off += 4 * tr.nkets * tc.nkets
        self.size = off
        nch = len(cc)
        bid = -np.ones((nch, nch), dtype=np.int64)
        for (r, c), i in self.index.items():
            bid[r, c] = i
        self.bid = config.to_index(bid)
        self.offsets_t = config.to_index(np.array(self.offsets + [0], dtype=np.int64))
        self.ncols_t = config.to_index(np.array([s[1] for s in self.shapes] + [0], dtype=np.int64))

    def view(self, buf, ib):
        nr, nc = self.shapes[ib]
        return buf[self.offsets[ib]:self.offsets[ib] + nr * nc].view(nr, nc)

    def kets(self, ch):
        t = self.ms.cc_channels[ch]
        x = np.concatenate([t.p, t.q])
        y = np.concatenate([t.q, t.p])
        valid = np.concatenate([np.ones(t.nkets, dtype=bool), t.p != t.q])
        return x, y, valid

    def pair(self, tab, J, x, y):
        """(local doubled index, channel, valid) of the CC pair (x ȳ) at J."""
        N = self.ms.norbits
        i = (J * N + x) * N + y
        loc = tab.cc_local.reshape(-1)[i]
        ok = loc >= 0
        return loc, torch.where(ok, tab.cc_chan.reshape(-1)[i], 0), ok

    def flat(self, r, c):
        """Flat index and validity from the row and column pair lookups."""
        lr, chr_, okr = r
        lc, chc, okc = c
        ib = self.bid[chr_, chc]
        ok = okr & okc & (ib >= 0)
        ib = torch.where(ok, ib, 0)
        return torch.where(ok, self.offsets_t[ib] + lr * self.ncols_t[ib] + lc, 0), ok

    def gather(self, tab, Jr, Jc, a, b, c, d):
        """Flat index (and validity) of the element (a b̄) Jr, (c d̄) Jc (tensors Jr, Jc allowed)."""
        return self.flat(self.pair(tab, Jr, a, b), self.pair(tab, Jc, c, d))


def full_cc(ms, Lam, parity, rank_T=0):
    key = ("f3f2_fullcc", Lam, parity, rank_T)
    if key not in ms.cache:
        ms.cache[key] = FullCC(ms, Lam, parity, rank_T)
    return ms.cache[key]


def pandya_full_tensor(Y):
    """Full cross-coupled tensor of the two-body tensor Y (reduced, any rank):
        Ybar^(Jr,Jc)_{(a b̄),(c d̄)} = - sum_J1J2 hat(J1 J2 Jr Jc) (-1)^(jb+jd+Jc+J2)
                                       {ja jd J1; jb jc J2; Jr Jc Lam} Y^J1J2_{ad,cb}     (unnormalized Y)
    (DoTensorPandyaTransformation of imsrg++; for Lambda = 0 and reduced Y it is sqrt(2Jcc+1) times
    factorized.pandya_full)."""
    sd, ydbl = std_dbl_from(Y)
    return pandya_t(Y.ms, Y.rank_J, Y.parity, ydbl, sd, rank_T=Y.rank_T)


def cc_trace(fc, Mbuf, Lam, zmask):
    """z_pq = sum_e sum_{Jr Jc} (-1)^(jp+je+Jc+Lam) hat(Jr) hat(Jc) {jp jq Lam; Jc Jr je} M^(Jr,Jc)_{(p ē),(q ē)}:
    the partial trace over the second (hole-conjugated) index of a full CC tensor buffer.  For Lambda = 0 it is
    sum_e sum_J (2J+1)/(2jp+1) M^J_{(pe),(qe)} (reduced), and cc_trace(pandya_full_tensor(Y)) = -sum_e Y_{ep,eq}
    for every Lambda (checked numerically)."""
    ms = fc.ms
    N = ms.norbits
    tab = get_tables(ms)
    S = sixj_JJL(ms, Lam)[1]          # S[ia, ib, ic, J1, J2] = {J1 J2 Lam; ja jb jc}
    zi, zj = np.nonzero(zmask)
    nz = len(zi)
    if nz == 0:                 # e.g. isospin rank 2: no one-body part
        return torch.zeros((N, N), dtype=config.DTYPE, device=config.device)
    I = config.to_index(np.repeat(zi, N))
    Jo = config.to_index(np.repeat(zj, N))
    E = config.to_index(np.tile(np.arange(N), nz))
    jp, jq, je = tab.j2[I], tab.j2[Jo], tab.j2[E]
    xp, xq, xe = tab.jidx[I], tab.jidx[Jo], tab.jidx[E]
    lo1, hi1 = torch.abs(jp - je) // 2, (jp + je) // 2
    lo2, hi2 = torch.abs(jq - je) // 2, (jq + je) // 2
    acc = torch.zeros(len(I), dtype=config.DTYPE, device=config.device)
    for Jr in range(int(lo1.min()), int(hi1.max()) + 1):
        ok1 = (lo1 <= Jr) & (Jr <= hi1)
        for Jc in range(max(0, Jr - Lam), min(ms.Jmax, Jr + Lam) + 1):
            ok = ok1 & (lo2 <= Jc) & (Jc <= hi2)
            if not bool(ok.any()):
                continue
            f, okf = fc.gather(tab, torch.full_like(I, Jr), torch.full_like(I, Jc), I, E, Jo, E)
            ok = ok & okf
            ph = _phase_t((jp + je) // 2 + Jc + Lam)
            acc += torch.where(ok, ph * S[xp, xq, xe, Jc, Jr] * dv.take(Mbuf, f) * math.sqrt((2 * Jr + 1) * (2 * Jc + 1)),
                               0.0)
    out = torch.zeros(N * N, dtype=config.DTYPE, device=config.device)
    out.index_add_(0, I * N + Jo, acc)
    return out.view(N, N)


def _cc_occ(ms, ch):
    """O(x, y) = A_x B_y - B_x A_y over the doubled kets of CC channel ch, A = n_x nbar_y, B = nbar_x n_y."""
    t = ms.cc_channels[ch]
    x = np.concatenate([t.p, t.q])
    y = np.concatenate([t.q, t.p])
    n = ms.occ
    A = config.to_device(n[x] * (1 - n[y]))
    B = config.to_device((1 - n[x]) * n[y])
    return A[:, None] * B[None, :] - B[:, None] * A[None, :]


def comm223_231_chi2b(Eta, Gamma, Z):
    """Diagrams IIa-IId of the one-body part, two-body intermediates, tensor Gamma.

    IIb, IId: Y = E (E o F) G - G (E o F) E per block (F(x,y) = P_x Q_y - Q_x P_y), z_pq = sum_c Y_{cp,cq};
    IIa, IIc: Mbar = Ebar (Ebar o O) Gbar - Gbar (Ebar o O) Ebar (full CC blocks, Gbar the tensor Pandya
              transform), z = cc_trace(Mbar).
    The second product of each pair is the conjugate diagram D(Gamma^dagger)^dagger."""
    from .factorized import _full_pandya, pandya_full
    ms = Z.ms
    Lam = Gamma.rank_J
    zmask = ms.one_body_mask(Lam, Gamma.rank_T, Gamma.parity)
    fl, G = full_from(Gamma)
    Y = dv.zeros_like(G)
    EF = {}
    for ch, tbc in enumerate(ms.channels):
        if tbc.nkets == 0:
            continue
        e = Eta.two.get_block(ch, ch)
        if e is None:
            continue
        P, Q = pair_weights(ms, ch)
        F = P[:, None] * Q[None, :] - Q[:, None] * P[None, :]
        EF[ch] = (e, e * F)
    for ib, (chb, chk) in enumerate(fl.blocks):
        g = dv.here(fl.view(G, ib))
        val = None
        if chb in EF:
            eb, efb = EF[chb]
            val = (eb @ efb) @ g
        if chk in EF:
            ek, efk = EF[chk]
            t = g @ (efk @ ek)
            val = -t if val is None else val - t
        if val is not None:
            dv.acc(fl.view(Y, ib), val)
    del G
    Z.one += k1(torch.eye(ms.norbits, dtype=config.DTYPE, device=config.device), fl, Y, Lam, zmask)
    del Y
    # cross-coupled diagrams
    fp = _full_pandya(ms)
    EB = pandya_full(Eta, fp)
    fc, GB = pandya_full_tensor(Gamma)
    cc_off = {ch: (off, n) for ch, off, n, J in fp.channels}

    def eblk(ch):
        """(Ebar, Ebar o O) of CC channel ch, on the compute device."""
        off, n = cc_off[ch]
        Eb = dv.here(EB[off:off + 4 * n * n]).view(2 * n, 2 * n)
        return Eb, Eb * _cc_occ(ms, ch)
    MB = dv.zeros_like(GB)
    for ib, (r, c) in enumerate(fc.blocks):
        g = dv.here(fc.view(GB, ib))
        val = None
        if r in cc_off:
            Er, EOr = eblk(r)
            val = Er @ (EOr @ g)
        if c in cc_off:
            Ec, EOc = eblk(c)
            t = (g @ EOc) @ Ec
            val = -t if val is None else val - t
        if val is not None:
            dv.store(fc.view(MB, ib), val)
    del GB, EB
    Z.one += cc_trace(fc, MB, Lam, zmask)


# ----------------------------------------------------------------------------- [Eta,[Eta,Gamma]_3b]_2b

def comm223_232_chi1b(Eta, Gamma, Z):
    """Diagrams Ia, Ib, IVa, IVb of the two-body part (one-body intermediates), tensor Gamma:
        Z_pqrs += sum_b [CHI_I(p,b) G_bqrs + CHI_I(q,b) G_pbrs + G_pqbs CHI_I(b,r) + G_pqrb CHI_I(b,s)]
                - sum_b [CHI_II'(p,b) E_bqrs + CHI_II'(q,b) E_pbrs] - sum_b [E_pqbs CHI_II(b,r) + E_pqrb CHI_II(b,s)]
    CHI_I (scalar) = 1/2 [sum_a nbar_a (E 2P E)_{ap,aq} + sum_i n_i (E 2Q E)_{ip,iq}],
    CHI_II  = the same with (G 2P E), (G 2Q E),   CHI_II' = with (E 2P G), (E 2Q G) (conjugate diagram)."""
    from . import factorized as Fs
    from ..kernels import get_contraction12
    from ..tensor_kernels import get_lift, lift_left, lift_right
    ms = Z.ms
    Lam = Gamma.rank_J
    grank = (Lam, Gamma.rank_T, Gamma.parity)
    zmask = ms.one_body_mask(*grank)
    n = config.to_device(ms.occ)
    nbar = 1 - n
    lay = Eta.layout
    K_diag = get_contraction12(lay, (0, 0), "diag")
    EP, EQ = Fs._products(Eta, Eta, (Fs._w2P, Fs._w2Q))
    chi_I = 0.5 * (K_diag(EP, Fs._diag(ms.occ * 0 + (1 - ms.occ))) + K_diag(EQ, Fs._diag(ms.occ)))
    del EP, EQ
    fl, G = full_from(Gamma)
    w2P = (lambda ch: 2 * pair_weights(ms, ch)[0])
    w2Q = (lambda ch: 2 * pair_weights(ms, ch)[1])
    Dn, Dnb = torch.diag(n), torch.diag(nbar)
    chi_II = 0.5 * (k1(Dnb, fl, product_scalar_right(fl, G, Eta, w2P), Lam, zmask)
                    + k1(Dn, fl, product_scalar_right(fl, G, Eta, w2Q), Lam, zmask))
    chi_IIc = 0.5 * (k1(Dnb, fl, product_scalar_left(Eta, fl, G, w2P), Lam, zmask)
                     + k1(Dn, fl, product_scalar_left(Eta, fl, G, w2Q), Lam, zmask))
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        Jb, Jk = ms.channels[chb].J, ms.channels[chk].J
        W = torch.zeros(Z.layout.shapes[ib], dtype=config.DTYPE, device=config.device)
        for t, sgn in ((lift_left(get_lift(ms, chb, Jb, (0, 0, 0)), chi_I, Gamma, chk), 1),
                       (lift_right(get_lift(ms, chk, Jk, (0, 0, 0)), chi_I, Gamma, chb), 1),
                       (lift_left(get_lift(ms, chb, Jk, grank, "left", Lam), chi_IIc, Eta, chk), 1),
                       (lift_right(get_lift(ms, chk, Jb, grank, "right", Lam), chi_II, Eta, chb), -1)):
            if t is not None:
                W += sgn * t
        Z.two.block(ib).add_(W)


# ----------------------------------------------------------------------------- doubled standard tensors

class StdDbl:
    """Doubled standard-coupled blocks (chb, chk) of a rank (Lambda, parity) operator, both orientations: rows are
    the kets (p, q) of chb and then (q, p) (zero for p == q), columns likewise; unnormalized elements."""

    def __init__(self, ms, Lam, parity, rank_T=0):
        self.ms, self.Lam, self.rank_T = ms, Lam, rank_T
        self.blocks, self.offsets, self.shapes, self.index = [], [], [], {}
        off = 0
        for chb, tb in enumerate(ms.channels):
            if tb.nkets == 0:
                continue
            for chk, tk in enumerate(ms.channels):
                if tk.nkets == 0 or not (abs(tb.J - tk.J) <= Lam <= tb.J + tk.J):
                    continue
                if (tb.parity + tk.parity + parity) % 2 or abs(tb.Tz - tk.Tz) != rank_T:
                    continue
                self.index[(chb, chk)] = len(self.blocks)
                self.blocks.append((chb, chk))
                self.offsets.append(off)
                self.shapes.append((2 * tb.nkets, 2 * tk.nkets))
                off += 4 * tb.nkets * tk.nkets
        self.size = off
        nch = len(ms.channels)
        bid = -np.ones((nch, nch), dtype=np.int64)
        for k, i in self.index.items():
            bid[k] = i
        self.bid = config.to_index(bid)
        self.offsets_t = config.to_index(np.array(self.offsets + [0], dtype=np.int64))
        self.ncols_t = config.to_index(np.array([s[1] for s in self.shapes] + [0], dtype=np.int64))
        self.nk_t = config.to_index(np.array([c.nkets for c in ms.channels], dtype=np.int64))

    def view(self, buf, ib):
        nr, nc = self.shapes[ib]
        return buf[self.offsets[ib]:self.offsets[ib] + nr * nc].view(nr, nc)

    def S(self, ch):
        """Map from the normalized kets (p <= q) to the doubled unnormalized ones: x_dbl = S x."""
        key = ("stddbl_S", ch)
        if key not in self.ms.cache:
            tbc = self.ms.channels[ch]
            n = tbc.nkets
            S = np.zeros((2 * n, n))
            eq = tbc.p == tbc.q
            S[np.arange(n), np.arange(n)] = np.where(eq, SQRT2, 1.0)
            ph = np.where(((self.ms.j2[tbc.p] + self.ms.j2[tbc.q]) // 2 + 1 + tbc.J) % 2 == 0, 1.0, -1.0)
            S[n + np.arange(n), np.arange(n)] = np.where(eq, 0.0, ph)
            self.ms.cache[key] = config.to_device(S)
        return self.ms.cache[key]

    def pair(self, tab, K, x, y):
        """(local doubled index, channel, valid) of the standard pair (x y) at K."""
        N = self.ms.norbits
        i = (K * N + torch.minimum(x, y)) * N + torch.maximum(x, y)
        loc = tab.ket_local.reshape(-1)[i]
        ok = loc >= 0
        ch = torch.where(ok, tab.chan.reshape(-1)[i], 0)
        return torch.where(x > y, loc + self.nk_t[ch], loc), ch, ok

    def flat(self, r, c):
        lr, chr_, okr = r
        lc, chc, okc = c
        ib = self.bid[chr_, chc]
        ok = okr & okc & (ib >= 0)
        ib = torch.where(ok, ib, 0)
        return torch.where(ok, self.offsets_t[ib] + lr * self.ncols_t[ib] + lc, 0), ok

    def gather(self, tab, K1, K2, x, y, z, w):
        """Flat index and validity of the element (x y) K1, (z w) K2 (tensor K1, K2 allowed)."""
        return self.flat(self.pair(tab, K1, x, y), self.pair(tab, K2, z, w))


def std_dbl(ms, Lam, parity, rank_T=0):
    key = ("f3f2_stddbl", Lam, parity, rank_T)
    if key not in ms.cache:
        ms.cache[key] = StdDbl(ms, Lam, parity, rank_T)
    return ms.cache[key]


def std_dbl_from(op):
    """Doubled unnormalized blocks S X S^T of op (scalar or tensor), all orientations."""
    sd = std_dbl(op.ms, op.rank_J, op.parity, op.rank_T)
    out = dv.zeros(sd.size)
    for ib, (chb, chk) in enumerate(sd.blocks):
        blk = _block_any(op, chb, chk)
        if blk is not None:
            dv.store(sd.view(out, ib), sd.S(chb) @ blk @ sd.S(chk).T)
    return sd, out


def _ninej(nine, tab, i1, i2, i3, i4, C, D, A, B, ok):
    """{j_i1 j_i2 A; j_i3 j_i4 B; C D Lam} from the NineJTable (A, B, C, D tensors)."""
    W = nine.W
    base, stride, Amin = nine.base(tab, i1, i2, i3, i4, C, D)
    idx = base + ((A - Amin) * W + (B - A + nine.Lam)) * stride
    return torch.where(ok, nine.data[torch.where(ok, idx, 0)], 0.0)


def _elements(layout, kind):
    """Arrays (row pair x, y; column pair z, w; J_row, J_col; flat position) of all the elements of a FullCC
    (kind 'cc') or StdDbl (kind 'std') layout, skipping the zero second-half copies of x == y kets (cached).

    They are kept on the host (int32, the positions int64) and moved to the device chunk
    by chunk (_chunk): on the device they would take ~30 GB at emax 10 for a Gamow-Teller-like operator."""
    if getattr(layout, "_elements", None) is None:
        ms = layout.ms
        chans = ms.cc_channels if kind == "cc" else ms.channels
        parts = []
        for ib, (r, c) in enumerate(layout.blocks):
            tr, tc = chans[r], chans[c]
            xr = np.concatenate([tr.p, tr.q]); yr = np.concatenate([tr.q, tr.p])
            vr = np.concatenate([np.ones(tr.nkets, bool), tr.p != tr.q])
            xc = np.concatenate([tc.p, tc.q]); yc = np.concatenate([tc.q, tc.p])
            vc = np.concatenate([np.ones(tc.nkets, bool), tc.p != tc.q])
            R = np.flatnonzero(vr); C = np.flatnonzero(vc)
            RR, CC = np.repeat(R, len(C)), np.tile(C, len(R))
            parts.append((xr[RR], yr[RR], xc[CC], yc[CC], np.full(len(RR), tr.J), np.full(len(RR), tc.J),
                          layout.offsets[ib] + RR * (2 * tc.nkets) + CC))
        def cat(i):
            dt = np.int64 if i == 6 else np.int32
            t = torch.from_numpy(np.concatenate([p[i] for p in parts]).astype(dt)) if parts \
                else torch.zeros(0, dtype=torch.int64 if i == 6 else torch.int32)
            return t                    # not pinned: ~64 GB at emax 12 would exceed locked-memory limits
        layout._elements = tuple(cat(i) for i in range(7))
    return layout._elements


def _chunk(arrays, s0, s1):
    """The slice [s0, s1) of host index arrays, as int64 device tensors."""
    return tuple(a[s0:s1].to(config.device, non_blocking=True).long() for a in arrays)


ECHUNK = 1 << 18


def pandya_t(ms, Lam, parity, src, reader, reverse_ket=False, rank_T=None):
    """Full CC tensor  Xbar^(Jr,Jc)_{(a b̄),(c d̄)} = - sum_K1K2 hat(K1 K2 Jr Jc) (-1)^(jb+jd+Jc+K2)
    {ja jd K1; jb jc K2; Jr Jc Lam} T^K1K2_{(ad),(cb)} with T read from ``src`` through ``reader``
    (a StdDbl or FullCC layout: gather(tab, K1, K2, x, y, z, w)); reverse_ket: T_{(ad),(cb)} =
    -(-1)^(jb+jc-K2) src_{(ad),(bc)}; rank_T defaults to that of the reader."""
    from .tensor_pandya import get_ninej_table
    from .tables import expand
    tab = get_tables(ms)
    fc = full_cc(ms, Lam, parity, reader.rank_T if rank_T is None else rank_T)
    nine = get_ninej_table(ms, Lam)
    hat = torch.sqrt(2.0 * torch.arange(ms.Jmax + 2, device=config.device, dtype=config.DTYPE) + 1.0)
    out = dv.zeros(fc.size)
    A_, B_, C_, D_, JR, JC, POS = _elements(fc, "cc")
    W = nine.W
    for s0 in range(0, len(A_), ECHUNK):
        s1 = min(s0 + ECHUNK, len(A_))
        a, b, c, d, Jr, Jc, pos = _chunk((A_, B_, C_, D_, JR, JC, POS), s0, s1)
        ja, jb, jc, jd = tab.j2[a], tab.j2[b], tab.j2[c], tab.j2[d]
        base, stride, Amin = nine.base(tab, a, d, b, c, Jr, Jc)
        lo1 = torch.abs(ja - jd) // 2
        ei, K1 = expand(lo1, (ja + jd) // 2 - lo1 + 1)
        a_, b_, c_, d_ = a[ei], b[ei], c[ei], d[ei]
        st = stride[ei]
        b9 = base[ei] + (K1 - Amin[ei]) * (W * st)
        lo2, hi2 = (torch.abs(jc - jb) // 2)[ei], ((jc + jb) // 2)[ei]
        p0 = ((jb + jd) // 2 + Jc)[ei]
        prev = ((jb + jc) // 2)[ei]
        row = reader.pair(tab, K1, a_, d_)
        hK1 = hat[K1]
        acc = torch.zeros(len(ei), dtype=config.DTYPE, device=config.device)
        for k in range(2 * Lam + 1):
            K2 = K1 + (k - Lam)
            ok = (lo2 <= K2) & (K2 <= hi2)
            K2c = torch.where(ok, K2, 0)
            n9 = nine.data[torch.where(ok, b9 + k * st, 0)]
            if reverse_ket:
                f, okf = reader.flat(row, reader.pair(tab, K2c, b_, c_))
                expo = p0 + prev + 1          # -(-1)^(jb+jc-K2) (-1)^(jb+jd+Jc+K2)
            else:
                f, okf = reader.flat(row, reader.pair(tab, K2c, c_, b_))
                expo = p0 + K2c
            v = n9 * dv.take(src, f) * hK1 * hat[K2c] * _phase_t(expo)
            acc += torch.where(ok & okf, v, 0.0)
        el = torch.zeros(s1 - s0, dtype=config.DTYPE, device=config.device).index_add_(0, ei, acc)
        dv.put(out, pos, -el * hat[Jr] * hat[Jc])
    return fc, out


def inv_pandya_t(ms, Lam, parity, fc, Xbar, variant="inv"):
    """Doubled standard tensor from a full CC tensor (no antisymmetrization):
        inv:    out^J1J2_{(pq),(rs)} = - sum_KrKc hat(J1 J2 Kr Kc) (-1)^(js+jq+Kc+J2) {jp jq J1; js jr J2; Kr Kc Lam}
                                        Xbar^(Kr,Kc)_{(p s̄),(r q̄)}
        inv_qp: the inv element (q p),(r s);
        mode1:  the inv element (q p),(r s) of Xtilde, Xtilde_{(q s̄),(r p̄)} = (-1)^(jp+jr-Kc) Xbar_{(q s̄),(p r̄)}."""
    from .tensor_pandya import get_ninej_table
    from .tables import expand
    tab = get_tables(ms)
    sd = std_dbl(ms, Lam, parity, fc.rank_T)
    nine = get_ninej_table(ms, Lam)
    hat = torch.sqrt(2.0 * torch.arange(ms.Jmax + 2, device=config.device, dtype=config.DTYPE) + 1.0)
    out = dv.zeros(sd.size)
    P_, Q_, R_, S_, J1A, J2A, POS = _elements(sd, "std")
    W = nine.W
    for s0 in range(0, len(P_), ECHUNK):
        s1 = min(s0 + ECHUNK, len(P_))
        p, q, r, s_, J1, J2, pos = _chunk((P_, Q_, R_, S_, J1A, J2A, POS), s0, s1)
        if variant in ("inv_qp", "mode1"):
            p, q = q, p                      # the element (q p),(r s) of the inverse
        jp, jq, jr, js = tab.j2[p], tab.j2[q], tab.j2[r], tab.j2[s_]
        # {jp jq J1; js jr J2; Kr Kc Lam} = {jp js Kr; jq jr Kc; J1 J2 Lam} (transposed 9j), so that the
        # running Kr, Kc sit in the NineJTable's third column {j1 j2 A; j3 j4 B; C D Lam}
        base, stride, Amin = nine.base(tab, p, s_, q, r, J1, J2)
        lo1 = torch.abs(jp - js) // 2
        ei, Kr = expand(lo1, (jp + js) // 2 - lo1 + 1)
        p_, q_, r_, s__ = p[ei], q[ei], r[ei], s_[ei]
        st = stride[ei]
        b9 = base[ei] + (Kr - Amin[ei]) * (W * st)
        lo2, hi2 = (torch.abs(jr - jq) // 2)[ei], ((jr + jq) // 2)[ei]
        p0 = ((js + jq) // 2 + J2)[ei]
        pm = ((jq + jr) // 2)[ei]
        row = fc.pair(tab, Kr, p_, s__)
        hKr = hat[Kr]
        acc = torch.zeros(len(ei), dtype=config.DTYPE, device=config.device)
        for k in range(2 * Lam + 1):
            Kc = Kr + (k - Lam)
            ok = (lo2 <= Kc) & (Kc <= hi2)
            Kcc = torch.where(ok, Kc, 0)
            n9 = nine.data[torch.where(ok, b9 + k * st, 0)]
            if variant == "mode1":
                f, okf = fc.flat(row, fc.pair(tab, Kcc, q_, r_))
                expo = p0 + pm                # (-1)^(jq+jr-Kc) (-1)^(js+jq+Kc+J2)
            else:
                f, okf = fc.flat(row, fc.pair(tab, Kcc, r_, q_))
                expo = p0 + Kcc
            v = n9 * dv.take(Xbar, f) * hKr * hat[Kcc] * _phase_t(expo)
            acc += torch.where(ok & okf, v, 0.0)
        el = torch.zeros(s1 - s0, dtype=config.DTYPE, device=config.device).index_add_(0, ei, acc)
        dv.put(out, pos, -el * hat[J1] * hat[J2])
    return sd, out


def _antisym_add(Z, sd, buf, coef, phase_ab=False):
    """Z2 += coef [ph_ab(J1)] (1 - P_pq)(1 - P_rs) X / sqrt((1+d_pq)(1+d_rs)) for every block of Z (inv_pandya_t
    already carries the minus sign that factorized._std_from_cc gets from its coef), from the doubled
    standard buffer X (layout sd): X_{(pq),(rs)} - ph_pq X_{(qp),(rs)} - ph_rs X_{(pq),(sr)} + ph_pq ph_rs X_{(qp),(sr)}."""
    ms = Z.ms
    j2 = ms.j2
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        sb = sd.index.get((chb, chk))
        if sb is None:
            continue
        X = dv.here(sd.view(buf, sb))
        tb, tk = ms.channels[chb], ms.channels[chk]
        nb, nk = tb.nkets, tk.nkets
        ib_ = np.arange(nb)
        rq = config.to_index(np.where(tb.p == tb.q, ib_, ib_ + nb))
        ik_ = np.arange(nk)
        cq = config.to_index(np.where(tk.p == tk.q, ik_, ik_ + nk))
        phb = config.to_device(np.where(((j2[tb.p] + j2[tb.q]) // 2 - tb.J) % 2 == 0, 1.0, -1.0))
        phk = config.to_device(np.where(((j2[tk.p] + j2[tk.q]) // 2 - tk.J) % 2 == 0, 1.0, -1.0))
        A = X[:nb, :nk]
        Bq = X[rq][:, :nk]
        Cs = X[:nb][:, cq]
        Dqs = X[rq][:, cq]
        out = A - phb[:, None] * Bq - phk[None, :] * Cs + phb[:, None] * phk[None, :] * Dqs
        nrm = config.to_device(1.0 / np.sqrt(np.where(tb.p == tb.q, 2.0, 1.0)))
        nrk = config.to_device(1.0 / np.sqrt(np.where(tk.p == tk.q, 2.0, 1.0)))
        out = out * nrm[:, None] * nrk[None, :] * coef
        if phase_ab:
            out = out * phb[:, None]
        Z.two.block(ib).add_(out)


def comm223_232_chi2b(Eta, Gamma, Z):
    """Two-body part with two-body intermediates, tensor Gamma: the compact formulation of factorized.py with
    every Gamma-dependent intermediate a tensor (CC blocks (r, c), standard blocks (chb, chk)), the recouplings
    by the tensor Pandya transform and its inverse (pandya_t, inv_pandya_t), and the h_Gamma-conjugate pieces
    written with Gamma in its own position."""
    from . import factorized as Fs
    from ..tensor_kernels import block_any
    ms = Z.ms
    Lam, par = Gamma.rank_J, Gamma.parity
    hE = 1 if Eta.herm == 1 else -1
    fp = Fs._full_pandya(ms)
    lay = Eta.layout
    # Large buffers (scalar CC E, N, D, III, ...; tensor CC G, products; doubled standard) live in the storage
    # pool of devices.py and are read block by block on the compute device.
    E = Fs.pandya_full(Eta, fp)
    fc, G = pandya_full_tensor(Gamma)
    cc_off = {ch: (off, n) for ch, off, n, J in fp.channels}

    def blk(buf, ch):
        """Block of CC channel ch of a scalar CC buffer, on the compute device."""
        off, n = cc_off[ch]
        return dv.here(buf[off:off + 4 * n * n]).view(2 * n, 2 * n)

    # scalar CC pieces per channel: N = E o (B nx + A nbar_x), D = E o (A ny + B nbar_y), III = E N
    NB, DB, III = dv.zeros_like(E), dv.zeros_like(E), dv.zeros_like(E)
    for ch, off, n, J in fp.channels:
        sl = slice(off, off + 4 * n * n)
        eb = dv.here(E[sl]).view(2 * n, 2 * n)
        A, B, nx, ny = Fs._occ_cc(ms, fp, ch)
        N_ = eb * (B[:, None] * nx[None, :] + A[:, None] * (1 - nx)[None, :])
        D_ = eb * (A[:, None] * ny[None, :] + B[:, None] * (1 - ny)[None, :])
        dv.store(NB[sl], N_.reshape(-1))
        dv.store(DB[sl], D_.reshape(-1))
        dv.store(III[sl], (eb @ N_).reshape(-1))

    # tensor CC products V = G N + hE N^T G (with the conjugate of hE hG V^T), VI = G D, VI2 = hE D^T G, built one
    # at a time just before they are used: each is as large as G (~15 GB for Gamow-Teller at emax 12)
    def cc_product(which):
        X = dv.zeros_like(G)
        for ib, (r, c) in enumerate(fc.blocks):
            g = dv.here(fc.view(G, ib))
            val = None
            if which == "V":
                if c in cc_off:
                    val = g @ blk(NB, c)
                if r in cc_off:
                    t = hE * (blk(NB, r).T @ g)
                    val = t if val is None else val + t
            elif which == "VI":
                if c in cc_off:
                    val = g @ blk(DB, c)
            elif r in cc_off:
                val = hE * (blk(DB, r).T @ g)
            if val is not None:
                dv.store(fc.view(X, ib), val)
        return X

    # (1) Z += PIII G + G PIII^T - Eta PVI - PVI2 Eta
    PIII = Fs._std_from_cc(ms, lay, III, Fs._INV, -1.0)
    X = cc_product("VI")
    sd, buf = inv_pandya_t(ms, Lam, par, fc, X, "inv")
    del X
    PVI = Z.same_kind(); _antisym_add(PVI, sd, buf, 1.0)
    del buf
    X = cc_product("VI2")
    sd, buf = inv_pandya_t(ms, Lam, par, fc, X, "inv")
    del X
    PVI2 = Z.same_kind(); _antisym_add(PVI2, sd, buf, 1.0)
    del buf

    def pblk(ch):
        if (ch, ch) not in lay.index:
            return None
        n = ms.channels[ch].nkets
        o = lay.offsets[lay.index[(ch, ch)]]
        return dv.here(PIII[o:o + n * n]).view(n, n)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        g = block_any(Gamma, chb, chk)
        if g is None:
            continue
        pb, pk = pblk(chb), pblk(chk)
        eb_, ek_ = Eta.two.get_block(chb, chb), Eta.two.get_block(chk, chk)
        out = torch.zeros_like(g)
        if pb is not None:
            out += pb @ g
        if pk is not None:
            out += g @ pk.T
        if eb_ is not None:
            out -= eb_ @ PVI.two.block(ib)
        if ek_ is not None:
            out -= PVI2.two.block(ib) @ ek_
        Z.two.block(ib).add_(out)
    del PIII, PVI, PVI2
    # (2) F = Ebar RV + Gbar RIII, Z += mode1 inverse of F
    RIII = Fs._cc_from(ms, III, "cc", [(Fs._ALL, (1, 2), (0, 3), (1, 2), -1.0, None),
                                        (Fs._ALL, (0, 3), (1, 2), (1, 2), -1.0, None)])
    del III
    X = cc_product("V")
    del NB, DB
    _, F = pandya_t(ms, Lam, par, X, fc, reverse_ket=True)       # RV, overwritten block by block by F
    del X
    for ib, (r, c) in enumerate(fc.blocks):
        v = fc.view(F, ib)
        m = dv.here(v)
        new = blk(E, r) @ m if r in cc_off else None
        if c in cc_off:
            t = dv.here(fc.view(G, ib)) @ blk(RIII, c)
            new = t if new is None else new + t
        if new is None:
            v.zero_()
        else:
            dv.store(v, new)
    del RIII
    sd, buf = inv_pandya_t(ms, Lam, par, fc, F, "mode1")
    del F
    _antisym_add(Z, sd, buf, 1.0, phase_ab=True)
    del buf
    # (3) standard intermediates IV (scalar) and VII (tensor), recoupled to CC: F2 = RIV Gbar, F3 = RVII Ebar
    dbl = Fs._std_doubled(ms)
    std_off = {ch: (off, n) for ch, off, n, J in dbl.channels}

    def sblk(buf, ch):
        off, n = std_off[ch]
        return dv.here(buf[off:off + 4 * n * n]).view(2 * n, 2 * n)
    EP = Fs._std_doubled_op(Eta)
    IV, DS = dv.zeros_like(EP), dv.zeros_like(EP)
    for ch, off, n, J in dbl.channels:
        sl = slice(off, off + 4 * n * n)
        ep = dv.here(EP[sl]).view(2 * n, 2 * n)
        tbc = ms.channels[ch]
        x = np.concatenate([tbc.p, tbc.q]); y = np.concatenate([tbc.q, tbc.p])
        occ = ms.occ
        P = config.to_device(occ[x] * occ[y]); Q = config.to_device((1 - occ[x]) * (1 - occ[y]))
        nx, ny = config.to_device(occ[x]), config.to_device(occ[y])
        C_ = ep * (Q[:, None] * nx[None, :] + P[:, None] * (1 - nx)[None, :])
        D_ = ep * (Q[:, None] * ny[None, :] + P[:, None] * (1 - ny)[None, :])
        dv.store(IV[sl], (ep @ C_ + (ep @ D_).T).reshape(-1))
        dv.store(DS[sl], D_.reshape(-1))
    del EP
    RIV = Fs._cc_from(ms, IV, "std", [(Fs._ALL, (0, 3), (2, 1), None, -1.0, None)])
    del IV
    sdg, GP = std_dbl_from(Gamma)
    VII = dv.zeros_like(GP)
    for ib, (chb, chk) in enumerate(sdg.blocks):
        gp = dv.here(sdg.view(GP, ib))
        val = None
        if chk in std_off:
            val = gp @ sblk(DS, chk)
        if chb in std_off:
            t = hE * (sblk(DS, chb).T @ gp)
            val = t if val is None else val + t
        if val is not None:
            dv.store(sdg.view(VII, ib), val)
    del GP, DS
    _, F3 = pandya_t(ms, Lam, par, VII, sdg, reverse_ket=True)   # RVII, overwritten by F3 = RVII Ebar
    del VII
    for ib, (r, c) in enumerate(fc.blocks):
        v = fc.view(F3, ib)
        if c in cc_off:
            dv.store(v, dv.here(v) @ blk(E, c))
        else:
            v.zero_()
    sd, buf = inv_pandya_t(ms, Lam, par, fc, F3, "inv_qp")
    del F3
    _antisym_add(Z, sd, buf, 0.5, phase_ab=True)
    del buf
    for ib, (r, c) in enumerate(fc.blocks):                       # last use of G: F2 = RIV Gbar in its place
        v = fc.view(G, ib)
        if r in cc_off:
            dv.store(v, blk(RIV, r) @ dv.here(v))
        else:
            v.zero_()
    del RIV, E
    sd, buf = inv_pandya_t(ms, Lam, par, fc, G, "inv")
    del G
    _antisym_add(Z, sd, buf, 0.5)


def comm223_231(Eta, Gamma, Z):
    """Z_1b += [Eta, [Eta, Gamma]_3b]_1b for a tensor Gamma (switches of factorized.py)."""
    from . import factorized as Fs
    if Fs.use_1b_intermediates:
        comm223_231_chi1b(Eta, Gamma, Z)
    if Fs.use_2b_intermediates:
        comm223_231_chi2b(Eta, Gamma, Z)


def comm223_232(Eta, Gamma, Z):
    """Z_2b += [Eta, [Eta, Gamma]_3b]_2b for a tensor Gamma (switches of factorized.py)."""
    from . import factorized as Fs
    if Fs.use_1b_intermediates:
        comm223_232_chi1b(Eta, Gamma, Z)
    if Fs.use_2b_intermediates:
        comm223_232_chi2b(Eta, Gamma, Z)
