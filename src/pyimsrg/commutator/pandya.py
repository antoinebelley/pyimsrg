"""Scalar Pandya (particle-hole) transformations for comm222_phss.

Port of DoPandyaTransformation_SingleChannel_XandY, the Z_bar construction in
comm222_phss and AddInversePandyaTransformation (Commutator.cc).

To keep the number of kernel launches small, the matrix elements of *all*
channels are processed together: we precompute a flat list of elements
(orbit labels + positions) and expand every element over its own range of
the recoupled angular momentum, so there is no Python loop over elements or J.
The expanded list is processed in chunks of at most ``CHUNK`` (element, J)
pairs so that temporary memory stays bounded, which matters at large emax on GPUs.
"""
import math

import numpy as np
import torch

from .. import config
from .. import devices as dv
from .tables import expand, gather, get_layout_tables, get_tables, weighted_chunks

SQRT2 = math.sqrt(2.0)
CHUNK = 1 << 22


# ----------------------------------------------------------------------------- forward transform

class ForwardList:
    """Elements of X_bar^T (nK x 2nph, row-major) for every cross-coupled channel, concatenated."""

    def __init__(self, ms):
        a_l, b_l, c_l, d_l, J_l = [], [], [], [], []
        self.channels = []  # (ch, offset, nk, nph)
        off = 0
        for ch in ms.sorted_cc_channels:
            tbc = ms.cc_channels[ch]
            ph = np.concatenate([tbc.kets_hh, tbc.kets_ph])
            nph, nk = len(ph), tbc.nkets
            self.channels.append((ch, off, nk, nph))
            if nph == 0:
                continue
            a = np.concatenate([tbc.p[ph], tbc.q[ph]])
            b = np.concatenate([tbc.q[ph], tbc.p[ph]])
            A, C = np.meshgrid(a, tbc.p, indexing="xy")
            B, D = np.meshgrid(b, tbc.q, indexing="xy")
            a_l.append(A.ravel()); b_l.append(B.ravel()); c_l.append(C.ravel()); d_l.append(D.ravel())
            J_l.append(np.full(A.size, tbc.J))
            off += A.size
        self.size = off
        cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64)
        a, b, c, d = cat(a_l), cat(b_l), cat(c_l), cat(d_l)
        # element lists in the storage pool (devices.py), read chunk by chunk
        self.a = dv.from_numpy(a.astype(np.int16), torch.int16)
        self.b = dv.from_numpy(b.astype(np.int16), torch.int16)
        self.c = dv.from_numpy(c.astype(np.int16), torch.int16)
        self.d = dv.from_numpy(d.astype(np.int16), torch.int16)
        self.Jcc = dv.from_numpy(cat(J_l).astype(np.int16), torch.int16)
        # chunks of at most CHUNK (element, J) pairs
        j2 = ms.j2
        nJ = (np.minimum(j2[a] + j2[d], j2[c] + j2[b]) - np.maximum(abs(j2[a] - j2[d]), abs(j2[c] - j2[b]))) // 2 + 1
        self.chunks = weighted_chunks(np.maximum(nJ, 0), CHUNK)
        # per-channel phase vectors used to build Z_bar
        self.phase_ket = {}
        self.phase_ph = {}
        for ch, off, nk, nph in self.channels:
            tbc = ms.cc_channels[ch]
            ph_ket = np.where(((ms.j2[tbc.p] + ms.j2[tbc.q]) // 2) % 2 == 0, 1.0, -1.0)
            phk = np.concatenate([tbc.kets_hh, tbc.kets_ph])
            self.phase_ket[ch] = config.to_device(ph_ket)
            self.phase_ph[ch] = config.to_device(ph_ket[phk])
        # Z_bar: block (nk x 2nk) of cc channel ch at zoff[ch]; one extra zero element at zsize.
        # <pq|Z_bar^J|rs> is element zrow[J,p,q] + zcol[J,r,s], or >= zsize if it does not exist.
        nkets = np.array([c.nkets for c in ms.cc_channels], dtype=np.int64)
        self.zoff = np.zeros(len(nkets), dtype=np.int64)
        self.zoff[ms.sorted_cc_channels] = np.concatenate([[0], np.cumsum(2 * nkets[ms.sorted_cc_channels] ** 2)[:-1]])
        self.zsize = int(np.sum(2 * nkets ** 2))
        N, J = ms.norbits, np.arange(ms.Jmax + 1)[:, None, None]
        ch = ms.cc_pair_channel(J, np.arange(N)[None, :, None], np.arange(N)[None, None, :])
        ok = ms.cc_local >= 0
        ch = np.where(ok, ch, 0)
        self.zrow = config.to_index(np.where(ok, self.zoff[ch] + ms.cc_local * 2 * nkets[ch], self.zsize).ravel())
        self.zcol = config.to_index(np.where(ok, ms.cc_local, self.zsize).ravel())


def _forward_list(ms):
    if "pandya_fwd" not in ms.occ_cache:
        ms.occ_cache["pandya_fwd"] = ForwardList(ms)
    return ms.occ_cache["pandya_fwd"]


def _sixj_base(tab, ia, ib, J1, ic, id_):
    """Flat index of {ja jb J1; jc jd 0} in tab.sixj (add J2 for {ja jb J1; jc jd J2})."""
    nj, _, nJ = tab.sixj.shape[:3]
    return ((((ia * nj + ib) * nJ + J1) * nj + ic) * nj + id_) * nJ


def pandya_forward(X, Y, fl):
    """Flat Xbar (times (n_a-n_b)) and Ybar(*hY) for all CC channels.

    Each element is expanded over its own range of J (the coupling of <cb|X|ad>).
    """
    ms = X.ms
    tab = get_tables(ms)
    lt = get_layout_tables(X.layout)
    N = ms.norbits
    six = tab.sixj_w
    ket_local, chan, pphase = tab.ket_local.reshape(-1), tab.chan.reshape(-1), tab.pair_phase.reshape(-1)
    bid = torch.diagonal(lt.bid).contiguous()
    occ = config.to_device(ms.occ)
    xd, yd = X.two.data, Y.two.data
    Xbar = dv.zeros(fl.size)
    Ybar = dv.zeros(fl.size)
    for s, e in fl.chunks:
        a, b, c, d = (dv.here(t[s:e]).long() for t in (fl.a, fl.b, fl.c, fl.d))
        ja, jb, jc, jd = tab.j2[a], tab.j2[b], tab.j2[c], tab.j2[d]
        Jmin = torch.maximum(torch.abs(ja - jd), torch.abs(jc - jb)) // 2
        Jmax = torch.minimum(ja + jd, jc + jb) // 2
        ei, J = expand(Jmin, (Jmax - Jmin + 1).clamp(min=0))
        cb = gather(c * N + b, ei) + J * (N * N)
        ad = gather(a * N + d, ei) + J * (N * N)
        lb, lk, ch = gather(ket_local, cb), gather(ket_local, ad), gather(chan, cb)
        ok = (lb >= 0) & (lk >= 0) & (ch == gather(chan, ad))
        blk = gather(bid, torch.where(ok, ch, 0))
        ok &= blk >= 0
        blk = torch.where(ok, blk, 0)
        flat = torch.where(ok, gather(lt.offsets, blk) + lb * gather(lt.ncols, blk) + lk, 0)
        s6 = gather(_sixj_base(tab, tab.jidx[a], tab.jidx[b], dv.here(fl.Jcc[s:e]).long(), tab.jidx[c], tab.jidx[d]), ei)
        w = torch.where(ok, -gather(six, s6 + J) * gather(pphase, cb) * gather(pphase, ad), 0.0)
        xs = torch.zeros(e - s, dtype=config.DTYPE, device=config.device).index_add_(0, ei, w * gather(xd, flat))
        ys = torch.zeros(e - s, dtype=config.DTYPE, device=config.device).index_add_(0, ei, w * gather(yd, flat))
        norm = torch.where(a == d, SQRT2, 1.0) * torch.where(c == b, SQRT2, 1.0)
        dv.store(Xbar[s:e], xs * norm * (occ[a] - occ[b]))
        dv.store(Ybar[s:e], ys * norm * Y.herm)
    return Xbar, Ybar


# ----------------------------------------------------------------------------- inverse transform

class InverseList:
    """Upper-triangle elements (ibra <= iket) of all channel-diagonal blocks of a scalar operator."""

    def __init__(self, layout):
        ms = layout.ms
        I, Jo, K, L, JJ, out1, out2 = [], [], [], [], [], [], []
        for ib, (chb, chk) in enumerate(layout.blocks):
            tbc = ms.channels[chb]
            n = tbc.nkets
            r, c = np.triu_indices(n)
            off = layout.offsets[ib]
            I.append(tbc.p[r]); Jo.append(tbc.q[r]); K.append(tbc.p[c]); L.append(tbc.q[c])
            JJ.append(np.full(len(r), tbc.J))
            out1.append(off + r * n + c)
            out2.append(off + c * n + r)
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt)
        i, j, k, l = cat(I, np.int64), cat(Jo, np.int64), cat(K, np.int64), cat(L, np.int64)
        # element lists in the storage pool (devices.py), read chunk by chunk
        self.i = dv.from_numpy(i.astype(np.int16), torch.int16)
        self.j = dv.from_numpy(j.astype(np.int16), torch.int16)
        self.k = dv.from_numpy(k.astype(np.int16), torch.int16)
        self.l = dv.from_numpy(l.astype(np.int16), torch.int16)
        self.J = dv.from_numpy(cat(JJ, np.int16), torch.int16)
        o1, o2 = cat(out1, np.int64), cat(out2, np.int64)
        self.out1 = dv.from_numpy(o1, torch.int64)
        self.out2 = dv.from_numpy(o2, torch.int64)
        self.size = len(o1)
        # chunks of at most CHUNK (element, J') pairs, both recoupling terms together
        j2 = ms.j2
        ji, jj, jk, jl = j2[i], j2[j], j2[k], j2[l]
        n1 = (np.minimum(ji + jl, jk + jj) - np.maximum(abs(ji - jl), abs(jk - jj))) // 2 + 1
        n2 = (np.minimum(jj + jl, jk + ji) - np.maximum(abs(jj - jl), abs(jk - ji))) // 2 + 1
        self.chunks = weighted_chunks(np.maximum(n1, 0) + np.maximum(n2, 0), CHUNK)


def _inverse_list(layout):
    key = ("pandya_inv", layout.rank_J, layout.rank_T, layout.parity)
    if key not in layout.ms.cache:
        layout.ms.cache[key] = InverseList(layout)
    return layout.ms.cache[key]


def add_inverse_pandya(zflat, fl, Z):
    """Z += inverse Pandya transform of Z_bar (AddInversePandyaTransformation).

    Z^J_ijkl = -sum_J' (2J'+1) ({ji jj J; jk jl J'} Zbar^J'_il,kj  -+ ...  {jj ji J; jk jl J'} Zbar^J'_ik,lj),
    each element expanded over its own range of J'.  zflat is laid out as described in ForwardList.
    """
    ms = Z.ms
    tab = get_tables(ms)
    il = _inverse_list(Z.layout)
    N = ms.norbits
    six = tab.sixj_w
    hZ = Z.herm
    data = Z.two.data
    for s, e in il.chunks:
        i, j, k, l = (dv.here(t[s:e]).long() for t in (il.i, il.j, il.k, il.l))
        J = dv.here(il.J[s:e]).long()
        out1, out2 = dv.here(il.out1[s:e]), dv.here(il.out2[s:e])
        ji, jj, jk, jl = tab.j2[i], tab.j2[j], tab.j2[k], tab.j2[l]
        xi, xj, xk, xl = tab.jidx[i], tab.jidx[j], tab.jidx[k], tab.jidx[l]
        comm = []
        # commij: <il| Zbar |kj> {ji jj J; jk jl J'},  commji: <ik| Zbar |lj> {jj ji J; jk jl J'}
        for bra, ket, s6, lo, hi in (
                (i * N + l, k * N + j, _sixj_base(tab, xi, xj, J, xk, xl),
                 torch.maximum(torch.abs(ji - jl), torch.abs(jk - jj)) // 2, torch.minimum(ji + jl, jk + jj) // 2),
                (i * N + k, l * N + j, _sixj_base(tab, xj, xi, J, xk, xl),
                 torch.maximum(torch.abs(jj - jl), torch.abs(jk - ji)) // 2, torch.minimum(jj + jl, jk + ji) // 2)):
            ei, Jp = expand(lo, (hi - lo + 1).clamp(min=0))
            off = Jp * (N * N)
            idx = gather(fl.zrow, gather(bra, ei) + off) + gather(fl.zcol, gather(ket, ei) + off)
            val = gather(six, gather(s6, ei) + Jp) * dv.take(zflat, idx.clamp_(max=fl.zsize))
            comm.append(-torch.zeros(e - s, dtype=config.DTYPE, device=config.device).index_add_(0, ei, val))
        commij, commji = comm
        ph_ijkl = torch.where(((ji + jj + jk + jl) // 2) % 2 == 0, 1.0, -1.0)
        commji = torch.where(k == l, commij, torch.where(i == j, ph_ijkl * commij, commji))
        dbra = (i == j)
        dket = (k == l)
        norm = torch.where(dbra == dket, 1.0 + dbra.to(config.DTYPE), SQRT2)
        ph_kl = torch.where(((jk + jl) // 2 - J) % 2 == 0, 1.0, -1.0)
        z = -(commij - ph_kl * commji) / norm
        diag = out1 == out2
        if hZ != 1:
            z = torch.where(diag, 0.0, z)
        data.index_add_(0, out1, z)
        data.index_add_(0, out2[~diag], hZ * z[~diag])


# ----------------------------------------------------------------------------- the commutator term

def comm222_phss(X, Y, Z):
    """[X2,Y2] particle-hole term for scalar operators (Commutator::comm222_phss)."""
    if X.particle_rank < 2 or Y.particle_rank < 2:
        return
    ms = Z.ms
    fl = _forward_list(ms)
    Xbar, Ybar = pandya_forward(X, Y, fl)
    hy = Y.herm
    zflat = dv.zeros(fl.zsize + 1)                    # all Zbar blocks + a zero (storage pool)
    head_sign = 1.0 if (Z.herm == 1 and X.herm != Y.herm) else -1.0
    for ch, foff, nk, nph in fl.channels:
        if nph == 0:
            continue
        n = nk * 2 * nph
        Xt = dv.here(Xbar[foff:foff + n]).view(nk, 2 * nph)
        Yb = dv.here(Ybar[foff:foff + n]).view(nk, 2 * nph).T
        phaseY = fl.phase_ket[ch][None, :] * fl.phase_ph[ch][:, None] * hy
        Yflip = torch.cat([Yb[nph:] * phaseY, Yb[:nph] * phaseY], dim=0)
        Zb = Xt @ torch.cat([Yb, Yflip], dim=1)
        out = torch.empty((nk, 2 * nk), dtype=config.DTYPE, device=config.device)
        head = Zb[:, :nk]
        out[:, :nk] = head + head_sign * head.T
        pk = fl.phase_ket[ch]
        tail = Zb[:, nk:]
        out[:, nk:] = tail + tail.T * (pk[:, None] * pk[None, :])
        dv.store(zflat[fl.zoff[ch]:fl.zoff[ch] + 2 * nk * nk], out.reshape(-1))
    add_inverse_pandya(zflat, fl, Z)
