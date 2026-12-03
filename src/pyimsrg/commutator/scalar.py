"""IMSRG(2) commutator terms for scalar operators (port of Commutator.cc).

Naming follows imsrg++: commABCss computes the C-body part of [X_A, Y_B] (and
the symmetric [X_B, Y_A] piece where applicable) and adds it to Z.
All operators here are scalars (rank_J = rank_T = parity = 0), not reduced.
"""
import copy
import math

import numpy as np
import torch

from .. import config
from .. import devices as dv
from ..kernels import get_contraction12
from ..modelspace import OCC_CUT
from .pandya import comm222_phss
from .tables import get_tables

SQRT2 = math.sqrt(2.0)


def _jfac(ms):
    if "jfac" not in ms.cache:
        ms.cache["jfac"] = config.to_device(ms.j2 + 1.0)
    return ms.cache["jfac"]


def _occ_t(ms):
    if "occ_t" not in ms.occ_cache:
        ms.occ_cache["occ_t"] = config.to_device(ms.occ)
    return ms.occ_cache["occ_t"]


def _add_one_body_upper(Z, dZ):
    """Z1 += dZ for the upper triangle and its (anti)hermitian mirror (the C++ 'jmin = i' pattern)."""
    if Z.herm == 0:
        Z.one += dZ
        return
    U = torch.triu(dZ, diagonal=1)
    D = torch.diag(torch.diagonal(dZ))
    Z.one += U + D + Z.herm * U.T


def comm110ss(X, Y, Z):
    if Z.herm == -1 or not Z.is_scalar:
        return
    ms = Z.ms
    holes = ms.holes
    w = (ms.j2 + 1.0) * ms.occ
    d = torch.diagonal(X.one @ Y.one - Y.one @ X.one)
    hi = config.to_index(np.array(holes, dtype=np.int64))
    Z.zero += float(torch.sum(config.to_device(w)[hi] * d[hi]))


def comm220ss(X, Y, Z):
    if X.particle_rank < 2 or Y.particle_rank < 2 or Z.herm == -1 or not Z.is_scalar:
        return
    ms = Z.ms
    z0 = 0.0
    hY = Y.herm
    for ib, (chb, chk) in enumerate(X.layout.blocks):
        tbc = ms.channels[chb]
        if len(tbc.kets_hh) == 0:
            continue
        hh = config.to_index(tbc.kets_hh)
        Xb = X.two.block(ib)[hh]
        Yb = Y.two.get_block(chb, chk)[hh]
        nn = config.to_device(tbc.occ_hh)
        wpp = config.to_device(tbc.w_pp)
        z0 += 2 * (2 * tbc.J + 1) * hY * float(torch.sum(Xb * Yb * wpp[None, :] * nn[:, None]))
    Z.zero += z0


def comm111ss(X, Y, Z):
    Z.one += X.one @ Y.one - Y.one @ X.one


def comm121ss(X, Y, Z):
    """[X1,Y2](1) - [Y1,X2](1):  Z_ij += sum_ab (n_b - n_a) [X_ba Y~_iajb - Y_ba X~_iajb]."""
    ms = Z.ms
    n = _occ_t(ms)
    dn = n[None, :] - n[:, None]          # dn[a,b] = n_b - n_a
    zs = (Z.rank_T, Z.parity)
    dZ = torch.zeros_like(Z.one)
    if Y.particle_rank > 1:
        K = get_contraction12(Y.layout, zs, (X.rank_T, X.parity))
        dZ += K(Y.two.data, X.one.T * dn, herm_y=Y.herm)
    if X.particle_rank > 1:
        K = get_contraction12(X.layout, zs, (Y.rank_T, Y.parity))
        dZ -= K(X.two.data, Y.one.T * dn, herm_y=X.herm)
    _add_one_body_upper(Z, dZ * config.to_device(ms.one_body_mask(0, Z.rank_T, Z.parity)))


# ----------------------------------------------------------------------------- comm122

class Lifted1b:
    """Per-channel sparse structure of the one-body operator lifted to the two-body space.

    For a ket column (i,j) the entries reproduce Commutator::comm122ss:
    W2[:, ij] = sum_a Y2[:, aj] X1[a,i] f_ia + sum_a Y2[:, ai] X1[a,j] f_ja.
    """

    def __init__(self, ms):
        partners = ms.one_body_structure(0, 0, 0)
        self.per_channel = {}
        N = ms.norbits
        for ch in ms.sorted_channels:
            tbc = ms.channels[ch]
            J = tbc.J
            rows, cols, x1, fac = [], [], [], []
            for c in range(tbc.nkets):
                i, j = int(tbc.p[c]), int(tbc.q[c])
                flip = -(1 if ((ms.j2[i] + ms.j2[j]) // 2 - J) % 2 == 0 else -1)
                extra = SQRT2 if i == j else 1.0
                for a in partners[i]:
                    r = ms.ket_local[J, a, j]
                    if r < 0:
                        continue
                    f = flip if a > j else (SQRT2 if a == j else 1.0)
                    rows.append(r); cols.append(c); x1.append(a * N + i); fac.append(f * extra)
                if i != j:
                    for a in partners[j]:
                        r = ms.ket_local[J, a, i]
                        if r < 0:
                            continue
                        f = flip if i > a else (SQRT2 if i == a else 1.0)
                        rows.append(r); cols.append(c); x1.append(a * N + j); fac.append(f)
            idx_t = config.to_index(np.array([cols, rows], dtype=np.int64).reshape(2, -1))
            self.per_channel[ch] = (idx_t, config.to_index(np.array(x1, dtype=np.int64)),
                                    config.to_device(np.array(fac)), tbc.nkets)

    def matrix_T(self, ch, X1):
        """Sparse T^T (nk x nk) such that W = Y2 @ T."""
        idx, x1, fac, n = self.per_channel[ch]
        vals = fac * X1.reshape(-1)[x1]
        return torch.sparse_coo_tensor(idx, vals, (n, n))


def _lifted(ms):
    if "lifted1b" not in ms.cache:
        ms.cache["lifted1b"] = Lifted1b(ms)
    return ms.cache["lifted1b"]


def comm122ss(X, Y, Z):
    """[X1,Y2](2) - [Y1,X2](2) for scalar operators."""
    ms = Z.ms
    L = _lifted(ms)
    hZ = Z.herm
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb not in L.per_channel:
            continue
        WT = None
        if Y.particle_rank > 1:
            Y2 = Y.two.get_block(chb, chb)
            WT = torch.sparse.mm(L.matrix_T(chb, X.one), Y2.T.contiguous())
        if X.particle_rank > 1:
            X2 = X.two.get_block(chb, chb)
            t = torch.sparse.mm(L.matrix_T(chb, Y.one), X2.T.contiguous())
            WT = -t if WT is None else WT - t
        if WT is None:
            continue
        Z.two.block(ib).sub_(WT.T + hZ * WT)


# ----------------------------------------------------------------------------- comm222_pp_hh + 221

def comm222_pp_hh_221ss(X, Y, Z):
    if X.particle_rank < 2 or Y.particle_rank < 2:
        return
    ms = Z.ms
    # two operator-sized intermediates, in the storage pool of devices.py when there is one
    Mpp = dv.zeros(Z.two.data.numel())
    Mhh = dv.zeros(Z.two.data.numel())
    lay = Z.layout
    for ib, (chb, chk) in enumerate(lay.blocks):
        tbc = ms.channels[chb]
        Xb = X.two.get_block(chb, chk)
        Yb = Y.two.get_block(chb, chk)
        if Xb is None or Yb is None:
            continue
        wpp = config.to_device(tbc.w_pp)
        mpp = Xb @ (wpp[:, None] * Yb)
        hh = tbc.kets_hh
        nr, nc = lay.shapes[ib]
        off = lay.offsets[ib]
        if len(hh):
            hht = config.to_index(hh)
            whh = config.to_device(tbc.occ_hh)
            mhh = Xb[:, hht] @ (whh[:, None] * Yb[hht])
        else:
            mhh = torch.zeros_like(mpp)
        if Z.herm == 1:
            mpp = mpp + mpp.T
            mhh = mhh + mhh.T
        elif Z.herm == -1:
            mpp = mpp - mpp.T
            mhh = mhh - mhh.T
        else:
            mpp = mpp - Yb @ (wpp[:, None] * Xb)
            if len(hh):
                mhh = mhh - Yb[:, hht] @ (whh[:, None] * Xb[hht])
        dv.store(Mpp[off:off + nr * nc], mpp.reshape(-1))
        dv.store(Mhh[off:off + nr * nc], mhh.reshape(-1))
    # one-body part: z_ij = 1/(2j_i+1) sum_c sum_J (2J+1) [n_c Mpp_cicj + nbar_c Mhh_cicj]
    n = ms.occ
    nc = np.where(np.abs(n) > 1e-9, n, 0.0)
    nbar = np.where(np.abs(1 - n) > 1e-9, 1 - n, 0.0)
    K = get_contraction12(lay, (Z.rank_T, Z.parity), "diag")
    dZ = K(Mpp, config.to_device(np.diag(nc)), herm_y=Z.herm) + K(Mhh, config.to_device(np.diag(nbar)), herm_y=Z.herm)
    dv.axpy_into(Mpp, Mhh, -1.0)   # Z2 += Mpp - Mhh, without a third two-body-sized buffer
    del Mhh
    dv.add_into(Z.two.data, Mpp)
    _add_one_body_upper(Z, dZ)


# ----------------------------------------------------------------------------- driver

def hermitian_parts(op):
    """[(op + op^+)/2, (op - op^+)/2] with herm = +1, -1, for a non-hermitian scalar operator."""
    parts = []
    for h in (1, -1):
        P = op.same_kind(herm=h)
        P.zero = op.zero if h == 1 else 0.0
        P.one = 0.5 * (op.one + h * op.one.T)
        for ib in range(len(op.layout.blocks)):
            B = op.two.block(ib)
            P.two.block(ib).copy_(0.5 * (B + h * B.T))
        parts.append(P)
    return parts


def _drop_zero_two_body(op):
    """op, or a shallow copy with particle rank 1 when its two-body part is identically zero.

    The terms with two-body parts on both sides are then skipped, which makes commutators with a one-body
    operator (the [Omega, H0] of the perturbative Magnus expansion) cheap.  The result is unchanged.
    """
    if op.particle_rank > 1 and not bool(op.two.data.any()) and (op.three is None or not bool(op.three.data.any())):
        op = copy.copy(op)
        op.particle_rank = 1
    return op


def commutator_scalar_scalar(X, Y, terms=None):
    """Z = [X, Y] for scalar, non-reduced X and Y (CommutatorScalarScalar).

    The terms use (anti)hermiticity shortcuts, so a non-hermitian X or Y is split into its hermitian
    and anti-hermitian parts.  (imsrg++ applies the shortcuts to herm=0 operators too, which is wrong.)
    """
    if X.herm == 0 or Y.herm == 0:
        Z = None
        for A in (hermitian_parts(X) if X.herm == 0 else [X]):
            for B in (hermitian_parts(Y) if Y.herm == 0 else [Y]):
                C = commutator_scalar_scalar(A, B, terms)
                Z = C if Z is None else Z + C
        Z.herm = 0
        return Z
    from ..operator import Operator
    from . import imsrg3
    X, Y = _drop_zero_two_body(X), _drop_zero_two_body(Y)
    ms = Y.ms
    Z = Operator(ms, 0, 0, 0, 3 if imsrg3.use_imsrg3 else 2)
    if X.herm * Y.herm == 1:
        Z.herm = -1
    elif X.herm * Y.herm == -1:
        Z.herm = 1
    else:
        Z.herm = 0
    if imsrg3.use_imsrg3:
        Z.allocate_three()
    on = (lambda t: terms is None or t in terms)
    if on("comm110ss"):
        comm110ss(X, Y, Z)
    if on("comm220ss"):
        comm220ss(X, Y, Z)
    if on("comm111ss"):
        comm111ss(X, Y, Z)
    if on("comm121ss"):
        comm121ss(X, Y, Z)
    if on("comm122ss"):
        comm122ss(X, Y, Z)
    if on("comm222_pp_hh_221ss"):
        comm222_pp_hh_221ss(X, Y, Z)
    if on("comm222_phss"):
        comm222_phss(X, Y, Z)
    if imsrg3.use_imsrg3:
        imsrg3.add_imsrg3_terms(X, Y, Z, terms)
    return Z
