"""IMSRG(2) commutators with tensor or parity/isospin-changing operators (port of imsrg++).

* ``commutator_scalar_tensor``: Commutator::CommutatorScalarTensor (Commutator.cc:491-612) with the
  terms of TensorCommutators.cc (comm111st, comm121st, comm122st, comm222_pp_hh_221st) and
  comm222_phst (tensor_pandya.py).  X is a non-reduced scalar, Y and Z are reduced tensors.
* ``commutator_scalar_scalar_general``: Commutator::CommutatorScalarScalar (Commutator.cc:322-488)
  for rank_J = 0, non-reduced operators where X and/or Y change parity or Tz.

The one-body terms loop over flat element lists (orbit labels stored as int16) with a python loop
only over the intermediate J values; the two-body terms work block by block with dense products and
sparse lifted one-body operators (tensor_kernels.Lift).
"""
import math

import numpy as np
import torch

from .. import config
from .. import devices as dv
from ..kernels import get_contraction12
from ..modelspace import OCC_CUT, channel_index
from ..tensor_kernels import block_any, get_lift, hsign, lift_left, lift_right, sixj_JJL, tbme_gather
from .scalar import _add_one_body_upper, comm110ss, comm111ss
from .tables import get_layout_tables, get_tables

SQRT2 = math.sqrt(2.0)
CHUNK = 1 << 22


def _chunks(n):
    for s in range(0, n, CHUNK):
        yield s, min(n, s + CHUNK)


def _zherm(X, Y):
    """Hermiticity of [X, Y] as in CommutatorScalarScalar / CommutatorScalarTensor."""
    if X.herm == 0 or Y.herm == 0:
        return 0
    return -X.herm * Y.herm


def _rank(op):
    return (op.rank_J, op.rank_T, op.parity)


def _sq2(x, y):
    return torch.where(x == y, SQRT2, 1.0)


def _phase_t(x):
    return torch.where(x % 2 == 0, 1.0, -1.0)


def _flip_tensor(ms):
    """F[i,j] = (-1)^((j2_i - j2_j)/2), the Wigner-Eckart phase of reduced one-body elements."""
    if "flip_tensor" not in ms.cache:
        j2 = ms.j2
        ms.cache["flip_tensor"] = config.to_device(np.where(((j2[:, None] - j2[None, :]) // 2) % 2 == 0, 1.0, -1.0))
    return ms.cache["flip_tensor"]


def _add_upper_tensor(Z, D):
    """Z1(i,j) += D(i,j) (j >= i) and Z1(j,i) += hZ (-1)^(ji-jj) D(i,j) (j > i), as comm121st/comm221st."""
    Z.one += D + hsign(Z) * (torch.triu(D, 1) * _flip_tensor(Z.ms)).T


def _chan_w(ms, ch):
    """Device copies of (w_pp, kets_hh, occ_hh) of a two-body channel."""
    key = ("chan_w", ch)
    if key not in ms.occ_cache:
        t = ms.channels[ch]
        ms.occ_cache[key] = (config.to_device(t.w_pp), config.to_index(t.kets_hh), config.to_device(t.occ_hh))
    return ms.occ_cache[key]


def _quad_tensors(I, Jo, A, B):
    dev = config.device
    return tuple(torch.as_tensor(v.astype(np.int16), device=dev) for v in (I, Jo, A, B))


# ============================================================================= scalar-tensor terms

def comm111st(X, Y, Z):
    """[X1, Y1](1) (TensorCommutators.cc:25-30)."""
    Z.one += X.one @ Y.one - Y.one @ X.one


class _C121stLists:
    """(i<=j, a, b) quadruples of comm121st: a hole, b in X's (term A) or Y's (term B) one-body channel of a."""

    def __init__(self, ms, zr, xr, yr):
        occ = ms.occ
        zi, zj = np.nonzero(np.triu(ms.one_body_mask(*zr)))
        holes = np.array(ms.holes, dtype=np.int64)

        def build(mask, skip_full):
            ha, hb = np.nonzero(mask[holes])
            ha = holes[ha]
            w = occ[ha] * (1 - occ[hb])
            keep = w != 0
            if skip_full:
                keep &= np.abs(occ[hb] - 1) >= OCC_CUT
            ha, hb, w = ha[keep], hb[keep], w[keep]
            nz, nab = len(zi), len(ha)
            quads = _quad_tensors(np.repeat(zi, nab), np.repeat(zj, nab), np.tile(ha, nz), np.tile(hb, nz))
            return quads + (config.to_device(np.tile(w, nz)), nz * nab)

        self.A = build(ms.one_body_mask(*xr), False)
        self.B = build(ms.one_body_mask(*yr), True)


def comm121st(X, Y, Z):
    """[X1,Y2](1) - [Y1,X2](1) for scalar X, tensor Y (TensorCommutators.cc:47-153).

    Z_ij = sum_ab n_a nbar_b { sum_J1J2 (-1)^(jj+ja+J1+L) hat {J1 J2 L; jj ji ja}
                               [X_ab Y^J1J2_biaj - X_ba Y^J1J2_aibj]
                             + Y_ab sum_J1 (2J1+1) {ji jj L; ja jb J1} X^J1_ibaj
                             - Y_ba sum_J1 (2J1+1) {ji jj L; jb ja J1} X^J1_iabj }
    """
    ms = Z.ms
    N = ms.norbits
    Lam = Z.rank_J
    Jmax = ms.Jmax
    tab = get_tables(ms)
    key = ("c121st", _rank(Z), _rank(X), _rank(Y))
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _C121stLists(ms, _rank(Z), _rank(X), _rank(Y))
    lists = ms.occ_cache[key]
    dZ = torch.zeros(N * N, dtype=config.DTYPE, device=config.device)
    S = sixj_JJL(ms, Lam)[1]
    # term A: X one-body (scalar), Y two-body (tensor)
    I, Jo, A, B, W, n = lists.A
    lt, yd, hy = get_layout_tables(Y.layout), Y.two.data, hsign(Y)
    for s, e in _chunks(n):
        i, j, a, b = (t[s:e].long() for t in (I, Jo, A, B))
        ji, jj, ja = tab.j2[i], tab.j2[j], tab.j2[a]
        xi, xj, xa = tab.jidx[i], tab.jidx[j], tab.jidx[a]
        xab, xba = X.one[a, b], X.one[b, a]
        n1, n2 = _sq2(b, i) * _sq2(a, j), _sq2(a, i) * _sq2(b, j)
        lo1, hi1 = torch.abs(ji - ja) // 2, (ji + ja) // 2
        lo2, hi2 = torch.abs(ja - jj) // 2, (ja + jj) // 2
        pbase = (jj + ja) // 2 + Lam
        acc = torch.zeros(e - s, dtype=config.DTYPE, device=config.device)
        for J1 in range(int(lo1.min()), int(hi1.max()) + 1):
            ok1 = (lo1 <= J1) & (J1 <= hi1)
            c1 = _phase_t(pbase + J1)
            for J2 in range(abs(J1 - Lam), min(Jmax, J1 + Lam) + 1):
                ok = ok1 & (lo2 <= J2) & (J2 <= hi2)
                f1, g1 = tbme_gather(tab, lt, J1, J2, b, i, a, j, hy)
                f2, g2 = tbme_gather(tab, lt, J1, J2, a, i, b, j, hy)
                val = xab * g1 * yd[f1] * n1 - xba * g2 * yd[f2] * n2
                coeff = c1 * math.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * S[xj, xi, xa, J1, J2]
                acc += torch.where(ok, coeff * val, 0.0)
        dZ.index_add_(0, i * N + j, W[s:e] * acc)
    # term B: X two-body (scalar), Y one-body (tensor)
    I, Jo, A, B, W, n = lists.B
    lt, xd, hx = get_layout_tables(X.layout), X.two.data, hsign(X)
    six = tab.sixj
    for s, e in _chunks(n):
        i, j, a, b = (t[s:e].long() for t in (I, Jo, A, B))
        ji, jj, ja, jb = tab.j2[i], tab.j2[j], tab.j2[a], tab.j2[b]
        xi, xj, xa, xb = tab.jidx[i], tab.jidx[j], tab.jidx[a], tab.jidx[b]
        loA = torch.maximum(torch.abs(ji - jb), torch.abs(jj - ja)) // 2
        hiA = torch.minimum(ji + jb, jj + ja) // 2
        loB = torch.maximum(torch.abs(ji - ja), torch.abs(jj - jb)) // 2
        hiB = torch.minimum(ji + ja, jj + jb) // 2
        xbar_ab = torch.zeros(e - s, dtype=config.DTYPE, device=config.device)
        xbar_ba = torch.zeros_like(xbar_ab)
        for J1 in range(int(torch.minimum(loA, loB).min()), int(torch.maximum(hiA, hiB).max()) + 1):
            f, g = tbme_gather(tab, lt, J1, J1, i, b, a, j, hx)
            xbar_ab -= torch.where((loA <= J1) & (J1 <= hiA), (2 * J1 + 1) * six[xi, xj, Lam, xa, xb, J1] * g * xd[f], 0.0)
            f, g = tbme_gather(tab, lt, J1, J1, i, a, b, j, hx)
            xbar_ba -= torch.where((loB <= J1) & (J1 <= hiB), (2 * J1 + 1) * six[xi, xj, Lam, xb, xa, J1] * g * xd[f], 0.0)
        z = Y.one[b, a] * xbar_ba * _sq2(i, a) * _sq2(b, j) - Y.one[a, b] * xbar_ab * _sq2(i, b) * _sq2(a, j)
        dZ.index_add_(0, i * N + j, W[s:e] * z)
    _add_upper_tensor(Z, dZ.view(N, N))


def comm122st(X, Y, Z):
    """[X1,Y2](2) - [Y1,X2](2) for scalar X, tensor Y (TensorCommutators.cc:169-326).

    Per Z block: L_X1 Y - Y L_X1^T (J conserving lifts) + L_Y1 X + X R_Y1 (6j recoupled lifts).
    Diagonal blocks are computed on the lower triangle and mirrored with hZ, as in imsrg++.
    """
    if Z.particle_rank < 2:
        return
    ms = Z.ms
    Lam = Z.rank_J
    hZ = hsign(Z)
    xr, yr = (0, X.rank_T, X.parity), _rank(Y)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        Jb, Jk = ms.channels[chb].J, ms.channels[chk].J
        W = torch.zeros(Z.layout.shapes[ib], dtype=config.DTYPE, device=config.device)
        for t, sgn in ((lift_left(get_lift(ms, chb, Jb, xr), X.one, Y, chk), 1),
                       (lift_right(get_lift(ms, chk, Jk, xr), X.one, Y, chb), -1),
                       (lift_left(get_lift(ms, chb, Jk, yr, "left", Lam), Y.one, X, chk), 1),
                       (lift_right(get_lift(ms, chk, Jb, yr, "right", Lam), Y.one, X, chb), 1)):
            if t is not None:
                W += sgn * t
        Zb = Z.two.block(ib)
        if chb == chk:
            Zb += torch.tril(W) + hZ * torch.tril(W, -1).T
        else:
            Zb += W


class _C221stLists:
    """(i<=j, c) triples for the one-body part of comm222_pp_hh_221st, with the n_c / nbar_c weights."""

    def __init__(self, ms, zr):
        zi, zj = np.nonzero(np.triu(ms.one_body_mask(*zr)))
        N = ms.norbits
        hole = np.zeros(N, dtype=bool)
        hole[ms.holes] = True
        wpp = np.where(hole, ms.occ, 0.0)
        whh = np.where(hole, 1.0 - ms.occ, 1.0)
        nz = len(zi)
        c = np.arange(N)
        self.quads = _quad_tensors(np.repeat(zi, N), np.repeat(zj, N), np.tile(c, nz), np.tile(c, nz))[:3]
        self.wpp = config.to_device(np.tile(wpp, nz))
        self.whh = config.to_device(np.tile(whh, nz))
        self.n = nz * N


def comm222_pp_hh_221st(X, Y, Z):
    """pp/hh ladder [X2,Y2](2) and its one-body contraction (TensorCommutators.cc:333-492).

    Mpp = X P_pp(ab) Y - Y P_pp X, Mhh = X P_hh Y - Y P_hh X with the intermediate channels
    ch_XY = (J_bra, p_bra + p_X, Tz_bra), ch_YX = (J_ket, p_ket + p_X, Tz_ket).
    """
    if X.rank_T != 0:
        raise NotImplementedError("comm222_pp_hh_221st can't handle an isospin-changing scalar operator (as imsrg++)")
    ms = Z.ms
    N = ms.norbits
    lay = Z.layout
    Lam = Z.rank_J
    # two operator-sized intermediates, in the storage pool of devices.py when there is one
    Mpp = dv.zeros(Z.two.data.numel())
    Mhh = dv.zeros(Z.two.data.numel())
    for ib, (chb, chk) in enumerate(lay.blocks):
        tb, tk = ms.channels[chb], ms.channels[chk]
        mpp = torch.zeros(lay.shapes[ib], dtype=config.DTYPE, device=config.device)
        mhh = torch.zeros_like(mpp)
        for ch_ab, L_op, R_op, cl, cr, sgn in ((channel_index(tb.J, (tb.parity + X.parity) % 2, tb.Tz), X, Y, chb, chk, 1),
                                               (channel_index(tk.J, (tk.parity + X.parity) % 2, tk.Tz), Y, X, chb, chk, -1)):
            Lb = block_any(L_op, cl, ch_ab)
            Rb = block_any(R_op, ch_ab, cr)
            if Lb is None or Rb is None:
                continue
            wpp, hh, nn = _chan_w(ms, ch_ab)
            mpp += sgn * (Lb @ (wpp[:, None] * Rb))
            if len(hh):
                mhh += sgn * (Lb[:, hh] @ (nn[:, None] * Rb[hh]))
        off = lay.offsets[ib]
        dv.store(Mpp[off:off + mpp.numel()], mpp.reshape(-1))
        dv.store(Mhh[off:off + mhh.numel()], mhh.reshape(-1))
    # one-body part (first, so that Mpp can then become Mpp - Mhh in place): Z_ij = sum_c sum_J1J2 hat {J1 J2 L; jj ji jc} (-1)^(jj+jc+J1+L) [n_c Mpp + nbar_c Mhh]_cicj
    key = ("c221st", _rank(Z))
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _C221stLists(ms, _rank(Z))
    lists = ms.occ_cache[key]
    tab = get_tables(ms)
    lt = get_layout_tables(lay)
    S = sixj_JJL(ms, Lam)[1]
    hz = hsign(Z)
    dZ = torch.zeros(N * N, dtype=config.DTYPE, device=config.device)
    I, Jo, C = lists.quads
    for s, e in _chunks(lists.n):
        i, j, c = (t[s:e].long() for t in (I, Jo, C))
        ji, jj, jc = tab.j2[i], tab.j2[j], tab.j2[c]
        xi, xj, xc = tab.jidx[i], tab.jidx[j], tab.jidx[c]
        wpp, whh = lists.wpp[s:e], lists.whh[s:e]
        lo1, hi1 = torch.abs(jc - ji) // 2, (jc + ji) // 2
        lo2, hi2 = torch.abs(jc - jj) // 2, (jc + jj) // 2
        pbase = (jj + jc) // 2 + Lam
        norm = _sq2(c, i) * _sq2(c, j)
        acc = torch.zeros(e - s, dtype=config.DTYPE, device=config.device)
        for J1 in range(int(lo1.min()), int(hi1.max()) + 1):
            ok1 = (lo1 <= J1) & (J1 <= hi1)
            c1 = _phase_t(pbase + J1)
            for J2 in range(abs(J1 - Lam), min(ms.Jmax, J1 + Lam) + 1):
                ok = ok1 & (lo2 <= J2) & (J2 <= hi2)
                f, g = tbme_gather(tab, lt, J1, J2, c, i, c, j, hz)
                m = wpp * dv.take(Mpp, f) + whh * dv.take(Mhh, f)
                coeff = c1 * math.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * S[xj, xi, xc, J1, J2]
                acc += torch.where(ok, coeff * g * m, 0.0)
        dZ.index_add_(0, i * N + j, acc * norm)
    if Z.particle_rank > 1:
        dv.axpy_into(Mpp, Mhh, -1.0)
        del Mhh
        dv.add_into(Z.two.data, Mpp)
    _add_upper_tensor(Z, dZ.view(N, N))


def _import_phst():
    try:
        from .tensor_pandya import comm222_phst
    except ImportError as err:
        raise NotImplementedError("comm222_phst (commutator/tensor_pandya.py) is not available") from err
    return comm222_phst


def _symmetrize_tensor(Z):
    """Operator::Symmetrize / AntiSymmetrize for rank_J > 0 (Operator.cc:1845-1893): one-body only,
    Z(j,i) = herm (-1)^(ji-jj) Z(i,j) for j > i in the one-body channel; the two-body part is untouched
    (TwoBodyME::Symmetrize/AntiSymmetrize return early for rank_J > 0)."""
    if Z.herm == 0:
        return
    M = torch.as_tensor(np.triu(Z.ms.one_body_mask(*_rank(Z)), 1), device=config.device)
    Z.one = torch.where(M.T, (Z.one * (Z.herm * _flip_tensor(Z.ms))).T, Z.one)


def commutator_scalar_tensor(X, Y, terms=None):
    """Z = [X, Y] with X a non-reduced scalar (rank_J = 0) and Y a reduced tensor (CommutatorScalarTensor)."""
    from .. import devices
    from ..operator import Operator
    X, Y = devices.compute(X), devices.compute(Y)
    from . import imsrg3
    ms = Y.ms
    # imsrg++ gives Z the particle rank of Y; with the tensor IMSRG(3) terms on, Z always has a three-body part
    prank = max(Y.particle_rank, 3) if imsrg3.tensor_terms_on() else Y.particle_rank
    Z = Operator(ms, Y.rank_J, Y.rank_T, (X.parity + Y.parity) % 2, prank, herm=_zherm(X, Y), reduced=True)
    on = (lambda t: terms is None or t in terms)
    if on("comm111st"):
        comm111st(X, Y, Z)
    if on("comm121st"):
        comm121st(X, Y, Z)
    if on("comm122st"):
        comm122st(X, Y, Z)
    if on("comm222_pp_hh_221st"):
        comm222_pp_hh_221st(X, Y, Z)
    if on("comm222_phst"):
        _import_phst()(X, Y, Z)
    if imsrg3.tensor_terms_on():
        if Y.rank_T != 0:
            raise NotImplementedError("IMSRG(3) tensor commutators with isospin-changing operators")
        Z.allocate_three()
        imsrg3.add_imsrg3_tensor_terms(X, Y, Z, terms)
    if Z.rank_J > 0:
        _symmetrize_tensor(Z)
    return Z


# ============================================================================= scalar-scalar, parity/Tz changing

def comm220ss(X, Y, Z):
    """[X2,Y2](0) (Commutator.cc:687-787), including the ch_bra != ch_ket blocks of parity-odd X, Y."""
    if (X.particle_rank < 2 or Y.particle_rank < 2 or Z.herm == -1 or Z.rank_J > 0 or Z.rank_T > 0
            or (X.parity + Y.parity) % 2):
        return
    ms = Z.ms
    hX, hY = hsign(X), hsign(Y)
    z0 = 0.0
    for ib, (chb, chk) in enumerate(X.layout.blocks):
        Yb = Y.two.get_block(chb, chk)
        if Yb is None:
            continue
        Xb = X.two.block(ib)
        J = ms.channels[chb].J
        wpp_b, hh_b, nn_b = _chan_w(ms, chb)
        wpp_k, hh_k, nn_k = _chan_w(ms, chk)
        if len(hh_b):
            z0 += 2 * (2 * J + 1) * hY * float(torch.sum(Xb[hh_b] * Yb[hh_b] * nn_b[:, None] * wpp_k[None, :]))
        if chb != chk and len(hh_k):
            z0 += 2 * (2 * J + 1) * hX * float(torch.sum(Xb[:, hh_k] * Yb[:, hh_k] * wpp_b[:, None] * nn_k[None, :]))
    Z.zero += z0


def _add_one_body_upper_ss(Z, dZ):
    """scalar._add_one_body_upper plus the imsrg++ quirk for non-hermitian Z (comm121ss, comm222_pp_hh_221ss):
    there jmin = 0, so the 'jmin == i and j != i' mirror still fires for orbit i = 0: Z(j,0) += -Z(0,j)."""
    _add_one_body_upper(Z, dZ)
    if Z.herm == 0:
        Z.one[1:, 0] -= dZ[0, 1:]


def comm121ss(X, Y, Z):
    """[X1,Y2](1) - [Y1,X2](1) (Commutator.cc:818-879) for any rank_J = 0 operators.

    Same contraction as scalar.comm121ss; elements of transposed blocks use 'hermitian ? + : -'.
    """
    ms = Z.ms
    n = config.to_device(ms.occ)
    dn = n[None, :] - n[:, None]
    zs = (Z.rank_T, Z.parity)
    dZ = torch.zeros_like(Z.one)
    if Y.particle_rank > 1:
        K = get_contraction12(Y.layout, zs, (X.rank_T, X.parity))
        dZ += K(Y.two.data, X.one.T * dn, herm_y=hsign(Y))
    if X.particle_rank > 1:
        K = get_contraction12(X.layout, zs, (Y.rank_T, Y.parity))
        dZ -= K(X.two.data, Y.one.T * dn, herm_y=hsign(X))
    _add_one_body_upper_ss(Z, dZ * config.to_device(ms.one_body_mask(0, Z.rank_T, Z.parity)))


def comm122ss_slower(X, Y, Z):
    """[X1,Y2](2) - [Y1,X2](2) for parity/isospin-changing operators (Commutator.cc:1188-1290).

    W = L_X1 Y + X L_Y1^T - L_Y1 X - Y L_X1^T per Z block; for diagonal blocks only the upper
    triangle is computed and AddToTBME mirrors it with herm (nothing for non-hermitian Z).
    """
    if Z.particle_rank < 2:
        return
    ms = Z.ms
    xr, yr = _rank(X), _rank(Y)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        J = ms.channels[chb].J
        W = torch.zeros(Z.layout.shapes[ib], dtype=config.DTYPE, device=config.device)
        for t, sgn in ((lift_left(get_lift(ms, chb, J, xr), X.one, Y, chk), 1),
                       (lift_right(get_lift(ms, chk, J, yr), Y.one, X, chb), 1),
                       (lift_left(get_lift(ms, chb, J, yr), Y.one, X, chk), -1),
                       (lift_right(get_lift(ms, chk, J, xr), X.one, Y, chb), -1)):
            if t is not None:
                W += sgn * t
        Zb = Z.two.block(ib)
        if chb == chk:
            Zb += torch.triu(W) + Z.herm * torch.triu(W, 1).T
        else:
            Zb += W


def comm222_pp_hh_221ss(X, Y, Z):
    """pp/hh ladder and its one-body part for parity/Tz-changing operators (Commutator.cc:1334-1555).

    Intermediate channels as in ConstructScalarMpp_Mhh: if X changes parity or Tz,
    ch_ab_XY = (J, p_bra + p_X, Tz_ket if X changes Tz else Tz_bra) and ch_ab_YX likewise.
    """
    if X.particle_rank < 2 or Y.particle_rank < 2:
        return
    if X.rank_T != 0 and Y.rank_T != 0:
        raise NotImplementedError("Taking the commutator of two isospin-changing operators (not in imsrg++)")
    ms = Z.ms
    lay = Z.layout
    Mpp = dv.zeros(Z.two.data.numel())
    Mhh = dv.zeros(Z.two.data.numel())
    for ib, (chb, chk) in enumerate(lay.blocks):
        tb, tk = ms.channels[chb], ms.channels[chk]
        ch_XY, ch_YX = chb, chk
        if X.rank_T != 0 or X.parity != 0:
            Tz_XY, Tz_YX = (tk.Tz, tb.Tz) if X.rank_T != 0 else (tb.Tz, tk.Tz)
            ch_XY = channel_index(tb.J, (tb.parity + X.parity) % 2, Tz_XY)
            ch_YX = channel_index(tb.J, (tk.parity + X.parity) % 2, Tz_YX)
        X_ijab, Y_abkl = block_any(X, chb, ch_XY), block_any(Y, ch_XY, chk)
        Y_ijab, X_abkl = block_any(Y, chb, ch_YX), block_any(X, ch_YX, chk)
        mpp = torch.zeros(lay.shapes[ib], dtype=config.DTYPE, device=config.device)
        mhh = torch.zeros_like(mpp)
        if X_ijab is not None and Y_abkl is not None:
            wpp, hh, nn = _chan_w(ms, ch_XY)
            mpp += X_ijab @ (wpp[:, None] * Y_abkl)
            if len(hh):
                mhh += X_ijab[:, hh] @ (nn[:, None] * Y_abkl[hh])
        if Z.herm != 0 and chb == chk:
            mpp = mpp + Z.herm * mpp.T
            mhh = mhh + Z.herm * mhh.T
        elif Y_ijab is not None and X_abkl is not None:
            wpp, hh, nn = _chan_w(ms, ch_YX)
            mpp -= Y_ijab @ (wpp[:, None] * X_abkl)
            if len(hh):
                mhh -= Y_ijab[:, hh] @ (nn[:, None] * X_abkl[hh])
        off = lay.offsets[ib]
        dv.store(Mpp[off:off + mpp.numel()], mpp.reshape(-1))
        dv.store(Mhh[off:off + mhh.numel()], mhh.reshape(-1))
    n = ms.occ
    nc = np.where(np.abs(n) > 1e-9, n, 0.0)
    nbar = np.where(np.abs(1 - n) > 1e-9, 1 - n, 0.0)
    K = get_contraction12(lay, (Z.rank_T, Z.parity), "diag")
    hz = hsign(Z)
    dZ = K(Mpp, config.to_device(np.diag(nc)), herm_y=hz) + K(Mhh, config.to_device(np.diag(nbar)), herm_y=hz)
    dv.axpy_into(Mpp, Mhh, -1.0)          # Z2 += Mpp - Mhh
    del Mhh
    dv.add_into(Z.two.data, Mpp)
    _add_one_body_upper_ss(Z, dZ)


def comm222_phss(X, Y, Z):
    """Particle-hole term for parity/Tz-changing operators (Commutator.cc:1945-2001): calls comm222_phst
    with the non-conserving operator reduced (and Z reduced during the call)."""
    if X.particle_rank < 2 or Y.particle_rank < 2:
        return
    comm222_phst = _import_phst()

    def not_reduced(op):
        return op.copy().make_not_reduced() if op.reduced else op

    z_was_reduced = Z.reduced
    if X.parity == 0 and X.rank_T == 0:
        A, B = not_reduced(X), Y.copy().make_reduced()
    elif Y.parity == 0 and Y.rank_T == 0:
        A, B = not_reduced(Y), (-X).make_reduced()
    elif X.rank_T == 0 and Y.rank_T == 0:
        A, B = not_reduced(X), Y.copy().make_reduced()
    else:
        raise NotImplementedError(f"comm222_phss not supported with parity {X.parity} {Y.parity}, "
                                  f"isospin {X.rank_T} {Y.rank_T} (as imsrg++)")
    Z.make_reduced()
    comm222_phst(A, B, Z)
    if not z_was_reduced:
        Z.make_not_reduced()


def commutator_scalar_scalar_general(X, Y, terms=None):
    """Z = [X, Y] for non-reduced rank_J = 0 operators that change parity and/or Tz (CommutatorScalarScalar).

    Z is returned not reduced; commutator() reduces it when it changes parity or Tz.
    """
    from ..operator import Operator
    ms = Y.ms
    Z = Operator(ms, 0, X.rank_T + Y.rank_T, (X.parity + Y.parity) % 2, 2, herm=_zherm(X, Y), reduced=False)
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
        comm122ss_slower(X, Y, Z)
    if on("comm222_pp_hh_221ss"):
        comm222_pp_hh_221ss(X, Y, Z)
    if on("comm222_phss"):
        comm222_phss(X, Y, Z)
    return Z
