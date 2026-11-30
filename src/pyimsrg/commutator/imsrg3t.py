"""IMSRG(3) commutator terms with a scalar X and a spherical tensor Y (port of the tensor terms of
Commutator/TensorCommutators.cc: comm331st, comm231st, comm132st, comm232st, comm133st, comm223st and the
terms above n^7).

Y and Z are tensors of rank Lambda with reduced matrix elements; their three-body parts are threebody.ThreeBodyME
blocks between three-body channels (bra twoJ, ket twoJ').  The scalar X is not reduced.  The terms generalize the
scalar ones of imsrg3.py: the "2+1" expansions R (per three-body channel) are the same, a tensor block uses the
expansion of its bra channel on the left and of its ket channel on the right, and the recouplings acquire the
6j/9j symbols with Lambda of imsrg++.
"""
import math

import numpy as np
import torch

from .. import config
from ..angmom.wigner import sixj_array
from . import imsrg3 as S3


def _sign(op):
    return 1 if op.herm == 1 else -1


def symmetrize_like_cpp(Z):
    """Operator::Symmetrize / AntiSymmetrize at the end of CommutatorScalarTensor (one-body part)."""
    from .tensor import _symmetrize_tensor
    _symmetrize_tensor(Z)


def _three(op):
    return op.three if (op.particle_rank >= 3 and op.three is not None) else None


class _SixJ2:
    """t[ia, ib, iA, iB, J] = {ja jb Lam; A B J}: one-body ja, jb (j = i + 1/2), three-body A, B (A = iA + 1/2),
    integer J, for a fixed Lambda."""

    def __init__(self, ms, Lam, twoJ_max):
        nj = (ms.one_body_jmax + 1) // 2
        nA = (twoJ_max - 1) // 2 + 1
        nJ = ms.Jmax + 1
        j2 = 2 * np.arange(nj) + 1
        A2 = 2 * np.arange(nA) + 1
        a, b, A, B, J = np.meshgrid(j2, j2, A2, A2, 2 * np.arange(nJ), indexing="ij")
        self.t_np = sixj_array(a, b, np.full_like(a, 2 * Lam), A, B, J)
        self.t = config.to_device(self.t_np)


def _sixj2(space, Lam):
    key = ("3bt_sixj2", Lam, id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _SixJ2(ms, Lam, space.twoJ_pph)
    return ms.cache[key]


def _ph(x):
    return np.where(np.asarray(x) % 2 == 0, 1.0, -1.0)


def tblock(T3, chb, chk):
    """Dense block <chb| T3 |chk> of a (tensor) three-body part for either orientation: a block with
    chb > chk is herm (-1)^((twoJ_b - twoJ_k)/2) times the transpose of the stored one; None if absent."""
    if chb <= chk:
        return T3.get_block(chb, chk)
    m = T3.get_block(chk, chb)
    if m is None:
        return None
    sp = T3.space
    return m.T * float(T3.herm * _ph((sp.channels[chb].twoJ - sp.channels[chk].twoJ) // 2))


def _all_pairs(T3):
    """All (bra, ket) channel pairs of a three-body part, both orientations."""
    for chb, chk in T3.layout.blocks:
        yield chb, chk
        if chb != chk:
            yield chk, chb


def _add_upper_mirror(Z, dZ):
    """Z1(i,j) += dZ for j >= i and Z1(j,i) += (-1)^(ji-jj) hZ dZ(i,j) for j > i (the loops of imsrg++)."""
    ms = Z.ms
    hZ = _sign(Z)
    j2 = ms.j2
    U = torch.triu(dZ, diagonal=1)
    ph = config.to_device(_ph((j2[:, None] - j2[None, :]) // 2))
    Z.one += torch.triu(dZ) + hZ * (ph * U).T


# ----------------------------------------------------------------------------- 1-body outputs

def comm331st(X, Y, Z):
    """Z_ij += 1/12 sum (n_a n_b nbar_cde + nbar_a nbar_b n_cde) (-1)^(jj+j0+J1+L) sqrt((j0+1)(j1+1))
               {jj ji L; j0 j1 J1} [X^j0_{(ab)J1 i, cde} Y^(j0,j1)_{cde, (ab)J1 j} - Y^(j0,j1)_{(ab)J1 i, cde} X^j1_{cde,(ab)J1 j}]."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    ms = Z.ms
    Lam = Z.rank_J
    sp = Y3.space
    occ = S3._channel_occ(sp)
    by = S3._groups_by_channel(sp)
    six = _sixj2(sp, Lam)
    n = ms.occ
    j2 = ms.j2
    hx = (j2 - 1) // 2
    dZ = torch.zeros_like(Z.one)
    for chb, chk in _all_pairs(Y3):
        y = tblock(Y3, chb, chk)
        c3b, c3k = sp.channels[chb], sp.channels[chk]
        xb, xk = X3.get_block(chb, chb), X3.get_block(chk, chk)
        if xb is None or xk is None:
            continue
        j0, j1 = c3b.twoJ, c3k.twoJ
        sUb, sOb = occ.S[chb] * occ.U[chb], occ.S[chb] * occ.O[chb]
        sUk, sOk = occ.S[chk] * occ.U[chk], occ.S[chk] * occ.O[chk]
        MU = xb @ (sUb[:, None] * y) - y @ (sUk[:, None] * xk)
        MO = xb @ (sOb[:, None] * y) - y @ (sOk[:, None] * xk)
        for ch2, d in by.items():
            if chb not in d or chk not in d:
                continue
            _, Ib, n2, Rb = d[chb]
            _, Ik, _, Rk = d[chk]
            tbc = ms.channels[ch2]
            J1 = tbc.J
            P = config.to_device(n[tbc.p] * n[tbc.q])
            Q = config.to_device((1 - n[tbc.p]) * (1 - n[tbc.q]))
            sab = config.to_device(np.where(tbc.p == tbc.q, 1.0, 2.0))
            AU = S3._rmr2(Rb, MU, Rk).reshape(len(Ib), n2, len(Ik), n2)
            AO = S3._rmr2(Rb, MO, Rk).reshape(len(Ib), n2, len(Ik), n2)
            dU = torch.diagonal(AU, dim1=1, dim2=3)
            dO = torch.diagonal(AO, dim1=1, dim2=3)
            zij = (dU * (sab * P) + dO * (sab * Q)).sum(-1)                  # (i, j)
            w = (_ph((j2[Ik][None, :] + j0) // 2 + J1 + Lam) * math.sqrt((j0 + 1) * (j1 + 1))
                 * six.t_np[hx[Ik][None, :], hx[Ib][:, None], (j0 - 1) // 2, (j1 - 1) // 2, J1])
            Ii, Ij = config.to_index(Ib), config.to_index(Ik)
            dZ[Ii[:, None], Ij[None, :]] += zij * config.to_device(w) / 12.0
    mask = torch.as_tensor(np.triu(ms.one_body_mask(Lam, Z.rank_T, Z.parity)), device=config.device)
    _add_upper_mirror(Z, torch.where(mask, dZ, 0.0))


def _pair_occ(ms, ch_ab, ch_cd):
    """W[ab, cd] = n_a n_b nbar_c nbar_d (1/2 for a == b, c == d) sqrt2^(a==b) sqrt2^(c==d) (ordered sums of
    imsrg++ with 1/4, unnormalized two-body elements from normalized blocks)."""
    n = ms.occ
    ta, tc = ms.channels[ch_ab], ms.channels[ch_cd]
    P = n[ta.p] * n[ta.q] * np.where(ta.p == ta.q, 0.5 * math.sqrt(2.0), 1.0)
    Q = (1 - n[tc.p]) * (1 - n[tc.q]) * np.where(tc.p == tc.q, 0.5 * math.sqrt(2.0), 1.0)
    W = P[:, None] * Q[None, :]
    W = np.where(np.abs(n[ta.p] * n[ta.q])[:, None] * np.abs((1 - n[tc.p]) * (1 - n[tc.q]))[None, :] < 1e-8, 0.0, W)
    return config.to_device(W)


def comm231st(X, Y, Z):
    """Z_ij += 1/4 sum n_a n_b nbar_c nbar_d {
          (-1)^(jj+j1+J1+L) sqrt((j1+1)(j2+1)) {ji jj L; j2 j1 J1} [X_abcd Y^(j1,j2)_{(cd)J1 i,(ab)J1 j} - Y^(j1,j2)_{(ab) i,(cd) j} X_cdab]
        + (-1)^(ji+j1+J1) (j1+1) {L J2 J1; j1 ji jj} X^j1_{(ab)J1 i,(cd)J2 j} Y^J2J1_cdab
        - (-1)^(ji+j1+J2) (j1+1) {L J2 J1; j1 jj ji} Y^J1J2_abcd X^j1_{(cd)J2 i,(ab)J1 j} }."""
    from ..tensor_kernels import block_any
    X3, Y3 = _three(X), _three(Y)
    ms = Z.ms
    Lam = Z.rank_J
    j2 = ms.j2
    hx = (j2 - 1) // 2
    dZ = torch.zeros_like(Z.one)
    if Y3 is not None:
        sp = Y3.space
        by = S3._groups_by_channel(sp)
        six = _sixj2(sp, Lam)
        for chb, chk in _all_pairs(Y3):
            y = tblock(Y3, chb, chk)
            j1, j2k = sp.channels[chb].twoJ, sp.channels[chk].twoJ
            for ch2, d in by.items():
                if chb not in d or chk not in d:
                    continue
                blk = X.two.get_block(ch2, ch2)
                if blk is None:
                    continue
                _, Ib, n2, Rb = d[chb]
                _, Ik, _, Rk = d[chk]
                tbc = ms.channels[ch2]
                J1 = tbc.J
                W = _pair_occ(ms, ch2, ch2)                                       # [ab, cd]
                xu = blk                       # _pair_occ carries the sqrt2 of a == b
                T = S3._rmr2(Rb, y, Rk).reshape(len(Ib), n2, len(Ik), n2)       # [i, pair, j, pair]
                z = torch.einsum("icjd,dc->ij", T, W * xu) - torch.einsum("idjc,dc->ij", T, W * xu.T)
                w = (_ph((j2[Ik][None, :] + j1) // 2 + J1 + Lam) * math.sqrt((j1 + 1) * (j2k + 1))
                     * six.t_np[hx[Ib][:, None], hx[Ik][None, :], (j2k - 1) // 2, (j1 - 1) // 2, J1])
                Ii, Ij = config.to_index(Ib), config.to_index(Ik)
                dZ[Ii[:, None], Ij[None, :]] += z * config.to_device(w)
    if X3 is not None:
        sp = X3.space
        by = S3._groups_by_channel(sp)
        six6 = sp.sixj_ph                         # {J1 J2 J3; j1 j2 J}
        for c3 in sp.channels:
            x = X3.get_block(c3.index, c3.index)
            if x is None:
                continue
            tj = c3.twoJ
            iJ = (tj - 1) // 2
            groups = [(ch2, d[c3.index]) for ch2, d in by.items() if c3.index in d]
            for ch_ab, (_, Ia, na_, Ra) in groups:
                ta = ms.channels[ch_ab]
                for ch_cd, (_, Ic, nc_, Rc) in groups:
                    tc = ms.channels[ch_cd]
                    if not (abs(ta.J - tc.J) <= Lam <= ta.J + tc.J):
                        continue
                    y_cdab = block_any(Y, ch_cd, ch_ab)
                    y_abcd = block_any(Y, ch_ab, ch_cd)
                    if y_cdab is None and y_abcd is None:
                        continue
                    Wac = _pair_occ(ms, ch_ab, ch_cd)                              # n_a n_b nbar_c nbar_d [ab, cd]
                    # first: X^j1_{(ab) i,(cd) j} Y^J2J1_cdab, i in Ia (bra spectator of ab), j in Ic
                    if y_cdab is not None:
                        T = S3._rmr2(Ra, x, Rc).reshape(len(Ia), na_, len(Ic), nc_)
                        yu = y_cdab                                                 # [cd, ab]
                        z = torch.einsum("iajc,ca->ij", T, Wac.T * yu)
                        w = (_ph((j2[Ia][:, None] + tj) // 2 + ta.J) * (tj + 1)
                             * six6.t_np[six6.index(tc.J, ta.J, Lam, hx[Ia][:, None], hx[Ic][None, :], iJ)])
                        dZ[config.to_index(Ia)[:, None], config.to_index(Ic)[None, :]] += z * config.to_device(w)
                    # second: - Y^J1J2_abcd X^j1_{(cd) i,(ab) j}, i in Ic, j in Ia
                    if y_abcd is not None:
                        T = S3._rmr2(Rc, x, Ra).reshape(len(Ic), nc_, len(Ia), na_)
                        yu = y_abcd                                                 # [ab, cd]
                        z = torch.einsum("icja,ac->ij", T, Wac * yu)
                        w = (_ph((j2[Ic][:, None] + tj) // 2 + tc.J) * (tj + 1)
                             * six6.t_np[six6.index(tc.J, ta.J, Lam, hx[Ia][None, :], hx[Ic][:, None], iJ)])
                        dZ[config.to_index(Ic)[:, None], config.to_index(Ia)[None, :]] -= z * config.to_device(w)
    mask = torch.as_tensor(np.triu(ms.one_body_mask(Lam, Z.rank_T, Z.parity)), device=config.device)
    _add_upper_mirror(Z, torch.where(mask, dZ, 0.0))


class _SixJ3:
    """t[J1, J2, ia, iB, iA] = {Lam J1 J2; ja B A}: integer J1, J2 (fixed Lambda), one-body ja, three-body B, A."""

    def __init__(self, ms, Lam, twoJ_max):
        nj = (ms.one_body_jmax + 1) // 2
        nA = (twoJ_max - 1) // 2 + 1
        nJ = ms.Jmax + 1
        J = 2 * np.arange(nJ)
        A2 = 2 * np.arange(nA) + 1
        J1, J2, a, B, A = np.meshgrid(J, J, 2 * np.arange(nj) + 1, A2, A2, indexing="ij")
        self.t_np = sixj_array(np.full_like(J1, 2 * Lam), J1, J2, a, B, A)


def _sixj3(space, Lam):
    key = ("3bt_sixj3", Lam, id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _SixJ3(ms, Lam, space.twoJ_pph)
    return ms.cache[key]


def _add_two_body_upper(Z, D):
    """Z2 += D (dict over the blocks of Z): diagonal blocks get the upper triangle (ket >= bra) and its mirror
    with hZ (AddToTBME), the others the whole block."""
    hZ = _sign(Z)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        d = D.get((chb, chk))
        if d is None:
            continue
        if chb == chk:
            Z.two.block(ib).add_(torch.triu(d) + hZ * torch.triu(d, diagonal=1).T)
        else:
            Z.two.block(ib).add_(d)


def comm132st(X, Y, Z):
    """Z_{(ij)J1,(kl)J2} += sum_ab (n_a - n_b) {
          X_ab sum_{j1 j2} (-1)^(ja+j2+J1+L) sqrt((j1+1)(j2+1)) {L J1 J2; ja j2 j1} Y^(j1,j2)_{(ij)J1 b,(kl)J2 a}
        - Y_ab sum_{j1} (-1)^(ja+j1+J2) (j1+1) {J2 L J1; jb j1 ja} X^j1_{(ij)J1 b,(kl)J2 a} } / sqrt((1+d_ij)(1+d_kl))."""
    X3, Y3 = _three(X), _three(Y)
    ms = Z.ms
    Lam = Z.rank_J
    n = ms.occ
    j2 = ms.j2
    hx = (j2 - 1) // 2
    D = {}
    zblocks = set(Z.layout.blocks)
    dn = n[:, None] - n[None, :]
    dn = np.where(np.abs(dn) < 1e-8, 0.0, dn)
    dn_t = config.to_device(dn)

    def add(key, v):
        D[key] = D[key] + v if key in D else v

    if Y3 is not None:
        sp = Y3.space
        by = S3._groups_by_channel(sp)
        six = _sixj3(sp, Lam)
        Wx = dn_t * X.one                                  # [a, b] = (n_a - n_b) X_ab
        for chb, chk in _all_pairs(Y3):
            y = tblock(Y3, chb, chk)
            t1, t2 = sp.channels[chb].twoJ, sp.channels[chk].twoJ
            gb = [(ch2, d[chb]) for ch2, d in by.items() if chb in d]
            gk = [(ch2, d[chk]) for ch2, d in by.items() if chk in d]
            for ch_bra, (_, Ib, nb, Rb) in gb:
                J1 = ms.channels[ch_bra].J
                for ch_ket, (_, Ik, nk, Rk) in gk:
                    if (ch_bra, ch_ket) not in zblocks:
                        continue
                    J2 = ms.channels[ch_ket].J
                    T = S3._rmr2(Rb, y, Rk).reshape(len(Ib), nb, len(Ik), nk)      # [b, ij, a, kl]
                    w = (_ph((j2[Ik] + t2) // 2 + J1 + Lam) * math.sqrt((t1 + 1) * (t2 + 1))
                         * six.t_np[J1, J2, hx[Ik], (t2 - 1) // 2, (t1 - 1) // 2])     # per a
                    W = Wx[config.to_index(Ik)][:, config.to_index(Ib)] * config.to_device(w)[:, None]   # [a, b]
                    add((ch_bra, ch_ket), torch.einsum("bxay,ab->xy", T, W))
    if X3 is not None:
        sp = X3.space
        by = S3._groups_by_channel(sp)
        six6 = sp.sixj_ph
        Wy = dn_t * Y.one                                  # [a, b] = (n_a - n_b) Y_ab
        for c3 in sp.channels:
            x = X3.get_block(c3.index, c3.index)
            if x is None:
                continue
            t1 = c3.twoJ
            groups = [(ch2, d[c3.index]) for ch2, d in by.items() if c3.index in d]
            for ch_bra, (_, Ib, nb, Rb) in groups:
                J1 = ms.channels[ch_bra].J
                for ch_ket, (_, Ik, nk, Rk) in groups:
                    if (ch_bra, ch_ket) not in zblocks:
                        continue
                    J2 = ms.channels[ch_ket].J
                    T = S3._rmr2(Rb, x, Rk).reshape(len(Ib), nb, len(Ik), nk)      # [b, ij, a, kl]
                    w = (_ph((j2[Ik][:, None] + t1) // 2 + J2) * (t1 + 1)
                         * six6.t_np[six6.index(J2, J1, Lam, hx[Ib][None, :], hx[Ik][:, None], (t1 - 1) // 2)])
                    W = Wy[config.to_index(Ik)][:, config.to_index(Ib)] * config.to_device(w)    # [a, b]
                    add((ch_bra, ch_ket), -torch.einsum("bxay,ab->xy", T, W))
    for (chb, chk), d in D.items():
        tb, tk = ms.channels[chb], ms.channels[chk]
        nb_ = config.to_device(1.0 / np.sqrt(np.where(tb.p == tb.q, 2.0, 1.0)))
        nk_ = config.to_device(1.0 / np.sqrt(np.where(tk.p == tk.q, 2.0, 1.0)))
        D[(chb, chk)] = d * nb_[:, None] * nk_[None, :]
    _add_two_body_upper(Z, D)


# ----------------------------------------------------------------------------- 3-body outputs

class _LiftT:
    """A one-body tensor Y1 (rank Lambda, parity, isospin rank) acting on one orbit of the three-body kets, between
    three-body channels (comm133st):
      bra side, for <ijk| in channel b:  sum over the "2+1" states s = |(pq)J3, a> of channel k of
          coef * Y1(x, a)                (x = k, i, j)        ->  C_b (n_b x n21_k),  Z += C_b R_k X_k
      ket side, for |lmn> in channel k:  sum over the "2+1" states s of channel b of
          coef * Y1(a, x)                (x = n, l, m)        ->  C_k (n21_b x n_k),  Z += X_b R_b^T C_k
    with the coefficients of imsrg++ (6j symbols with Lambda)."""

    def __init__(self, space, Lam, prank):
        ms = space.ms
        N = ms.norbits
        j2 = ms.j2
        hx = (j2 - 1) // 2
        six = space.sixj
        s2 = _sixj2(space, Lam).t_np
        by = S3._groups_by_channel(space)
        fl = S3._flat2p1(space)
        mask = ms.one_body_mask(*prank)               # Y1(x, a) allowed
        self.bra, self.ket = {}, {}
        chans = space.channels
        posI = {}
        for ch2, d in by.items():
            for c3i, (_, I, n2, _) in d.items():
                arr = -np.ones(N, dtype=np.int64)
                arr[I] = np.arange(len(I))
                posI[(c3i, ch2)] = (arr, n2)

        def col_of(c3i, J, p, q, a):
            """Stacked "2+1" row of |(pq)J, a> in channel c3i (vectorized), with the exchange phase of (pq)."""
            lo, hi = np.minimum(p, q), np.maximum(p, q)
            loc = ms.ket_local[J, lo, hi]
            ch2 = np.where(loc >= 0, ms.pair_channel(J, lo, hi), -1)
            out = -np.ones(len(p), dtype=np.int64)
            for c in np.unique(ch2[ch2 >= 0]):
                key = (c3i, int(c))
                if key not in posI:
                    continue
                arr, n2 = posI[key]
                m = (ch2 == c)
                pa = arr[a[m]]
                ok = pa >= 0
                idx = np.where(m)[0][ok]
                out[idx] = fl.goff[key] + pa[ok] * n2 + loc[m][ok]
            ph = np.where(p > q, -_ph((j2[p] + j2[q]) // 2 - J), 1.0)
            return out, ph

        for cb in chans:
            for ck in chans:
                if not (abs(cb.twoJ - ck.twoJ) <= 2 * Lam <= cb.twoJ + ck.twoJ):
                    continue
                if (cb.parity + ck.parity + prank[2]) % 2 or abs(cb.twoTz - ck.twoTz) != 2 * prank[1]:
                    continue
                t1, t2 = cb.twoJ, ck.twoJ
                i1, i2 = (t1 - 1) // 2, (t2 - 1) // 2
                hat12 = math.sqrt((t1 + 1) * (t2 + 1))
                # ---- bra side: kets of cb, 2+1 states of ck
                rows, cols, coef, vx, va = [], [], [], [], []
                nb = cb.nkets
                if nb:
                    B = np.repeat(np.arange(nb), N)
                    A = np.tile(np.arange(N), nb)
                    I, Jo, K, Jij = cb.p[B], cb.q[B], cb.r[B], cb.Jpq[B]
                    # (k): ((ij)Jij, a)
                    ok = mask[K, A]
                    c, ph = col_of(ck.index, Jij, I, Jo, A)
                    ok &= c >= 0
                    w = -_ph((j2[A] + t1) // 2 + Jij + Lam) * hat12 * s2[hx[K], hx[A], i2, i1, Jij] * ph
                    ok &= w != 0
                    rows.append(B[ok]); cols.append(c[ok]); coef.append(w[ok]); vx.append(K[ok]); va.append(A[ok])
                    for J3 in range(ms.Jmax + 1):
                        # (i): ((kj)J3, a)
                        ok = mask[I, A]
                        c, ph = col_of(ck.index, np.full_like(B, J3), K, Jo, A)
                        ok &= c >= 0
                        w = (-_ph((j2[A] + t1) // 2 + J3 + Lam)
                             * np.sqrt((2 * Jij + 1) * (2 * J3 + 1)) * hat12
                             * s2[hx[I], hx[A], i2, i1, J3] * six.t_np[six.index(hx[I], hx[Jo], Jij, hx[K], i1, J3)] * ph)
                        ok &= w != 0
                        rows.append(B[ok]); cols.append(c[ok]); coef.append(w[ok]); vx.append(I[ok]); va.append(A[ok])
                        # (j): ((ik)J3, a)
                        ok = mask[Jo, A]
                        c, ph = col_of(ck.index, np.full_like(B, J3), I, K, A)
                        ok &= c >= 0
                        w = (_ph((j2[A] + j2[K] + j2[Jo] + t1) // 2 + Jij + Lam)
                             * np.sqrt((2 * Jij + 1) * (2 * J3 + 1)) * hat12
                             * s2[hx[Jo], hx[A], i2, i1, J3] * six.t_np[six.index(hx[Jo], hx[I], Jij, hx[K], i1, J3)] * ph)
                        ok &= w != 0
                        rows.append(B[ok]); cols.append(c[ok]); coef.append(w[ok]); vx.append(Jo[ok]); va.append(A[ok])
                self.bra[(cb.index, ck.index)] = self._pack(rows, cols, coef, vx, va, N, (nb, int(fl.n21[ck.index])))
                # ---- ket side: 2+1 states of cb, kets of ck
                rows, cols, coef, vx, va = [], [], [], [], []
                nk = ck.nkets
                if nk:
                    Kt = np.repeat(np.arange(nk), N)
                    A = np.tile(np.arange(N), nk)
                    L, M, Nn, Jlm = ck.p[Kt], ck.q[Kt], ck.r[Kt], ck.Jpq[Kt]
                    # (n): ((lm)Jlm, a), value Y1(a, n)
                    ok = mask[A, Nn]
                    c, ph = col_of(cb.index, Jlm, L, M, A)
                    ok &= c >= 0
                    w = _ph((j2[Nn] + t1) // 2 + Jlm + Lam) * hat12 * s2[hx[Nn], hx[A], i1, i2, Jlm] * ph
                    ok &= w != 0
                    rows.append(c[ok]); cols.append(Kt[ok]); coef.append(w[ok]); vx.append(Nn[ok]); va.append(A[ok])
                    for J3 in range(ms.Jmax + 1):
                        # (l): ((nm)J3, a), value Y1(a, l)
                        ok = mask[A, L]
                        c, ph = col_of(cb.index, np.full_like(Kt, J3), Nn, M, A)
                        ok &= c >= 0
                        w = (_ph((j2[L] + t1) // 2 + J3 + Lam) * hat12 * np.sqrt((2 * J3 + 1) * (2 * Jlm + 1))
                             * six.t_np[six.index(hx[Nn], hx[M], J3, hx[L], i2, Jlm)] * s2[hx[L], hx[A], i1, i2, J3] * ph)
                        ok &= w != 0
                        rows.append(c[ok]); cols.append(Kt[ok]); coef.append(w[ok]); vx.append(L[ok]); va.append(A[ok])
                        # (m): ((ln)J3, a), value Y1(a, m)
                        ok = mask[A, M]
                        c, ph = col_of(cb.index, np.full_like(Kt, J3), L, Nn, A)
                        ok &= c >= 0
                        w = (_ph((j2[Nn] + t1) // 2 + Jlm + Lam) * hat12 * np.sqrt((2 * J3 + 1) * (2 * Jlm + 1))
                             * six.t_np[six.index(hx[Nn], hx[L], J3, hx[M], i2, Jlm)] * s2[hx[M], hx[A], i1, i2, J3] * ph)
                        ok &= w != 0
                        rows.append(c[ok]); cols.append(Kt[ok]); coef.append(w[ok]); vx.append(M[ok]); va.append(A[ok])
                self.ket[(cb.index, ck.index)] = self._pack(rows, cols, coef, [a for a in va], [x for x in vx], N,
                                                           (int(fl.n21[cb.index]), nk))

    @staticmethod
    def _pack(rows, cols, coef, v1, v2, N, shape):
        cat = (lambda x: np.concatenate(x) if x else np.zeros(0, dtype=np.int64))
        r, c, w, a, b = cat(rows), cat(cols), cat(coef), cat(v1), cat(v2)
        if len(r) == 0:
            return None
        return (torch.stack([config.to_index(r), config.to_index(c)]), config.to_index(a * N + b),
                config.to_device(w.astype(float)), shape)

    @staticmethod
    def matrix(entry, Y1):
        if entry is None:
            return None
        idx, vidx, w, shape = entry
        return torch.sparse_coo_tensor(idx, w * Y1.reshape(-1)[vidx], shape).coalesce()


def _liftT(space, Lam, prank):
    key = ("3bt_lift", Lam, tuple(prank), id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _LiftT(space, Lam, prank)
    return ms.cache[key]


def _add_three_upper(Z3, chb, chk, z, hZ):
    """Z3 += z on the block (chb, chk) as AddToME_pn_ch for iket >= ibra (diagonal blocks, mirrored with hZ) or
    for all elements (off-diagonal blocks, chb < chk)."""
    ib = Z3.layout.index.get((chb, chk))
    if ib is None:
        return
    if chb == chk:
        S3._add_three_lower(Z3, ib, hZ * z.T, hZ)
    else:
        Z3.block(ib).add_(z)


def comm133st(X, Y, Z):
    """Z3 += [X1, Y3] - [Y1, X3] for scalar X and tensor Y (comm133st of imsrg++)."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    Lam = Z.rank_J
    hZ = _sign(Z)
    st = S3._stacked2p1(sp)
    L1 = S3._lifted3(sp)
    lt = _liftT(sp, Lam, (Lam, Y.rank_T, Y.parity)) if X3 is not None else None
    X1t = X.one.T.contiguous()
    for chb, chk in Z3.layout.blocks:
        z = None
        if Y3 is not None:
            y = Y3.get_block(chb, chk)
            Lb, Lk = L1.matrix(chb, X.one), L1.matrix(chk, X1t)
            if Lb is not None:
                z = torch.sparse.mm(Lb, y)
            if Lk is not None:
                t = torch.sparse.mm(Lk, y.T.contiguous()).T
                z = -t if z is None else z - t
        if X3 is not None:
            Cb = _LiftT.matrix(lt.bra.get((chb, chk)), Y.one)
            if Cb is not None and st.R[chk] is not None:
                t = torch.sparse.mm(Cb, torch.sparse.mm(st.R[chk], X3.get_block(chk, chk)))
                z = t if z is None else z + t
            Ck = _LiftT.matrix(lt.ket.get((chb, chk)), Y.one)
            if Ck is not None and st.R[chb] is not None:
                xb = X3.get_block(chb, chb)
                XR = torch.sparse.mm(st.R[chb], xb.T.contiguous()).T                 # X_b R_b^T
                t = torch.sparse.mm(Ck.transpose(0, 1).coalesce(), XR.T.contiguous()).T
                z = t if z is None else z + t
        if z is not None:
            _add_three_upper(Z3, chb, chk, z, hZ)


class _Plan223:
    """Coefficients of comm223st per (three-body block, group (I1 I2) of the bra, group (I4 I5) of the ket):
    the J3 values of each term and c1, c2 [J3, I3, I6, a] (see comm223st), with the row/column offsets of the
    groups in the stacked "2+1" bases."""

    def __init__(self, space, layout, Lam):
        ms = space.ms
        N = ms.norbits
        j2 = ms.j2
        hx = (j2 - 1) // 2
        six = space.sixj
        s3 = _sixj3(space, Lam).t_np
        asym = S3._antisym3(space)
        tpo = S3._two_plus_one(space).groups
        st = S3._stacked2p1(space)
        A = np.arange(N)
        ti, td = config.to_index, config.to_device
        self.blocks = []
        for ib, (chb, chk) in enumerate(layout.blocks):
            t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
            i1, i2 = (t1 - 1) // 2, (t2 - 1) // 2
            hat12 = math.sqrt((t1 + 1) * (t2 + 1))
            items = []
            for g12, o12 in zip(tpo[chb], st.offsets[chb][:-1]):
                ch12, I3s, n12 = g12[0], g12[1], g12[2]
                if (chb, ch12) not in asym.P:
                    continue
                J1p = ms.channels[ch12].J
                for g45, o45 in zip(tpo[chk], st.offsets[chk][:-1]):
                    ch45, I6s, n45 = g45[0], g45[1], g45[2]
                    if (chk, ch45) not in asym.P:
                        continue
                    J2p = ms.channels[ch45].J
                    j3, j6, ja = j2[I3s][:, None, None], j2[I6s][None, :, None], j2[A][None, None, :]
                    J3a, c1s, J3b, c2s = [], [], [], []
                    for J3 in range(ms.Jmax + 1):
                        if abs(J3 - J2p) <= Lam <= J3 + J2p:
                            ok = ((np.abs(j3 - ja) <= 2 * J3) & (2 * J3 <= j3 + ja) & (np.abs(2 * J3 - t1) <= j6)
                                  & (j6 <= 2 * J3 + t1) & (np.abs(2 * J1p - j6) <= ja) & (ja <= 2 * J1p + j6))
                            if ok.any():
                                c1 = (_ph((j6 + t2) // 2 + J3 + Lam) * math.sqrt((2 * J1p + 1) * (2 * J3 + 1)) * hat12
                                      * six.t_np[six.index(hx[I3s][:, None, None], hx[A][None, None, :], J3,
                                                           hx[I6s][None, :, None], i1, J1p)]
                                      * s3[J3, J2p, hx[I6s][None, :, None], i2, i1])
                                c1 = np.where(ok, c1, 0.0)
                                if np.any(c1):
                                    J3a.append(J3)
                                    c1s.append(c1)
                        if abs(J3 - J1p) <= Lam <= J3 + J1p:
                            ok = ((np.abs(j6 - ja) <= 2 * J3) & (2 * J3 <= j6 + ja) & (np.abs(2 * J3 - t2) <= j3)
                                  & (j3 <= 2 * J3 + t2) & (np.abs(2 * J2p - j3) <= ja) & (ja <= 2 * J2p + j3))
                            if ok.any():
                                c2 = (_ph((j3 + t2) // 2 + J1p + Lam) * math.sqrt((2 * J2p + 1) * (2 * J3 + 1)) * hat12
                                      * six.t_np[six.index(hx[I6s][None, :, None], hx[A][None, None, :], J3,
                                                           hx[I3s][:, None, None], i2, J2p)]
                                      * s3[J3, J1p, hx[I3s][:, None, None], i1, i2])
                                c2 = np.where(ok, c2, 0.0)
                                if np.any(c2):
                                    J3b.append(J3)
                                    c2s.append(c2)
                    if not (J3a or J3b):
                        continue
                    items.append((ch12, ch45, int(o12), int(o45), ti(I3s), ti(I6s), n12, n45,
                                  ti(np.array(J3a, dtype=np.int64)), td(np.stack(c1s)) if c1s else None,
                                  ti(np.array(J3b, dtype=np.int64)), td(np.stack(c2s)) if c2s else None))
            if items:
                self.blocks.append((ib, chb, chk, items))


def _plan223(space, layout, Lam):
    key = ("3bt_plan223", id(space), Lam, id(layout))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Plan223(space, layout, Lam)
    return ms.cache[key]


def comm223st(X, Y, Z):
    """Z3 += [X2, Y2]_3b for scalar X and tensor Y (comm223st of imsrg++), in the "2+1" basis:
      W[(I3, (I1 I2)J1'), (I6, (I4 I5)J2')] = sum_a sum_J3 [ c1 X^J1'_{(I1I2),(I6 a)} Y^J3J2'_{(I3 a),(I4I5)}
                                                            - c2 Y^J1'J3_{(I1I2),(I6 a)} X^J2'_{(I3 a),(I4I5)} ],
      c1 = (-1)^(j6+J2+J3+L) hat(J1' J3 J1 J2) {j3 ja J3; j6 J1 J1'} {J3 J2' L; J2 J1 j6},
      c2 = (-1)^(j3+J2+J1'+L) hat(J2' J3 J1 J2) {j6 ja J3; j3 J2 J2'} {J3 J1' L; J1 J2 j3}
    (J1, J2 the three-body J of the bra and ket channels), then Z3 = P_b W P_k^T with P(ij/k) on each side.  The
    two-body matrices X^J_{(12),(x a)}, Y^{J3 J}_{(x a),(45)}, ... are gathered once per channel, the
    coefficients are cached (_Plan223)."""
    from .factorized_tensor import full_from
    from .tables import get_tables
    if X.two_body_norm() * Y.two_body_norm() < 1e-12:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    ms = Z.ms
    Lam = Z.rank_J
    hZ = _sign(Z)
    N = ms.norbits
    tab = get_tables(ms)
    plan = _plan223(sp, Z3.layout, Lam)
    flx, xb = full_from(X)
    fly, yb = full_from(Y)
    At = config.to_index(np.arange(N))
    dev, dt = config.device, config.DTYPE
    nJ = ms.Jmax + 1
    cache = {}

    def pq(ch):
        t = ms.channels[ch]
        return config.to_index(t.p), config.to_index(t.q), t.J, t.nkets

    def XL(ch):          # X^J_{(12),(x a)}  [n12, N, N]
        k = ("XL", ch)
        if k not in cache:
            P, Q, J, _ = pq(ch)
            f, g = flx.gather(tab, J, J, P[:, None, None], Q[:, None, None], At[None, :, None], At[None, None, :])
            cache[k] = g * xb[f]
        return cache[k]

    def XR(ch):          # X^J_{(x a),(45)}  [N, N, n45]
        k = ("XR", ch)
        if k not in cache:
            P, Q, J, _ = pq(ch)
            f, g = flx.gather(tab, J, J, At[:, None, None], At[None, :, None], P[None, None, :], Q[None, None, :])
            cache[k] = g * xb[f]
        return cache[k]

    def YR(ch):          # Y^{J3 J}_{(x a),(45)} for all J3  [nJ, N, N, n45]
        k = ("YR", ch)
        if k not in cache:
            P, Q, J, n = pq(ch)
            out = torch.zeros((nJ, N, N, n), dtype=dt, device=dev)
            for J3 in range(max(0, J - Lam), min(nJ - 1, J + Lam) + 1):
                f, g = fly.gather(tab, J3, J, At[:, None, None], At[None, :, None], P[None, None, :], Q[None, None, :])
                out[J3] = g * yb[f]
            cache[k] = out
        return cache[k]

    def YL(ch):          # Y^{J J3}_{(12),(x a)} for all J3  [nJ, n12, N, N]
        k = ("YL", ch)
        if k not in cache:
            P, Q, J, n = pq(ch)
            out = torch.zeros((nJ, n, N, N), dtype=dt, device=dev)
            for J3 in range(max(0, J - Lam), min(nJ - 1, J + Lam) + 1):
                f, g = fly.gather(tab, J, J3, P[:, None, None], Q[:, None, None], At[None, :, None], At[None, None, :])
                out[J3] = g * yb[f]
            cache[k] = out
        return cache[k]

    st = S3._stacked2p1(sp)
    Pall = S3._antisym3_all(sp).P
    for ib, chb, chk, items in plan.blocks:
        W = torch.zeros((int(st.offsets[chb][-1]), int(st.offsets[chk][-1])), dtype=dt, device=dev)
        for ch12, ch45, o12, o45, I3, I6, n12, n45, J3a, c1, J3b, c2 in items:
            Wb = None
            if c1 is not None:
                T = torch.einsum("jixa,jiaq->ixaq", c1, YR(ch45)[J3a][:, I3])           # [I3, I6, a, p45]
                Wb = torch.einsum("pxa,ixaq->ipxq", XL(ch12)[:, I6], T)
            if c2 is not None:
                T = torch.einsum("jixa,jpxa->ixpa", c2, YL(ch12)[J3b][:, :, I6])         # [I3, I6, p12, a]
                v = torch.einsum("ixpa,iaq->ipxq", T, XR(ch45)[I3])
                Wb = -v if Wb is None else Wb - v
            W[o12:o12 + len(I3) * n12, o45:o45 + len(I6) * n45] += Wb.reshape(len(I3) * n12, len(I6) * n45)
        z = torch.sparse.mm(Pall[chk], torch.sparse.mm(Pall[chb], W).T.contiguous()).T
        if chb == chk:
            S3._add_three_lower(Z3, ib, z, hZ)              # imsrg++ computes iket <= ibra
        else:
            Z3.block(ib).add_(z)


# ----------------------------------------------------------------------------- comm232st

def _occ_abc(ms, ch_ab, C):
    """occ[c, ab] = (n_a n_b nbar_c + nbar_a nbar_b n_c) (1/2 for a == b), |occ| < 1e-6 -> 0, for c in C."""
    n = ms.occ
    t = ms.channels[ch_ab]
    na, nb = n[t.p][None, :], n[t.q][None, :]
    nc = n[C][:, None]
    f = na * nb * (1 - nc) + (1 - na) * (1 - nb) * nc
    f = np.where(np.abs(f) < 1e-6, 0.0, f) * np.where(t.p == t.q, 0.5, 1.0)[None, :]
    return f


class _Plan232:
    """Cached weights of comm232st.  Y3 part: per (Y3 block, group B of the bra, group K of the ket) the
    occupations of the types A, B and their weights w[J, x, y, c]; X3 part: per (three-body channel, groups B, K)
    the types C, D with w[J3 or J4, J, x, y, c] (the sum over t2 done)."""

    def __init__(self, space, layout, Lam):
        ms = space.ms
        N = ms.norbits
        j2 = ms.j2
        hx = (j2 - 1) // 2
        six = space.sixj
        s3 = _sixj3(space, Lam).t_np
        sbig = space.sixj_big
        Jmax = ms.Jmax
        tpo = S3._two_plus_one(space).groups
        Aall = np.arange(N)
        i2all = np.arange((space.twoJ_pph - 1) // 2 + 1)
        ti, td = config.to_index, config.to_device
        self.ycomb, self.xcomb = [], []
        pairs = []
        for chb, chk in layout.blocks:
            pairs.append((chb, chk))
            if chb != chk:
                pairs.append((chk, chb))
        for chb, chk in pairs:
            t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
            i1, i2 = (t1 - 1) // 2, (t2 - 1) // 2
            hat12 = math.sqrt((t1 + 1) * (t2 + 1))
            for gB in tpo[chb]:
                chB, IB = gB[0], gB[1]
                tB = ms.channels[chB]
                for gK in tpo[chk]:
                    chK, IK = gK[0], gK[1]
                    tK = ms.channels[chK]
                    A_ = B_ = None
                    # type A: bra pair ab (chB, spectator y in IB), ket pair kl (chK, spectator c in IK)
                    Jab, J2 = tB.J, tK.J
                    occ = _occ_abc(ms, chB, IK)
                    if np.any(occ != 0):
                        jx, jy, jc = Aall[:, None, None], IB[None, :, None], IK[None, None, :]
                        Js, ws = [], []
                        for J1 in range(abs(J2 - Lam), min(Jmax, J2 + Lam) + 1):
                            w = (math.sqrt((2 * Jab + 1) * (2 * J1 + 1)) * hat12 * _ph((j2[jc] + t2) // 2 + Lam)
                                 * six.t_np[six.index(hx[jy], hx[jx], J1, hx[jc], i1, Jab)]
                                 * s3[J1, J2, hx[jc], i2, i1])
                            if np.any(w != 0):
                                Js.append(J1)
                                ws.append(w)
                        if Js:
                            A_ = (td(occ), Js, td(np.stack(ws)))
                    # type B: bra pair ij (chB, spectator c in IB), ket pair ab (chK, spectator y in IK)
                    J1, Jab = tB.J, tK.J
                    occ = _occ_abc(ms, chK, IB)
                    if np.any(occ != 0):
                        jx, jy, jc = Aall[:, None, None], IK[None, :, None], IB[None, None, :]
                        Js, ws = [], []
                        for J2 in range(abs(J1 - Lam), min(Jmax, J1 + Lam) + 1):
                            w = (math.sqrt((2 * Jab + 1) * (2 * J2 + 1)) * hat12 * _ph((j2[jc] + t2) // 2 + J1 + Lam)
                                 * s3[J1, J2, hx[jc], i2, i1]
                                 * six.t_np[six.index(hx[jy], hx[jx], J2, hx[jc], i2, Jab)])
                            if np.any(w != 0):
                                Js.append(J2)
                                ws.append(w)
                        if Js:
                            B_ = (td(occ), Js, td(np.stack(ws)))
                    if A_ or B_:
                        self.ycomb.append((chb, chk, chB, chK, ti(IB), ti(IK), A_, B_))
        for c3 in space.channels:
            t1 = c3.twoJ
            i1 = (t1 - 1) // 2
            for gB in tpo[c3.index]:
                chB, IB = gB[0], gB[1]
                tB = ms.channels[chB]
                for gK in tpo[c3.index]:
                    chK, IK = gK[0], gK[1]
                    tK = ms.channels[chK]
                    C_ = D_ = None
                    # type C: bra pair ab (chB, spectator y), ket pair kl (chK, spectator c)
                    Jab, J2 = tB.J, tK.J
                    occ = _occ_abc(ms, chB, IK)
                    if np.any(occ != 0):
                        jx, jy, jc = Aall[:, None, None], IB[None, :, None], IK[None, None, :]
                        J3s = list(range(abs(Jab - Lam), min(Jmax, Jab + Lam) + 1))
                        J1s = list(range(abs(J2 - Lam), min(Jmax, J2 + Lam) + 1))
                        # sum over t2 = 2 i2 + 1 as an einsum over the last axis
                        xx, yy, cc_ = Aall[:, None, None, None], IB[None, :, None, None], IK[None, None, :, None]
                        i2v = i2all[None, None, None, :]
                        P3 = np.stack([s3[Jab, J3, hx[cc_], hx[xx], i2v][:, 0] for J3 in J3s])       # [J3, x, c, i2]
                        Sb = sbig.t_np[sbig.index(hx[cc_], i1, J2, hx[yy], i2v, Jab)][0] * (2 * i2all + 2)  # [y, c, i2]
                        P1 = np.stack([s3[J1, J2, hx[yy], i2v, hx[xx]][:, :, 0] for J1 in J1s])      # [J1, x, y, i2]
                        w = np.einsum("jxci,yci,Jxyi->jJxyc", P3, Sb, P1)
                        w *= ((t1 + 1) * _ph((j2[jy] + j2[jc]) // 2))[None, None]
                        w *= np.array([[math.sqrt((2 * J3 + 1) * (2 * J1 + 1)) * _ph(J3) for J1 in J1s]
                                       for J3 in J3s])[:, :, None, None, None]
                        if np.any(w != 0):
                            C_ = (td(occ), J3s, J1s, td(w))
                    # type D: bra pair ij (chB, spectator c), ket pair ab (chK, spectator y)
                    J1, Jab = tB.J, tK.J
                    occ = _occ_abc(ms, chK, IB)
                    if np.any(occ != 0):
                        jx, jy, jc = Aall[:, None, None], IK[None, :, None], IB[None, None, :]
                        J4s = list(range(abs(Jab - Lam), min(Jmax, Jab + Lam) + 1))
                        J2s = list(range(abs(J1 - Lam), min(Jmax, J1 + Lam) + 1))
                        xx, yy, cc_ = Aall[:, None, None, None], IK[None, :, None, None], IB[None, None, :, None]
                        i2v = i2all[None, None, None, :]
                        P4 = np.stack([s3[Jab, J4, hx[cc_], hx[xx], i2v][:, 0] for J4 in J4s])       # [J4, x, c, i2]
                        Sb = sbig.t_np[sbig.index(hx[cc_], i1, J1, hx[yy], i2v, Jab)][0] * (2 * i2all + 2)  # [y, c, i2]
                        P2 = np.stack([s3[J2, J1, hx[yy], i2v, hx[xx]][:, :, 0] for J2 in J2s])      # [J2, x, y, i2]
                        w = np.einsum("jxci,yci,Jxyi->jJxyc", P4, Sb, P2)
                        w *= ((t1 + 1) * _ph((j2[jy] + j2[jc]) // 2 + J1 + Jab))[None, None]
                        w *= np.array([[math.sqrt((2 * J2 + 1) * (2 * J4 + 1)) for J2 in J2s]
                                       for J4 in J4s])[:, :, None, None, None]
                        if np.any(w != 0):
                            D_ = (td(occ), J4s, J2s, td(w))
                    if C_ or D_:
                        self.xcomb.append((c3.index, chB, chK, ti(IB), ti(IK), C_, D_))


def _plan232(space, layout, Lam):
    key = ("3bt_plan232", id(space), Lam, id(layout))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _Plan232(space, layout, Lam)
    return ms.occ_cache[key]


def comm232st(X, Y, Z):
    """Z_{(ij)J1,(kl)J2} += [X2, Y3]_2b - [Y2, X3]_2b (three lines between the operators) for scalar X and tensor Y,
    the eight terms of imsrg++ (comm232st), written with four intermediates (c, (ab)Jab summed with
    occ = n_a n_b nbar_c + nbar_a nbar_b n_c):
      FA(x; y, kl, J1) = sum hat(Jab J1 t1 t2) (-1)^(jc+t2+L) {jy jx J1; jc t1 Jab} {L J1 J2; jc t2 t1}
                         X_{(cx),(ab)} Y^(t1,t2)_{(ab) y,(kl) c}
      FB(x; y, ij, J2) = sum hat(Jab J2 t1 t2) (-1)^(jc+t2+J1+L) {L J1 J2; jc t2 t1} {jy jx J2; jc t2 Jab}
                         X_{(ab),(cx)} Y^(t1,t2)_{(ij) c,(ab) y}
      FC(x; y, kl, J1) = sum_t2 (t1+1)(t2+1) hat(J3 J1) (-1)^(jy+jc+J3) {L Jab J3; jc jx t2} {jc t1 J2; jy t2 Jab}
                         {J1 L J2; t2 jy jx} Y^J3Jab_{(cx),(ab)} X^t1_{(ab) y,(kl) c}
      FD(x; y, ij, J2) = sum_t2 (t1+1)(t2+1) hat(J2 J4) (-1)^(jy+jc+J1+Jab) {jc t1 J1; jy t2 Jab} {L Jab J4; jc jx t2}
                         {J2 J1 L; t2 jx jy} Y^JabJ4_{(ab),(cx)} X^t1_{(ij) c,(ab) y}
    Z = -[-(-1)^J1 FA(j;i) + (-1)^(ji+jj) FA(i;j) - (-1)^J1 FC(j;i) - (-1)^(ji-jj) FC(i;j)
          + FB(l;k) - (-1)^(jk+jl+J2) FB(k;l) + FD(l;k) + (-1)^(jk-jl+J2) FD(k;l)] / sqrt((1+d_ij)(1+d_kl))."""
    from .factorized_tensor import full_from
    from .tables import get_tables
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    ms = Z.ms
    Lam = Z.rank_J
    N = ms.norbits
    tab = get_tables(ms)
    j2 = ms.j2
    sp = (Y3 if Y3 is not None else X3).space
    by = S3._groups_by_channel(sp)
    plan = _plan232(sp, Z.layout if Y3 is None else Y3.layout, Lam)
    Fs = {"A": {}, "B": {}, "C": {}, "D": {}}
    At = config.to_index(np.arange(N))
    dev, dt = config.device, config.DTYPE
    cache = {}

    def F(kind, ch, J, n):
        d = Fs[kind]
        if (ch, J) not in d:
            d[(ch, J)] = torch.zeros((N, N, n), dtype=dt, device=dev)
        return d[(ch, J)]

    def pq(ch):
        t = ms.channels[ch]
        return config.to_index(t.p), config.to_index(t.q), t.J, t.nkets

    if Y3 is not None and plan.ycomb:
        flx, xb = full_from(X)

        def XA(ch):          # X^Jab_{(c x),(ab)}  [N, N, nab]
            k = ("XA", ch)
            if k not in cache:
                P, Q, J, _ = pq(ch)
                f, g = flx.gather(tab, J, J, At[:, None, None], At[None, :, None], P[None, None, :], Q[None, None, :])
                cache[k] = g * xb[f]
            return cache[k]

        def XB(ch):          # X^Jab_{(ab),(c x)}  [nab, N, N]
            k = ("XB", ch)
            if k not in cache:
                P, Q, J, _ = pq(ch)
                f, g = flx.gather(tab, J, J, P[:, None, None], Q[:, None, None], At[None, :, None], At[None, None, :])
                cache[k] = g * xb[f]
            return cache[k]

        RY = {}
        for chb, chk, chB, chK, IB, IK, A_, B_ in plan.ycomb:
            gB, gK = by[chB][chb], by[chK][chk]
            key = (chb, chk, chB)
            if key not in RY:
                RY.clear()
                RY[key] = torch.sparse.mm(gB[3], tblock(Y3, chb, chk))
            nB, nK = gB[2], gK[2]
            M = torch.sparse.mm(gK[3], RY[key].T.contiguous()).T.reshape(len(IB), nB, len(IK), nK)
            if A_ is not None:
                occ, Js, w = A_
                U = torch.einsum("cxa,yack->xyck", XA(chB)[IK] * occ[:, None, :], M)
                V = torch.einsum("jxyc,xyck->jxyk", w, U)
                for a, J1 in enumerate(Js):
                    F("A", chK, J1, nK).index_add_(1, IB, V[a])
            if B_ is not None:
                occ, Js, w = B_
                U = torch.einsum("cax,ciya->xyci", XB(chK)[:, IB].permute(1, 0, 2) * occ[:, :, None], M)
                V = torch.einsum("jxyc,xyci->jxyi", w, U)
                for a, J2 in enumerate(Js):
                    F("B", chB, J2, nB).index_add_(1, IK, V[a])
        del RY
    if X3 is not None and plan.xcomb:
        fly, yb = full_from(Y)

        def YC(ch, J3s):     # Y^{J3 Jab}_{(c x),(ab)}  [nJ3, N, N, nab]
            k = ("YC", ch)
            if k not in cache:
                P, Q, J, _ = pq(ch)
                parts = []
                for J3 in J3s:
                    f, g = fly.gather(tab, J3, J, At[:, None, None], At[None, :, None], P[None, None, :], Q[None, None, :])
                    parts.append(g * yb[f])
                cache[k] = torch.stack(parts)
            return cache[k]

        def YD(ch, J4s):     # Y^{Jab J4}_{(ab),(c x)}  [nJ4, nab, N, N]
            k = ("YD", ch)
            if k not in cache:
                P, Q, J, _ = pq(ch)
                parts = []
                for J4 in J4s:
                    f, g = fly.gather(tab, J, J4, P[:, None, None], Q[:, None, None], At[None, :, None], At[None, None, :])
                    parts.append(g * yb[f])
                cache[k] = torch.stack(parts)
            return cache[k]

        RX = {}
        for c3, chB, chK, IB, IK, C_, D_ in plan.xcomb:
            gB, gK = by[chB][c3], by[chK][c3]
            key = (c3, chB)
            if key not in RX:
                RX.clear()
                RX[key] = torch.sparse.mm(gB[3], X3.get_block(c3, c3))
            nB, nK = gB[2], gK[2]
            M = torch.sparse.mm(gK[3], RX[key].T.contiguous()).T.reshape(len(IB), nB, len(IK), nK)
            if C_ is not None:
                occ, J3s, J1s, w = C_
                Yo = YC(chB, J3s)[:, IK] * occ[None, :, None, :]                          # [J3, c, x, ab]
                U = torch.einsum("jcxa,yack->jxyck", Yo, M)
                V = torch.einsum("jJxyc,jxyck->Jxyk", w, U)
                for a, J1 in enumerate(J1s):
                    F("C", chK, J1, nK).index_add_(1, IB, V[a])
            if D_ is not None:
                occ, J4s, J2s, w = D_
                Yo = YD(chK, J4s)[:, :, IB].permute(0, 2, 1, 3) * occ[None, :, :, None]     # [J4, c, ab, x]
                U = torch.einsum("jcax,ciya->jxyci", Yo, M)
                V = torch.einsum("jJxyc,jxyci->Jxyi", w, U)
                for a, J2 in enumerate(J2s):
                    F("D", chB, J2, nB).index_add_(1, IK, V[a])
        del RX
    # assembly
    hZ = _sign(Z)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        tb, tk = ms.channels[chb], ms.channels[chk]
        J1, J2 = tb.J, tk.J
        I, Jo = config.to_index(tb.p), config.to_index(tb.q)
        K, L = config.to_index(tk.p), config.to_index(tk.q)
        S = torch.zeros((tb.nkets, tk.nkets), dtype=config.DTYPE, device=config.device)
        phij = config.to_device(_ph((j2[tb.p] + j2[tb.q]) // 2))[:, None]
        mij = config.to_device(_ph((j2[tb.p] - j2[tb.q]) // 2))[:, None]
        phkl = config.to_device(_ph((j2[tk.p] + j2[tk.q]) // 2 + J2))[None, :]
        mkl = config.to_device(_ph((j2[tk.p] - j2[tk.q]) // 2 + J2))[None, :]
        kcol = torch.arange(tk.nkets, device=config.device)
        bcol = torch.arange(tb.nkets, device=config.device)
        FA, FC = Fs["A"].get((chk, J1)), Fs["C"].get((chk, J1))
        if FA is not None:
            S += -_ph(J1) * FA[Jo[:, None], I[:, None], kcol[None, :]] + phij * FA[I[:, None], Jo[:, None], kcol[None, :]]
        if FC is not None:
            S += -_ph(J1) * FC[Jo[:, None], I[:, None], kcol[None, :]] - mij * FC[I[:, None], Jo[:, None], kcol[None, :]]
        FB, FD = Fs["B"].get((chb, J2)), Fs["D"].get((chb, J2))
        if FB is not None:
            S += FB[L[None, :], K[None, :], bcol[:, None]] - phkl * FB[K[None, :], L[None, :], bcol[:, None]]
        if FD is not None:
            S += FD[L[None, :], K[None, :], bcol[:, None]] + mkl * FD[K[None, :], L[None, :], bcol[:, None]]
        nb_ = config.to_device(1.0 / np.sqrt(np.where(tb.p == tb.q, 2.0, 1.0)))
        nk_ = config.to_device(1.0 / np.sqrt(np.where(tk.p == tk.q, 2.0, 1.0)))
        z = -S * nb_[:, None] * nk_[None, :]
        if chb == chk:
            Z.two.block(ib).add_(torch.triu(z) + hZ * torch.triu(z, diagonal=1).T)
        else:
            Z.two.block(ib).add_(z)


def comm333_ppp_hhhst(X, Y, Z):
    """Z3 += X3 (n n n + nbar nbar nbar) s/6 Y3 - Y3 (...) X3 for scalar X3 and tensor Y3 (three-body ladder)."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    occ = S3._channel_occ(sp)
    hZ = _sign(Z)
    for ib, (chb, chk) in enumerate(Z3.layout.blocks):
        y = Y3.get_block(chb, chk)
        fb = (occ.O[chb] + occ.U[chb]) * occ.S[chb] / 6.0
        fk = (occ.O[chk] + occ.U[chk]) * occ.S[chk] / 6.0
        z = X3.get_block(chb, chb) @ (fb[:, None] * y) - y @ (fk[:, None] * X3.get_block(chk, chk))
        if chb == chk:
            S3._add_three_lower(Z3, ib, z, hZ)              # imsrg++ computes iket <= ibra
        else:
            Z3.block(ib).add_(z)


# imsrg++'s comm233_pp_hhst tests Triangle(twoj1, 2*Lambda, twoj1) (instead of twoj2) before the ket-side Y2 X3
# term, which drops that term when the bra channel has twoJ < Lambda.  True reproduces this (tests against the
# bindings); the default is the correct expression.
cpp_compat_233pp = False


def comm233_pp_hhst(X, Y, Z):
    """Z3 += [X2, Y3]_pp/hh - [Y2, X3]_pp/hh for scalar X and tensor Y (comm233_pp_hhst):
      X2 parts: the lifted pp/hh two-body operator of imsrg3.comm233_pp_hhss on the bra side, and on the ket side
                through the hermiticity of X;
      Y2 parts: Z_bk -= 1/2 sum P(J4) sym occ (-1)^(j3+J2+J4+L) hat(J1 J2) {J3 L J4; J1 j3 J2}
                         Y^J4J3_{(I1I2),(ab)} X^J2_{(ab)J3 I3, lmn}            (bra kets expanded with P(ij/k))
                Z_bk += 1/2 sum P(J4) sym occ (-1)^(j3+J2+J3+L) hat(J1 J2) {J3 L J4; J2 j3 J1}
                         X^J1_{ijk,(ab)J3 I3} Y^J3J4_{(ab),(I4I5)}            (ket kets expanded),
      sym = 2 (1 for a == b), occ = 1 - n_a - n_b."""
    from .factorized_tensor import full_from
    from .tables import get_tables
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    ms = Z.ms
    Lam = Z.rank_J
    hZ = _sign(Z)
    hX = _sign(X)
    out = {}

    def add(chb, chk, z):
        k = (chb, chk)
        out[k] = out[k] + z if k in out else z

    if Y3 is not None:
        L = S3._lifted2pp(sp, X.layout)
        for chb, chk in Z3.layout.blocks:
            y = Y3.get_block(chb, chk)
            Lb, Lk = L.matrix(chb, X.two.data), L.matrix(chk, X.two.data)
            z = None
            if Lb is not None:
                z = torch.sparse.mm(Lb, y)
            if Lk is not None:
                t = hX * torch.sparse.mm(Lk, y.T.contiguous()).T
                z = -t if z is None else z - t
            if z is not None:
                add(chb, chk, z)
    if X3 is not None:
        tab = get_tables(ms)
        by = S3._groups_by_channel(sp)
        asym = S3._antisym3(sp)
        fly, yb = full_from(Y)
        s3 = _sixj3(sp, Lam).t_np
        n = ms.occ
        j2 = ms.j2
        hx = (j2 - 1) // 2
        RX = {}
        for chb, chk in Z3.layout.blocks:
            c3b, c3k = sp.channels[chb], sp.channels[chk]
            t1, t2 = c3b.twoJ, c3k.twoJ
            i1, i2 = (t1 - 1) // 2, (t2 - 1) // 2
            hat12 = math.sqrt((t1 + 1) * (t2 + 1))
            gb = {ch2: d[chb] for ch2, d in by.items() if chb in d}
            gk = {ch2: d[chk] for ch2, d in by.items() if chk in d}
            # bra side: P_b (I3, p12 in gb) -> (I3, ab in gk) -> R_k X_k
            if chk not in RX:
                RX[chk] = torch.sparse.mm(S3._stacked2p1(sp).R[chk], X3.get_block(chk, chk)) \
                    if S3._stacked2p1(sp).R[chk] is not None else None
            for ch12, (_, I12, n12, _) in gb.items():
                if (chb, ch12) not in asym.P:
                    continue
                t12 = ms.channels[ch12]
                J4 = t12.J
                for chab, (_, Iab, nab, Rab) in gk.items():
                    tab_ = ms.channels[chab]
                    J3 = tab_.J
                    if not (abs(J3 - J4) <= Lam <= J3 + J4):
                        continue
                    I3c = np.intersect1d(I12, Iab)
                    if len(I3c) == 0:
                        continue
                    na, nb = n[tab_.p], n[tab_.q]
                    oc = 1 - na - nb
                    oc = np.where(np.abs(oc) < 1e-7, 0.0, oc) * np.where(tab_.p == tab_.q, 1.0, 2.0)   # sym; gather unnormalizes
                    if not np.any(oc != 0):
                        continue
                    f, g = fly.gather(tab, J4, J3, config.to_index(t12.p)[:, None], config.to_index(t12.q)[:, None],
                                      config.to_index(tab_.p)[None, :], config.to_index(tab_.q)[None, :])
                    Yw = g * yb[f] * config.to_device(oc)[None, :]                          # [p12, ab]
                    w = (-0.5 * _ph((j2[I3c] + t2) // 2 + J4 + Lam) * hat12 * s3[J3, J4, hx[I3c], i1, i2])  # per I3
                    pos12 = {o: k for k, o in enumerate(I12)}
                    posab = {o: k for k, o in enumerate(Iab)}
                    rows = np.array([posab[o] for o in I3c])
                    T = RX[chk][fl_rows(sp, chk, chab, rows, nab)].reshape(len(I3c), nab, -1)   # [I3, ab, n3k]
                    U = torch.einsum("pa,ian->ipn", Yw, T) * config.to_device(w)[:, None, None]   # [I3, p12, n3k]
                    full = torch.zeros((len(I12), n12, U.shape[-1]), dtype=config.DTYPE, device=config.device)
                    full[config.to_index(np.array([pos12[o] for o in I3c]))] = U
                    add(chb, chk, torch.sparse.mm(asym.P[(chb, ch12)], full.reshape(len(I12) * n12, -1)))
            # ket side: X_b R_b^T (I3, ab in gb) -> (I3, p45 in gk) -> P_k^T
            xbR = torch.sparse.mm(S3._stacked2p1(sp).R[chb], X3.get_block(chb, chb).T.contiguous()).T \
                if S3._stacked2p1(sp).R[chb] is not None else None
            if xbR is None:
                continue
            if cpp_compat_233pp and abs(t1 - 2 * Lam) > t1:
                continue
            for ch45, (_, I45, n45, _) in gk.items():
                if (chk, ch45) not in asym.P:
                    continue
                t45 = ms.channels[ch45]
                J4 = t45.J
                for chab, (_, Iab, nab, _) in gb.items():
                    tab_ = ms.channels[chab]
                    J3 = tab_.J
                    if not (abs(J3 - J4) <= Lam <= J3 + J4):
                        continue
                    I3c = np.intersect1d(I45, Iab)
                    if len(I3c) == 0:
                        continue
                    na, nb = n[tab_.p], n[tab_.q]
                    oc = 1 - na - nb
                    oc = np.where(np.abs(oc) < 1e-7, 0.0, oc) * np.where(tab_.p == tab_.q, 1.0, 2.0)   # sym; gather unnormalizes
                    if not np.any(oc != 0):
                        continue
                    f, g = fly.gather(tab, J3, J4, config.to_index(tab_.p)[:, None], config.to_index(tab_.q)[:, None],
                                      config.to_index(t45.p)[None, :], config.to_index(t45.q)[None, :])
                    Yw = g * yb[f] * config.to_device(oc)[:, None]                          # [ab, p45]
                    w = 0.5 * _ph((j2[I3c] + t2) // 2 + J3 + Lam) * hat12 * s3[J3, J4, hx[I3c], i2, i1]
                    pos45 = {o: k for k, o in enumerate(I45)}
                    posab = {o: k for k, o in enumerate(Iab)}
                    rows = np.array([posab[o] for o in I3c])
                    T = xbR[:, fl_rows(sp, chb, chab, rows, nab)].reshape(-1, len(I3c), nab)  # [n3b, I3, ab]
                    U = torch.einsum("nia,ap->nip", T, Yw) * config.to_device(w)[None, :, None]  # [n3b, I3, p45]
                    full = torch.zeros((U.shape[0], len(I45), n45), dtype=config.DTYPE, device=config.device)
                    full[:, config.to_index(np.array([pos45[o] for o in I3c]))] = U
                    Pk = asym.P[(chk, ch45)]
                    add(chb, chk, torch.sparse.mm(Pk, full.reshape(U.shape[0], -1).T.contiguous()).T)
    for (chb, chk), z in out.items():
        ib = Z3.layout.index[(chb, chk)]
        if chb == chk:
            S3._add_three_lower(Z3, ib, z, hZ)              # imsrg++ computes iket <= ibra
        else:
            Z3.block(ib).add_(z)


def fl_rows(sp, c3i, ch2, pos, n2):
    """Stacked "2+1" rows (positions pos of the spectators in the group, all kets of ch2) of channel c3i."""
    fl = S3._flat2p1(sp)
    return config.to_index(fl.rows(c3i, ch2, pos, n2).reshape(-1))


def comm332_ppph_hhhpst(X, Y, Z):
    """Z_{(ij)J1,(kl)J2} += sum_{t1 t2} (-1)^(jd+t2+J1+L) hat(t1 t2) {J1 J2 L; t2 t1 jd}
          sum_{d, abc} s_abc/6 (nbar_abc n_d - n_abc nbar_d)
          [X^t1_{(ij)J1 d, abc} Y^(t1,t2)_{abc,(kl)J2 d} - Y^(t1,t2)_{(ij) d, abc} X^t2_{abc,(kl) d}] / sqrt((1+d_ij)(1+d_kl))."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    ms = Z.ms
    Lam = Z.rank_J
    sp = Y3.space
    n = ms.occ
    occ = S3._channel_occ(sp)
    by = S3._groups_by_channel(sp)
    s3 = _sixj3(sp, Lam).t_np
    j2 = ms.j2
    hx = (j2 - 1) // 2
    zblocks = set(Z.layout.blocks)
    D = {}
    RX = {}

    def rx(c3i, ch2):
        k = (c3i, ch2)
        if k not in RX:
            R = by[ch2][c3i][3]
            RX[k] = torch.sparse.mm(R, X3.get_block(c3i, c3i))
        return RX[k]

    RXt = {}

    def rxt(c3i, ch2):
        k = (c3i, ch2)
        if k not in RXt:
            R = by[ch2][c3i][3]
            RXt[k] = torch.sparse.mm(R, X3.get_block(c3i, c3i).T.contiguous())
        return RXt[k]

    def fmat(c3i, I):
        nd = config.to_device(n[I])[:, None]
        f = occ.U[c3i][None, :] * nd - occ.O[c3i][None, :] * (1 - nd)
        return torch.where(torch.abs(f) < 1e-7, 0.0, f) * occ.S[c3i][None, :] / 6.0

    for chb, chk in _all_pairs(Y3):
        y = tblock(Y3, chb, chk)
        t1, t2 = sp.channels[chb].twoJ, sp.channels[chk].twoJ
        i1, i2 = (t1 - 1) // 2, (t2 - 1) // 2
        hat12 = math.sqrt((t1 + 1) * (t2 + 1))
        gb = [(ch2, d[chb]) for ch2, d in by.items() if chb in d]
        gk = [(ch2, d[chk]) for ch2, d in by.items() if chk in d]
        for chij, (_, Ib, nij, Rb) in gb:
            J1 = ms.channels[chij].J
            RYb = None
            for chkl, (_, Ik, nkl, Rk) in gk:
                if (chij, chkl) not in zblocks:
                    continue
                J2 = ms.channels[chkl].J
                Ic, pb, pk = np.intersect1d(Ib, Ik, return_indices=True)
                if len(Ic) == 0:
                    continue
                w = _ph((j2[Ic] + t2) // 2 + J1 + Lam) * hat12 * s3[J1, J2, hx[Ic], i2, i1]
                if not np.any(w != 0):
                    continue
                tb_, tk_ = config.to_index(pb), config.to_index(pk)
                AXb = rx(chb, chij).view(len(Ib), nij, -1)[tb_]                         # [d, ij, abc_b]
                YRk = torch.sparse.mm(Rk, y.T.contiguous()).view(len(Ik), nkl, -1)[tk_]  # [d, kl, abc_b]
                z = torch.einsum("dia,da,dka->dik", AXb, fmat(chb, Ic), YRk)
                if RYb is None:
                    RYb = torch.sparse.mm(Rb, y).view(len(Ib), nij, -1)
                AXk = rxt(chk, chkl).view(len(Ik), nkl, -1)[tk_]                        # [d, kl, abc_k]: <abc|X|(kl) d>
                z = z - torch.einsum("dia,da,dka->dik", RYb[tb_], fmat(chk, Ic), AXk)
                v = torch.einsum("d,dik->ik", config.to_device(w), z)
                key = (chij, chkl)
                D[key] = D[key] + v if key in D else v
    for (chb, chk), d in D.items():
        tb, tk = ms.channels[chb], ms.channels[chk]
        nb_ = config.to_device(1.0 / np.sqrt(np.where(tb.p == tb.q, 2.0, 1.0)))
        nk_ = config.to_device(1.0 / np.sqrt(np.where(tk.p == tk.q, 2.0, 1.0)))
        D[(chb, chk)] = d * nb_[:, None] * nk_[None, :]
    _add_two_body_upper(Z, D)


def _ninej_array(a, b, c, d, e, f, g, h, i):
    """Vectorized 9j {a b c; d e f; g h i} for doubled integer arrays (sum over x of three 6j symbols)."""
    a, b, c, d, e, f, g, h, i = np.broadcast_arrays(*(np.asarray(x, dtype=np.int64) for x in (a, b, c, d, e, f, g, h, i)))
    out = np.zeros(a.shape)
    if a.size == 0:
        return out
    xmin = int(np.min(np.maximum.reduce([np.abs(a - i), np.abs(b - f), np.abs(d - h)])))
    xmax = int(np.max(np.minimum.reduce([a + i, b + f, d + h])))
    lo = np.maximum.reduce([np.abs(a - i), np.abs(b - f), np.abs(d - h)])
    hi = np.minimum.reduce([a + i, b + f, d + h])
    for x in range(xmin, xmax + 1):
        sel = np.flatnonzero((lo <= x) & (x <= hi) & ((a + i + x) % 2 == 0))
        if len(sel) == 0:
            continue
        A, B, C, D, E, F, G, H, I = (v.reshape(-1)[sel] for v in (a, b, c, d, e, f, g, h, i))
        xs = np.full_like(A, x)
        t = sixj_array(A, D, G, H, I, xs)
        nz = np.flatnonzero(t)
        if len(nz) == 0:
            continue
        t = t[nz] * sixj_array(B[nz], E[nz], H[nz], D[nz], xs[nz], F[nz]) \
            * sixj_array(C[nz], F[nz], I[nz], xs[nz], A[nz], B[nz])
        out.reshape(-1)[sel[nz]] += (-1.0) ** x * (x + 1) * t
    return out


class _CompositeSpace:
    """Composite "particle-hole" states (C Ā) of comm332_pphhst: A a ket of the two-body channel chA (the bra pair
    of X3), C a ket of chC (its ket pair), coupled to K; only the pairs with a nonzero pp-hh occupation
      w occ = (n_a n_b nbar_c nbar_d - nbar_a nbar_b n_c n_d) (1/2 for a == b) (1/2 for c == d).
    blocks[(chA, chC)] = (Ar, Cs, {cc channel r: column offset}); occ[r] the weights of the columns of r."""

    def __init__(self, space):
        ms = space.ms
        n = ms.occ
        by = S3._groups_by_channel(space)
        chans = sorted(by)
        self.ncols = {}
        occ_parts = {}
        self.blocks = {}
        for chA in chans:
            tA = ms.channels[chA]
            for chC in chans:
                tC = ms.channels[chC]
                na, nb, nc, nd = n[tA.p], n[tA.q], n[tC.p], n[tC.q]
                occ = (na * nb)[:, None] * ((1 - nc) * (1 - nd))[None, :] \
                    - ((1 - na) * (1 - nb))[:, None] * (nc * nd)[None, :]
                occ = np.where(np.abs(occ) < 1e-6, 0.0, occ)
                occ = occ * np.where(tA.p == tA.q, 0.5, 1.0)[:, None] * np.where(tC.p == tC.q, 0.5, 1.0)[None, :]
                rok, cok = np.any(occ != 0, axis=1), np.any(occ != 0, axis=0)
                if not rok.any():
                    continue
                Ar, Cs = np.flatnonzero(rok), np.flatnonzero(cok)
                occ = occ[Ar][:, Cs].reshape(-1)
                par = (tA.parity + tC.parity) % 2
                Tz = abs(tC.Tz - tA.Tz)
                if Tz > 1:
                    continue
                cols = {}
                for K in range(abs(tA.J - tC.J), min(tA.J + tC.J, ms.Jmax) + 1):
                    r = 6 * K + 2 * (Tz + 1) + par
                    if r >= len(ms.cc_channels) or ms.cc_channels[r].nkets == 0:
                        continue
                    cols[r] = self.ncols.get(r, 0)
                    self.ncols[r] = cols[r] + len(Ar) * len(Cs)
                    occ_parts.setdefault(r, []).append(occ)
                if cols:
                    self.blocks[(chA, chC)] = (Ar, Cs, cols)
        self.occ = {r: config.to_device(np.concatenate(v)) for r, v in occ_parts.items()}


def _composite_space(space):
    key = ("3bt_composite", id(space))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _CompositeSpace(space)
    return ms.occ_cache[key]


class _NineJ332:
    """{JC jj t2; JA jl t3; K K' Lam} of comm332_pphhst and comm233_phst: get(JC, JA, t2, t3, K, K') is an array
    [il, ij] over the one-body j (None if all vanish); integer JC, JA, K' <= Jmax, K <= Jmax + Lam (a composite
    coupling), doubled t2, t3 <= twoJ_pph."""

    def __init__(self, space, Lam):
        ms = space.ms
        nj = (ms.one_body_jmax + 1) // 2
        jv = 2 * np.arange(nj) + 1
        tmax = space.twoJ_pph
        keys, cols = [], []
        jj, jl, t2, t3 = np.meshgrid(jv, jv, np.arange(1, tmax + 1, 2), np.arange(1, tmax + 1, 2), indexing="ij")
        tri = lambda a, b, c: (np.abs(a - b) <= c) & (c <= a + b)
        base = tri(t2, t3, 2 * Lam)
        for JC in range(ms.Jmax + 1):
            mC = base & tri(2 * JC, jj, t2)
            for JA in range(ms.Jmax + 1):
                mA = mC & tri(2 * JA, jl, t3)
                if not mA.any():
                    continue
                for K in range(abs(JC - JA), min(JC + JA, ms.Jmax + Lam) + 1):
                    for Kp in range(abs(K - Lam), min(K + Lam, ms.Jmax) + 1):
                        m = mA & tri(jj, jl, 2 * Kp)
                        if m.any():
                            keys.append((JC, JA, K, Kp, np.flatnonzero(m.reshape(-1))))
        self.table = {}
        if not keys:
            return
        n_ = [len(k[4]) for k in keys]
        flat = np.concatenate([k[4] for k in keys])
        rep = lambda v: np.repeat(np.array(v), n_)
        JC, JA, K, Kp = (rep([k[i] for k in keys]) for i in range(4))
        a_jj, a_jl, a_t2, a_t3 = (x.reshape(-1)[flat] for x in (jj, jl, t2, t3))
        val = _ninej_array(2 * JC, a_jj, a_t2, 2 * JA, a_jl, a_t3, 2 * K, 2 * Kp, np.full_like(JC, 2 * Lam))
        start = 0
        for (jc, ja, k, kp, _), cnt in zip(keys, n_):
            v = val[start:start + cnt]
            sl = slice(start, start + cnt)
            start += cnt
            if not np.any(np.abs(v) > 1e-14):
                continue
            ii_j, ii_l = (a_jj[sl] - 1) // 2, (a_jl[sl] - 1) // 2
            for tt2, tt3 in set(zip(a_t2[sl].tolist(), a_t3[sl].tolist())):
                sel = (a_t2[sl] == tt2) & (a_t3[sl] == tt3)
                arr = np.zeros((nj, nj))
                arr[ii_l[sel], ii_j[sel]] = v[sel]
                if np.any(arr):
                    self.table[(jc, ja, tt2, tt3, k, kp)] = arr

    def get(self, JC, JA, t2, t3, K, Kp):
        return self.table.get((JC, JA, t2, t3, K, Kp))


def _ninej_332(space, Lam):
    key = ("3bt_ninej332", Lam, id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _NineJ332(space, Lam)
    return ms.cache[key]


def comm332_pphhst(X, Y, Z):
    """Z_{(ij)J1,(kl)J2} += the pp-hh part of [X3, Y3]_2b for scalar X and tensor Y (comm332_pphhst):
      Z = Antisym_ij,kl T1,  T1(ij;kl) = sum_{AC} w occ X3(A i; C k) Y3(C j; A l)  (A = (ab), C = (cd)),
    as a cross-coupled product with the pairs A, C treated as particles: X'_{(i A),(C k)} and Y'_{(C j),(l A)}
    are Pandya transformed (factorized_tensor.pandya_t convention) to
      Xbar^K_{(i k̄),(C Ā)} = - sum_J3 (2J3+1) (-1)^(ji+JA-J3) {ji jk K; JC JA J3} <(A) i; J3| X3 |(C) k; J3>,
      Ybar^(K,K')_{(C Ā),(l j̄)} = - sum_t2t3 hat(t2 t3 K K') (-1)^(jj+jl+K') {JC jj t2; JA jl t3; K K' L}
                                    <(C) j; t2|| Y3 ||(A) l; t3>,
    Zbar = Xbar w occ Ybar, and Z^(2b)_{(ij),(lk)} is its inverse transform (inv_pandya_t)."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    from .factorized_tensor import full_cc, inv_pandya_t, _antisym_add
    ms = Z.ms
    Lam, par = Z.rank_J, Z.parity
    sp = Y3.space
    j2 = ms.j2
    by = S3._groups_by_channel(sp)
    cs = _composite_space(sp)
    if not cs.blocks:
        return
    fc = full_cc(ms, Lam, par)
    cc = ms.cc_channels
    cc_local = ms.cc_local
    six6 = sp.sixj_ph
    nine = _ninej_332(sp, Lam)
    hx = (j2 - 1) // 2
    dev, dt = config.device, config.DTYPE
    # Xbar_r: (2 n_r) x ncols_r
    Xbar = {r: torch.zeros((2 * cc[r].nkets, nc), dtype=dt, device=dev) for r, nc in cs.ncols.items()}
    for c3i, c3 in enumerate(sp.channels):
        groups = [(ch2, d[c3i]) for ch2, d in by.items() if c3i in d]
        if not groups:
            continue
        x = X3.get_block(c3i, c3i)
        if x is None:
            continue
        t3 = c3.twoJ
        for chA, (_, I1, nA, RA) in groups:
            JA = ms.channels[chA].J
            RXA = None
            for chC, (_, I2, nC, RC) in groups:
                blk = cs.blocks.get((chA, chC))
                if blk is None:
                    continue
                Ar, Cs, cols = blk
                JC = ms.channels[chC].J
                if RXA is None:
                    RXA = torch.sparse.mm(RA, x)                                       # [I1 A, n3]
                M = torch.sparse.mm(RC, RXA.T.contiguous()).T.reshape(len(I1), nA, len(I2), nC)
                M = M[:, config.to_index(Ar)][:, :, :, config.to_index(Cs)].permute(0, 2, 1, 3)  # [i, k, A, C]
                M = M.reshape(len(I1) * len(I2), len(Ar) * len(Cs))
                ph = _ph((j2[I1] - t3) // 2 + JA)[:, None]
                for r, off in cols.items():
                    K = cc[r].J
                    s6 = six6.t_np[six6.index(JC, JA, K, hx[I1][:, None], hx[I2][None, :], (t3 - 1) // 2)]
                    loc = cc_local[K][I1[:, None], I2[None, :]]
                    coef = -(t3 + 1) * ph * s6
                    ok = (loc >= 0) & (coef != 0)
                    ok &= ms.cc_pair_channel(K, I1[:, None], I2[None, :]) == r
                    if not ok.any():
                        continue
                    sel = np.flatnonzero(ok.reshape(-1))
                    v = M[config.to_index(sel)] * config.to_device(coef.reshape(-1)[sel])[:, None]
                    Xbar[r][:, off:off + v.shape[1]].index_add_(0, config.to_index(loc.reshape(-1)[sel]), v)
    # Ybar_(r,c): ncols_r x (2 n_c), then Zbar = Xbar occ Ybar
    Ybar = {}
    for chb, chk in _all_pairs(Y3):
        y = tblock(Y3, chb, chk)
        t2, t3 = sp.channels[chb].twoJ, sp.channels[chk].twoJ
        gb = [(ch2, d[chb]) for ch2, d in by.items() if chb in d]
        gk = [(ch2, d[chk]) for ch2, d in by.items() if chk in d]
        for chC, (_, Ij, nC, RC) in gb:
            JC = ms.channels[chC].J
            RY = None
            for chA, (_, Il, nA, RA) in gk:
                blk = cs.blocks.get((chA, chC))
                if blk is None:
                    continue
                Ar, Cs, cols = blk
                JA = ms.channels[chA].J
                if RY is None:
                    RY = torch.sparse.mm(RC, y)                                        # [Ij C, n3k]
                M = torch.sparse.mm(RA, RY.T.contiguous()).T.reshape(len(Ij), nC, len(Il), nA)
                M = M[:, config.to_index(Cs)][:, :, :, config.to_index(Ar)].permute(3, 1, 2, 0)  # [A, C, l, j]
                M = M.reshape(len(Ar) * len(Cs), len(Il) * len(Ij))
                for r, off in cols.items():
                    K = cc[r].J
                    for Kp in range(abs(K - Lam), K + Lam + 1):
                        c = 6 * Kp + 2 * (cc[r].Tz + 1) + (cc[r].parity + par) % 2
                        if c >= len(cc) or (r, c) not in fc.index:
                            continue
                        n9 = nine.get(JC, JA, t2, t3, K, Kp)
                        if n9 is None:
                            continue
                        n9 = n9[hx[Il]][:, hx[Ij]]
                        coef = -math.sqrt((t2 + 1) * (t3 + 1) * (2 * K + 1) * (2 * Kp + 1)) \
                            * _ph((j2[Il][:, None] + j2[Ij][None, :]) // 2 + Kp) * n9                # [l, j]
                        loc = cc_local[Kp][Il[:, None], Ij[None, :]]
                        ok = (loc >= 0) & (coef != 0) & (ms.cc_pair_channel(Kp, Il[:, None], Ij[None, :]) == c)
                        if not ok.any():
                            continue
                        sel = np.flatnonzero(ok.reshape(-1))
                        v = M[:, config.to_index(sel)] * config.to_device(coef.reshape(-1)[sel])[None, :]
                        if (r, c) not in Ybar:
                            Ybar[(r, c)] = torch.zeros((cs.ncols[r], 2 * cc[c].nkets), dtype=dt, device=dev)
                        Ybar[(r, c)][off:off + v.shape[0]].index_add_(1, config.to_index(loc.reshape(-1)[sel]), v)
    buf = torch.zeros(fc.size, dtype=dt, device=dev)
    for (r, c), yb in Ybar.items():
        fc.view(buf, fc.index[(r, c)]).add_(Xbar[r] @ (cs.occ[r][:, None] * yb))
    sd, B = inv_pandya_t(ms, Lam, par, fc, buf, "inv")
    _antisym_add(Z, sd, B, 1.0)


class _CompositeAll:
    """Composite states (P Q̄) of comm233_phst: P a ket of the two-body channel chP, Q of chQ (both pairs of "2+1"
    groups), coupled to K; blocks[(chP, chQ)] = {composite channel R: row offset}, R = (K, parity, |Tz|), nrows[R].
    K runs up to Jmax + Lambda: it meets a cross-coupled pair (n k̄) only through the tensor (|K - Kc| <= Lambda)."""

    def __init__(self, space, Lam):
        ms = space.ms
        by = S3._groups_by_channel(space)
        chans = sorted(by)
        self.nrows = {}
        self.blocks = {}
        for chP in chans:
            tP = ms.channels[chP]
            for chQ in chans:
                tQ = ms.channels[chQ]
                Tz = abs(tP.Tz - tQ.Tz)
                if Tz > 1:
                    continue
                par = (tP.parity + tQ.parity) % 2
                rows = {}
                for K in range(abs(tP.J - tQ.J), min(tP.J + tQ.J, ms.Jmax + Lam) + 1):
                    R = (K, par, Tz)
                    rows[R] = self.nrows.get(R, 0)
                    self.nrows[R] = rows[R] + tP.nkets * tQ.nkets
                if rows:
                    self.blocks[(chP, chQ)] = rows


def _composite_all(space, Lam):
    key = ("3bt_composite_all", id(space), Lam)
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _CompositeAll(space, Lam)
    return ms.cache[key]


class _Phst233Plan:
    """Cached index/coefficient arrays of comm233_phst for a (space, Lambda, parity): per combination (three-body
    block, group P, group Q) the selected columns (b, a) of the "2+1" product M[(P,Q),(b,a)], their coefficients and
    flat destinations A + pq B (pq the composite row within the block) in the Fbar buffers, and the reverse gather
    from the Zbar buffer for the recoupling back to the "2+1" basis."""

    def __init__(self, space, layout, Lam, par):
        ms = space.ms
        j2 = ms.j2
        hx = (j2 - 1) // 2
        n = ms.occ
        by = S3._groups_by_channel(space)
        comp = _composite_all(space, Lam)
        cc = ms.cc_channels
        cc_local = ms.cc_local
        six6 = space.sixj_ph
        nine = _ninej_332(space, Lam)
        ti, td = config.to_index, config.to_device
        self.comp = comp

        def cc_of(R):
            """CC channel with the quantum numbers of the composite channel R (None if absent)."""
            K, p_, Tz = R
            c = 6 * K + 2 * (Tz + 1) + p_
            return c if K <= ms.Jmax and c < len(cc) and cc[c].nkets > 0 else None

        def dn(c):
            t = cc[c]
            x, y = np.concatenate([t.p, t.q]), np.concatenate([t.q, t.p])
            v = n[x] - n[y]
            v = np.where(np.abs(v) < 1e-8, 0.0, v)
            v[t.nkets:][t.p == t.q] = 0.0
            return v
        self.dn = {c: dn(c) for c in range(len(cc)) if cc[c].nkets > 0}
        self.dn_t = {c: td(v) for c, v in self.dn.items()}

        N = ms.norbits
        chan_tab = ms.cc_pair_channel(np.arange(ms.Jmax + 1)[:, None, None], np.arange(N)[None, :, None],
                                      np.arange(N)[None, None, :])

        def lookup(K, I1, I2, c):
            ix = np.ix_(I1, I2)
            loc = cc_local[K][ix]
            return loc, (loc >= 0) & (chan_tab[K][ix] == c)

        def kc_list(R):
            Kr, pr, Tz = R
            out = []
            for Kc in range(abs(Kr - Lam), min(Kr + Lam, ms.Jmax) + 1):
                c = 6 * Kc + 2 * (Tz + 1) + (pr + par) % 2
                if c < len(cc) and cc[c].nkets > 0:
                    out.append((Kc, c))
            return out

        def finalize(parts, layout_):
            """parts: list of (key, off, sel, coef, loc); -> (sel, coef, A, B) torch arrays."""
            sel = np.concatenate([p[2] for p in parts])
            coef = np.concatenate([p[3] for p in parts])
            A = np.concatenate([layout_[p[0]][0] + p[1] * layout_[p[0]][1] + p[4] for p in parts])
            B = np.concatenate([np.full(len(p[2]), layout_[p[0]][1]) for p in parts])
            return ti(sel), td(coef), ti(A), ti(B)

        # Fbar from Y3: blocks (R, c), c the CC channel of (b ā) at Kc
        raw = []
        keysA = set()
        for chb0, chk0 in layout.blocks:
            for chb, chk in ((chb0, chk0), (chk0, chb0)) if chb0 != chk0 else ((chb0, chk0),):
                t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
                gb = [(ch2, d[chb]) for ch2, d in by.items() if chb in d]
                gk = [(ch2, d[chk]) for ch2, d in by.items() if chk in d]
                for chP, (_, Ia, nP, _) in gb:
                    JP = ms.channels[chP].J
                    for chQ, (_, Ib, nQ, _) in gk:
                        rows = comp.blocks.get((chP, chQ))
                        if rows is None:
                            continue
                        JQ = ms.channels[chQ].J
                        parts = []
                        for R, off in rows.items():
                            Kr = R[0]
                            for Kc, c in kc_list(R):
                                n9 = nine.get(JP, JQ, t1, t2, Kr, Kc)
                                if n9 is None:
                                    continue
                                coef = -math.sqrt((t1 + 1) * (t2 + 1) * (2 * Kr + 1) * (2 * Kc + 1)) \
                                    * _ph((j2[Ib][:, None] + j2[Ia][None, :]) // 2 + Kc) * n9[hx[Ib]][:, hx[Ia]]
                                loc, ok = lookup(Kc, Ib, Ia, c)
                                ok &= (coef != 0) & (self.dn[c][np.where(ok, loc, 0)] != 0)
                                if ok.any():
                                    sel = np.flatnonzero(ok.reshape(-1))
                                    parts.append(((R, c), off, sel, coef.reshape(-1)[sel], loc.reshape(-1)[sel]))
                                    keysA.add((R, c))
                        if parts:
                            raw.append(((chb, chk, chP, chQ), parts))
        self.layA, o = {}, 0
        for k in sorted(keysA):
            self.layA[k] = (o, 2 * cc[k[1]].nkets)
            o += comp.nrows[k[0]] * 2 * cc[k[1]].nkets
        self.sizeA = o
        self.combA = [(key, finalize(parts, self.layA)) for key, parts in raw]
        # Fbar' from X3: blocks R (the (b ā) of the CC channel R at Kr)
        raw = []
        keysB = set()
        for c3i, c3 in enumerate(space.channels):
            groups = [(ch2, d[c3i]) for ch2, d in by.items() if c3i in d]
            t = c3.twoJ
            for chP, (_, Ia, nP, _) in groups:
                JP = ms.channels[chP].J
                for chQ, (_, Ib, nQ, _) in groups:
                    rows = comp.blocks.get((chP, chQ))
                    if rows is None:
                        continue
                    JQ = ms.channels[chQ].J
                    parts = []
                    for R, off in rows.items():
                        Kr, rc = R[0], cc_of(R)
                        if rc is None:            # the scalar X3 recoupling meets the (b ā) at the same K
                            continue
                        s6 = six6.t_np[six6.index(JP, JQ, Kr, hx[Ib][:, None], hx[Ia][None, :], (t - 1) // 2)]
                        coef = -(t + 1) * _ph((j2[Ib][:, None] - t) // 2 + JQ) * s6
                        loc, ok = lookup(Kr, Ib, Ia, rc)
                        ok &= (coef != 0) & (self.dn[rc][np.where(ok, loc, 0)] != 0)
                        if ok.any():
                            sel = np.flatnonzero(ok.reshape(-1))
                            parts.append((R, off, sel, coef.reshape(-1)[sel], loc.reshape(-1)[sel]))
                            keysB.add(R)
                    if parts:
                        raw.append(((c3i, chP, chQ), parts))
        self.layB, self.ccB, o = {}, {}, 0
        for R in sorted(keysB):
            rc = cc_of(R)
            self.layB[R] = (o, 2 * cc[rc].nkets)
            self.ccB[R] = (rc, [c for _, c in kc_list(R)])
            o += comp.nrows[R] * 2 * cc[rc].nkets
        self.sizeB = o
        self.combB = [(key, finalize(parts, self.layB)) for key, parts in raw]
        # Zbar layout and the gathers of the recoupling back
        self.layZ, o = {}, 0
        for R in sorted(comp.nrows):
            for Kc, c in kc_list(R):
                self.layZ[(R, c)] = (o, 2 * cc[c].nkets)
                o += comp.nrows[R] * 2 * cc[c].nkets
        self.sizeZ = o
        tpo = S3._two_plus_one(space).groups
        st = S3._stacked2p1(space)
        self.combC = []
        for ib, (chb, chk) in enumerate(layout.blocks):
            t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
            ob = {g[0]: (int(o_), g) for g, o_ in zip(tpo[chb], st.offsets[chb][:-1])}
            ok_ = {g[0]: (int(o_), g) for g, o_ in zip(tpo[chk], st.offsets[chk][:-1])}
            items = []
            for chP, (oP, (_, Ik, nP, _)) in ob.items():
                JP = ms.channels[chP].J
                for chQ, (oQ, (_, In, nQ, _)) in ok_.items():
                    rows = comp.blocks.get((chP, chQ))
                    if rows is None:
                        continue
                    JQ = ms.channels[chQ].J
                    parts = []
                    for R, off in rows.items():
                        Kr = R[0]
                        for Kc, c in kc_list(R):
                            n9 = nine.get(JP, JQ, t1, t2, Kr, Kc)
                            if n9 is None:
                                continue
                            coef = -math.sqrt((t1 + 1) * (t2 + 1) * (2 * Kr + 1) * (2 * Kc + 1)) \
                                * _ph((j2[In][:, None] + j2[Ik][None, :]) // 2 + Kc) * n9[hx[In]][:, hx[Ik]]
                            loc, ok = lookup(Kc, In, Ik, c)
                            ok &= coef != 0
                            if ok.any():
                                sel = np.flatnonzero(ok.reshape(-1))
                                parts.append(((R, c), off, sel, coef.reshape(-1)[sel], loc.reshape(-1)[sel]))
                    if parts:
                        items.append(((oP, len(Ik), nP, oQ, len(In), nQ), finalize(parts, self.layZ)))
            if items:
                self.combC.append((ib, chb, chk, items))


def _phst233_plan(space, layout, Lam, par):
    key = ("3bt_phst233", id(space), Lam, par)
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _Phst233Plan(space, layout, Lam, par)
    return ms.occ_cache[key]


def _scatter_rows(buf, M, sel, coef, A, B):
    """buf[A + pq B] += M[pq, sel] coef over all the rows pq of M."""
    v = M[:, sel] * coef[None, :]
    pq = torch.arange(M.shape[0], device=M.device)[:, None]
    buf.index_add_(0, (A[None, :] + pq * B[None, :]).reshape(-1), v.reshape(-1))


def comm233_phst(X, Y, Z):
    """Z3 += P(ij/k) P(lm/n) sum_ab (n_a - n_b) [X2_{bk,an} Y3_{ija,lmb} - Y2_{bk,an} X3_{ija,lmb}] for scalar X and
    tensor Y (comm233_phst), as a cross-coupled product with the pairs P = (ij), Q = (lm) treated as particles:
      Fbar^(Kr,Kc)_{(P Q̄),(b ā)} = - sum_t1t2 hat(t1 t2 Kr Kc) (-1)^(ja+jb+Kc) {JP ja t1; JQ jb t2; Kr Kc L}
                                     <(P) a; t1|| Y3 ||(Q) b; t2>,
      Fbar'^K_{(P Q̄),(b ā)}       = - sum_t (2t+1) (-1)^(jb+JQ-t) {JP JQ K; jb ja t} <(P) a; t| X3 |(Q) b; t>,
      Zbar = Fbar (n_a - n_b) Xbar2 - Fbar' (n_a - n_b) Ybar2       (Xbar2, Ybar2 the full CC two-body matrices),
      W_{(P) k; t1, (Q) n; t2} = - sum_KrKc hat(t1 t2 Kr Kc) (-1)^(jk+jn+Kc) {JP jk t1; JQ jn t2; Kr Kc L}
                                     Zbar^(Kr,Kc)_{(P Q̄),(n k̄)},
    then Z3 += P(ij/k) W P(lm/n)^T (the lower triangle of the diagonal blocks, as imsrg++).  The index work is
    cached in _Phst233Plan."""
    from . import factorized as Fs
    from .factorized_tensor import full_cc, pandya_full_tensor
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    ms = Z.ms
    Lam, par = Z.rank_J, Z.parity
    Z3 = Z.allocate_three()
    sp = Z3.space
    by = S3._groups_by_channel(sp)
    plan = _phst233_plan(sp, Z3.layout, Lam, par)
    comp = plan.comp
    dev, dt = config.device, config.DTYPE
    hZ = _sign(Z)
    Zflat = torch.zeros(plan.sizeZ, dtype=dt, device=dev)

    def zblock(k):
        o, nc = plan.layZ[k]
        return Zflat[o:o + comp.nrows[k[0]] * nc].view(comp.nrows[k[0]], nc)

    if Y3 is not None and plan.combA:
        FA = torch.zeros(plan.sizeA, dtype=dt, device=dev)
        RY = {}
        for (chb, chk, chP, chQ), (sel, coef, A, B) in plan.combA:
            gP, gQ = by[chP][chb], by[chQ][chk]
            if (chb, chk, chP) not in RY:
                RY.clear()
                RY[(chb, chk, chP)] = torch.sparse.mm(gP[3], tblock(Y3, chb, chk))      # [Ia P, n3k]
            M = torch.sparse.mm(gQ[3], RY[(chb, chk, chP)].T.contiguous()).T
            M = M.reshape(len(gP[1]), gP[2], len(gQ[1]), gQ[2]).permute(1, 3, 2, 0).reshape(gP[2] * gQ[2], -1)
            _scatter_rows(FA, M, sel, coef, A, B)
        fp = Fs._full_pandya(ms)
        E = Fs.pandya_full(X, fp)
        for (R, c), (o, nc) in plan.layA.items():
            off = fp.offset[c]
            f = FA[o:o + comp.nrows[R] * nc].view(comp.nrows[R], nc)
            zblock((R, c)).add_(f @ (plan.dn_t[c][:, None] * E[off:off + nc * nc].view(nc, nc)))
        del FA, E, RY
    if X3 is not None and plan.combB:
        FB = torch.zeros(plan.sizeB, dtype=dt, device=dev)
        RX = {}
        for (c3i, chP, chQ), (sel, coef, A, B) in plan.combB:
            gP, gQ = by[chP][c3i], by[chQ][c3i]
            if (c3i, chP) not in RX:
                RX.clear()
                RX[(c3i, chP)] = torch.sparse.mm(gP[3], X3.get_block(c3i, c3i))
            M = torch.sparse.mm(gQ[3], RX[(c3i, chP)].T.contiguous()).T
            M = M.reshape(len(gP[1]), gP[2], len(gQ[1]), gQ[2]).permute(1, 3, 2, 0).reshape(gP[2] * gQ[2], -1)
            _scatter_rows(FB, M, sel, coef, A, B)
        fc = full_cc(ms, Lam, par)
        _, G = pandya_full_tensor(Y)
        for R, (o, nc) in plan.layB.items():
            rc, cs = plan.ccB[R]
            f = FB[o:o + comp.nrows[R] * nc].view(comp.nrows[R], nc)
            for c in cs:
                ib = fc.index.get((rc, c))
                if ib is not None and (R, c) in plan.layZ:
                    zblock((R, c)).sub_(f @ (plan.dn_t[rc][:, None] * fc.view(G, ib)))
        del FB, G, RX
    # back to the "2+1" basis and antisymmetrize
    st = S3._stacked2p1(sp)
    asym = S3._antisym3_all(sp)
    for ib, chb, chk, items in plan.combC:
        Pb, Pk = asym.P[chb], asym.P[chk]
        if Pb is None or Pk is None:
            continue
        W = torch.zeros((int(st.offsets[chb][-1]), int(st.offsets[chk][-1])), dtype=dt, device=dev)
        for (oP, nk, nP, oQ, nn, nQ), (sel, coef, A, B) in items:
            pq = torch.arange(nP * nQ, device=dev)[:, None]
            v = Zflat[A[None, :] + pq * B[None, :]] * coef[None, :]
            acc = torch.zeros((nP * nQ, nn * nk), dtype=dt, device=dev).index_add_(1, sel, v)
            W[oP:oP + nk * nP, oQ:oQ + nn * nQ] += acc.view(nP, nQ, nn, nk).permute(3, 0, 2, 1).reshape(nk * nP, nn * nQ)
        z = torch.sparse.mm(Pk, torch.sparse.mm(Pb, W).T.contiguous()).T
        if chb == chk:
            S3._add_three_lower(Z3, ib, z, hZ)
        else:
            Z3.block(ib).add_(z)


class _NineJPPH:
    """{J1 ja t1; jb J2 t2; K K' Lam} of the pph recoupling (comm333_pph_hhpst): get(J1, J2, t1, t2, tK, tK') is an
    array [ia, ib] over the one-body j (None if all vanish); integer J1, J2 <= Jmax, doubled half-integer t1, t2
    (three-body) and tK, tK'."""

    def __init__(self, space, Lam):
        ms = space.ms
        nj = (ms.one_body_jmax + 1) // 2
        jv = 2 * np.arange(nj) + 1
        tmax = space.twoJ_pph
        Kmax = 2 * ms.Jmax + ms.one_body_jmax
        keys = []
        ja, jb, t1, t2 = np.meshgrid(jv, jv, np.arange(1, tmax + 1, 2), np.arange(1, tmax + 1, 2), indexing="ij")
        tri = lambda a, b, c: (np.abs(a - b) <= c) & (c <= a + b)
        base = tri(t1, t2, 2 * Lam)
        for J1 in range(ms.Jmax + 1):
            m1 = base & tri(2 * J1, ja, t1)
            for J2 in range(ms.Jmax + 1):
                m2 = m1 & tri(jb, 2 * J2, t2)
                if not m2.any():
                    continue
                for tK in range(1, Kmax + 1, 2):
                    m3 = m2 & tri(2 * J1, jb, tK)
                    if not m3.any():
                        continue
                    for tKp in range(max(abs(tK - 2 * Lam), 1), tK + 2 * Lam + 1, 2):
                        m = m3 & tri(ja, 2 * J2, tKp)
                        if m.any():
                            keys.append((J1, J2, tK, tKp, np.flatnonzero(m.reshape(-1))))
        self.table = {}
        if not keys:
            return
        n_ = [len(k[4]) for k in keys]
        flat = np.concatenate([k[4] for k in keys])
        rep = lambda v: np.repeat(np.array(v), n_)
        J1, J2, tK, tKp = (rep([k[i] for k in keys]) for i in range(4))
        a_ja, a_jb, a_t1, a_t2 = (x.reshape(-1)[flat] for x in (ja, jb, t1, t2))
        val = _ninej_array(2 * J1, a_ja, a_t1, a_jb, 2 * J2, a_t2, tK, tKp, np.full_like(J1, 2 * Lam))
        start = 0
        for (j1, j2_, k, kp, _), cnt in zip(keys, n_):
            sl = slice(start, start + cnt)
            start += cnt
            v = val[sl]
            if not np.any(np.abs(v) > 1e-14):
                continue
            ia, ib = (a_ja[sl] - 1) // 2, (a_jb[sl] - 1) // 2
            for tt1, tt2 in set(zip(a_t1[sl].tolist(), a_t2[sl].tolist())):
                sel = (a_t1[sl] == tt1) & (a_t2[sl] == tt2)
                arr = np.zeros((nj, nj))
                arr[ia[sel], ib[sel]] = v[sel]
                if np.any(arr):
                    self.table[(j1, j2_, tt1, tt2, k, kp)] = arr

    def get(self, J1, J2, t1, t2, tK, tKp):
        return self.table.get((J1, J2, t1, t2, tK, tKp))


def _ninej_pph(space, Lam):
    key = ("3bt_ninej_pph", Lam, id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _NineJPPH(space, Lam)
    return ms.cache[key]


class _PPHTPlan:
    """pph recoupling of comm333_pph_hhpst with the pairs treated as particles: composite states |(P), k̄; K> (P a ket
    of a two-body channel with "2+1" groups, k an orbit of the three-body emax), channels phi = (2K, parity,
    2Tz_P - tz_k), rows per two-body channel ordered (k, ket).  A three-body (tensor) matrix maps to
      Tbar^(K,K')_{(P k̄),(Q b̄)} = - sum hat(t1 t2 K K') (-1)^(jk+jb+K'+t2) {JP jb t1; jk JQ t2; K K' L}
                                   <(P) b; t1|| T ||(Q) k; t2>
    (for the scalar X: - (2t+1) {JP jk K; JQ jb t} <(P) b; t| X |(Q) k; t>), and the same map takes Zbar back to
    the "2+1" basis.  Combinations (three-body block, group P, group Q) carry cached columns (b, k), coefficients and
    flat destinations A + P B + Q."""

    def __init__(self, space, layout, Lam, par):
        ms = space.ms
        j2, l, tz2 = ms.j2, ms.l, ms.tz2
        hx = (j2 - 1) // 2
        occ = ms.occ
        e = 2 * ms.n + ms.l
        orbs = np.array([o for o in range(ms.norbits) if e[o] <= space.emax_3body], dtype=np.int64)
        by = S3._groups_by_channel(space)
        chans = sorted(by)
        nine = _ninej_pph(space, Lam)
        six = space.sixj_big
        ti, td = config.to_index, config.to_device
        Kmax = 2 * ms.Jmax + ms.one_body_jmax
        # composite channels
        self.phi = {}                   # (tK, par, twoTz) -> dict(rows, blocks={ch: (off, posN)}, occ)
        for tK in range(1, Kmax + 1, 2):
            for p_ in (0, 1):
                for twoTz in (-3, -1, 1, 3):
                    blocks, occs, nrow = {}, [], 0
                    for ch in chans:
                        tbc = ms.channels[ch]
                        o = orbs
                        sel = ((l[o] + tbc.parity) % 2 == p_) & (2 * tbc.Tz - tz2[o] == twoTz) \
                            & (np.abs(2 * tbc.J - j2[o]) <= tK) & (tK <= 2 * tbc.J + j2[o])
                        N = o[sel]
                        if len(N) == 0:
                            continue
                        posN = -np.ones(ms.norbits, dtype=np.int64)
                        posN[N] = np.arange(len(N))
                        blocks[ch] = (nrow, posN)
                        nrow += len(N) * tbc.nkets
                        na, nb, nn = occ[tbc.p][None, :], occ[tbc.q][None, :], occ[N][:, None]
                        f = na * nb * (1 - nn) + (1 - na) * (1 - nb) * nn
                        f = np.where(np.abs(f) < 1e-6, 0.0, f) * np.where(tbc.p == tbc.q, 0.5, 1.0)[None, :]
                        occs.append(f.reshape(-1))
                    if nrow:
                        self.phi[(tK, p_, twoTz)] = dict(rows=nrow, blocks=blocks, occ=td(np.concatenate(occs)))
        # flat layouts: Ybar / Zbar blocks (phi1, phi2), Xbar blocks phi
        self.layY, o = {}, 0
        for k1, d1 in self.phi.items():
            for tKp in range(max(abs(k1[0] - 2 * Lam), 1), k1[0] + 2 * Lam + 1, 2):
                k2 = (tKp, (k1[1] + par) % 2, k1[2])
                if k2 in self.phi:
                    self.layY[(k1, k2)] = (o, self.phi[k2]["rows"])
                    o += d1["rows"] * self.phi[k2]["rows"]
        self.sizeY = o
        self.layX, o = {}, 0
        for k1, d1 in self.phi.items():
            self.layX[(k1, k1)] = (o, d1["rows"])
            o += d1["rows"] ** 2
        self.sizeX = o

        def parts_for(t1, t2, chP, Ib, chQ, Ik, lay, scalar):
            """Columns (b, k) of the "2+1" product [P Q, b k] and their flat destinations A + P B + Q."""
            tP, tQ = ms.channels[chP], ms.channels[chQ]
            JP, JQ = tP.J, tQ.J
            par1, z1 = (tP.parity + l[Ik[0]]) % 2, 2 * tP.Tz - tz2[Ik[0]]
            par2, z2 = (tQ.parity + l[Ib[0]]) % 2, 2 * tQ.Tz - tz2[Ib[0]]
            if z1 != z2:
                return []
            nP, nQ = tP.nkets, tQ.nkets
            out = []
            for tK in range(1, Kmax + 1, 2):
                k1 = (tK, par1, z1)
                d1 = self.phi.get(k1)
                if d1 is None or chP not in d1["blocks"]:
                    continue
                off1, posN1 = d1["blocks"][chP]
                posk = posN1[Ik]
                tKps = [tK] if scalar else range(max(abs(tK - 2 * Lam), 1), tK + 2 * Lam + 1, 2)
                for tKp in tKps:
                    k2 = (tKp, par2, z2)
                    if (k1, k2) not in lay:
                        continue
                    d2 = self.phi[k2]
                    if chQ not in d2["blocks"]:
                        continue
                    off2, posN2 = d2["blocks"][chQ]
                    posb = posN2[Ib]
                    if scalar:
                        coef = -(t1 + 1) * six.t_np[six.index(hx[Ik][None, :], (tK - 1) // 2, JP, hx[Ib][:, None],
                                                              (t1 - 1) // 2, JQ)]
                    else:
                        n9 = nine.get(JP, JQ, t1, t2, tK, tKp)
                        if n9 is None:
                            continue
                        coef = -math.sqrt((t1 + 1) * (t2 + 1) * (tK + 1) * (tKp + 1)) \
                            * _ph((j2[Ik][None, :] + j2[Ib][:, None] + tKp + t2) // 2) * n9[hx[Ib]][:, hx[Ik]]
                    ok = (posk >= 0)[None, :] & (posb >= 0)[:, None] & (coef != 0)
                    if not ok.any():
                        continue
                    base, nc = lay[(k1, k2)]
                    A = base + (off1 + posk[None, :] * nP) * nc + off2 + posb[:, None] * nQ
                    sel = np.flatnonzero(ok.reshape(-1))
                    out.append((sel, coef.reshape(-1)[sel], A.reshape(-1)[sel], np.full(len(sel), nc)))
            return out

        def fin(parts, nP, nQ):
            cat = lambda i: np.concatenate([p[i] for p in parts])
            pq = np.arange(nP * nQ)
            return (ti(cat(0)), td(cat(1)), ti(cat(2)), ti(cat(3)), ti(pq // nQ), ti(pq % nQ))

        self.combY = []
        for chb0, chk0 in layout.blocks:
            for chb, chk in ((chb0, chk0), (chk0, chb0)) if chb0 != chk0 else ((chb0, chk0),):
                t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
                for chP, d in by.items():
                    if chb not in d:
                        continue
                    Ib = d[chb][1]
                    for chQ, e_ in by.items():
                        if chk not in e_:
                            continue
                        parts = parts_for(t1, t2, chP, Ib, chQ, e_[chk][1], self.layY, False)
                        if parts:
                            self.combY.append(((chb, chk, chP, chQ),
                                               fin(parts, ms.channels[chP].nkets, ms.channels[chQ].nkets)))
        self.combX = []
        for c3i, c3 in enumerate(space.channels):
            for chP, d in by.items():
                if c3i not in d:
                    continue
                for chQ, e_ in by.items():
                    if c3i not in e_:
                        continue
                    parts = parts_for(c3.twoJ, c3.twoJ, chP, d[c3i][1], chQ, e_[c3i][1], self.layX, True)
                    if parts:
                        self.combX.append(((c3i, chP, chQ),
                                           fin(parts, ms.channels[chP].nkets, ms.channels[chQ].nkets)))
        tpo = S3._two_plus_one(space).groups
        st = S3._stacked2p1(space)
        self.combZ = []
        for ib, (chb, chk) in enumerate(layout.blocks):
            t1, t2 = space.channels[chb].twoJ, space.channels[chk].twoJ
            items = []
            for gP, oP in zip(tpo[chb], st.offsets[chb][:-1]):
                chP, Ib, nP = gP[0], gP[1], gP[2]
                for gQ, oQ in zip(tpo[chk], st.offsets[chk][:-1]):
                    chQ, Ik, nQ = gQ[0], gQ[1], gQ[2]
                    parts = parts_for(t1, t2, chP, Ib, chQ, Ik, self.layY, False)
                    if parts:
                        items.append(((int(oP), len(Ib), nP, int(oQ), len(Ik), nQ), fin(parts, nP, nQ)))
            if items:
                self.combZ.append((ib, chb, chk, items))


def _ppht_plan(space, layout, Lam, par):
    key = ("3bt_ppht", id(space), Lam, par)
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _PPHTPlan(space, layout, Lam, par)
    return ms.occ_cache[key]


def _pph_forward(buf, combos, blockfn, by):
    """buf[A + P B + Q] += coef M[(P,Q), (b,k)] for the "2+1" products M = R_P T R_Q^T of every combination."""
    RT = {}
    for (chb, chk, chP, chQ), (sel, coef, A, B, Pi, Qi) in combos:
        gP, gQ = by[chP][chb], by[chQ][chk]
        k = (chb, chk, chP)
        if k not in RT:
            RT.clear()
            RT[k] = torch.sparse.mm(gP[3], blockfn(chb, chk))                         # [Ib P, n3k]
        M = torch.sparse.mm(gQ[3], RT[k].T.contiguous()).T
        M = M.reshape(len(gP[1]), gP[2], len(gQ[1]), gQ[2]).permute(1, 3, 0, 2).reshape(gP[2] * gQ[2], -1)
        v = M[:, sel] * coef[None, :]
        buf.index_add_(0, (A[None, :] + Pi[:, None] * B[None, :] + Qi[:, None]).reshape(-1), v.reshape(-1))


def comm333_pph_hhpst(X, Y, Z):
    """Z3 += the pph/hhp part of [X3, Y3]_3b for scalar X and tensor Y (comm333_pph_hhpst):
      Z_{(P) b, (Q) k} -= P(ij/k) P(lm/n) sum_{A c} occ [X3(P c; A k) Y3(A b; Q c) - Y3(P c; A k) X3(A b; Q c)],
    occ = n_a n_b nbar_c + nbar_a nbar_b n_c (1/2 for a == b), as products of pph-recoupled matrices
    (_PPHTPlan): Zbar = Xbar occ Ybar - Ybar occ Xbar, mapped back to the "2+1" basis by the same recoupling."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    Lam, par = Z.rank_J, Z.parity
    Z3 = Z.allocate_three()
    sp = Z3.space
    by = S3._groups_by_channel(sp)
    plan = _ppht_plan(sp, Z3.layout, Lam, par)
    dev, dt = config.device, config.DTYPE
    hZ = _sign(Z)
    Yb = torch.zeros(plan.sizeY, dtype=dt, device=dev)
    _pph_forward(Yb, plan.combY, lambda b, k: tblock(Y3, b, k), by)
    Xb = torch.zeros(plan.sizeX, dtype=dt, device=dev)
    combX = [((c3, c3, chP, chQ), v) for (c3, chP, chQ), v in plan.combX]
    _pph_forward(Xb, combX, lambda b, k: X3.get_block(b, b), by)
    Zb = torch.zeros(plan.sizeY, dtype=dt, device=dev)
    for (k1, k2), (o, nc) in plan.layY.items():
        n1 = plan.phi[k1]["rows"]
        y = Yb[o:o + n1 * nc].view(n1, nc)
        ox, _ = plan.layX[(k1, k1)]
        x1 = Xb[ox:ox + n1 * n1].view(n1, n1)
        ox, _ = plan.layX[(k2, k2)]
        x2 = Xb[ox:ox + nc * nc].view(nc, nc)
        z = x1 @ (plan.phi[k1]["occ"][:, None] * y) - y @ (plan.phi[k2]["occ"][:, None] * x2)
        Zb[o:o + n1 * nc] = z.reshape(-1)
    del Yb, Xb
    st = S3._stacked2p1(sp)
    asym = S3._antisym3_all(sp)
    for ib, chb, chk, items in plan.combZ:
        Pb, Pk = asym.P[chb], asym.P[chk]
        if Pb is None or Pk is None:
            continue
        W = torch.zeros((int(st.offsets[chb][-1]), int(st.offsets[chk][-1])), dtype=dt, device=dev)
        for (oP, nb, nP, oQ, nk, nQ), (sel, coef, A, B, Pi, Qi) in items:
            v = Zb[A[None, :] + Pi[:, None] * B[None, :] + Qi[:, None]] * coef[None, :]
            acc = torch.zeros((nP * nQ, nb * nk), dtype=dt, device=dev).index_add_(1, sel, v)
            W[oP:oP + nb * nP, oQ:oQ + nk * nQ] += acc.view(nP, nQ, nb, nk).permute(2, 0, 3, 1).reshape(nb * nP, nk * nQ)
        z = -torch.sparse.mm(Pk, torch.sparse.mm(Pb, W).T.contiguous()).T
        if chb == chk:
            S3._add_three_lower(Z3, ib, z, hZ)
        else:
            Z3.block(ib).add_(z)
