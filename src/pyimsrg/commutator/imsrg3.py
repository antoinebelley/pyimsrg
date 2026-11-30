"""IMSRG(3) commutator terms with three-body operators (port of Commutator/IMSRG3Commutators.cc), scalar operators.

Naming as in imsrg++: commABCss is the C-body part of [X_A, Y_B] (+ the symmetric term).  The three-body parts are
threebody.ThreeBodyME objects (full blocks per three-body channel).

Most terms need three-body elements with orbits in a non-sorted order, |(ab)Jab, i; J>, where (ab) is a two-body
ket.  These "2+1" states are expanded on the sorted kets with the recoupling coefficients of imsrg++ (sparse
matrices R, one per three-body channel and two-body channel), so that the terms become products R X R^T.

The cuts of imsrg++ on three-body configurations (dE3max, OccNat3Cut) are at their defaults (inactive).
"""
import numpy as np
import torch

from .. import config
from ..threebody import get_space  # noqa: F401  (used as imsrg3.get_space by the driver)
from .tables import gather


# ----------------------------------------------------------------------------- switches (Commutator.cc)

TERMS = ["comm330ss", "comm331ss", "comm231ss", "comm132ss", "comm232ss", "comm332_ppph_hhhpss", "comm332_pphhss",
         "comm133ss", "comm223ss", "comm233_pp_hhss", "comm233_phss", "comm333_ppp_hhhss", "comm333_pph_hhpss"]
N7_TERMS = ["comm330ss", "comm331ss", "comm231ss", "comm132ss", "comm232ss", "comm133ss", "comm223ss"]
MP4_TERMS = ["comm330ss", "comm232ss", "comm133ss", "comm223ss"]
# the order of CommutatorScalarScalar
ORDER = ["comm133ss", "comm330ss", "comm223ss", "comm232ss", "comm331ss", "comm231ss", "comm132ss", "comm233_pp_hhss",
         "comm233_phss", "comm332_ppph_hhhpss", "comm332_pphhss", "comm333_ppp_hhhss", "comm333_pph_hhpss"]
# the tensor terms (TensorCommutators.cc) in the order of CommutatorScalarTensor; off unless SetUseIMSRG3_Tensor
TENSOR_TERMS = ["comm331st", "comm231st", "comm132st", "comm232st", "comm133st", "comm223st", "comm233_pp_hhst",
                "comm233_phst", "comm332_ppph_hhhpst", "comm332_pphhst", "comm333_ppp_hhhst", "comm333_pph_hhpst"]
N7_TENSOR_TERMS = TENSOR_TERMS[:6]

use_imsrg3 = False              # Commutator::use_imsrg3: commutators have a three-body part
threebody_threshold = 0.0       # skip the IMSRG(3) terms if the norm of X or Y is below this
term_on = {t: False for t in TERMS + TENSOR_TERMS}


def set_use_imsrg3(tf):
    """Commutator::SetUseIMSRG3: all the IMSRG(3) terms."""
    global use_imsrg3
    for t in TERMS:
        term_on[t] = bool(tf)
    use_imsrg3 = bool(tf)


def set_use_imsrg3_n7(tf):
    """Commutator::SetUseIMSRG3N7: only the terms that scale up to n^7 (does not switch IMSRG(3) on)."""
    if tf:
        for t in TERMS:
            term_on[t] = t in N7_TERMS


def set_use_imsrg3_mp4(tf):
    """Commutator::SetUseIMSRG3_MP4: only the terms needed for the fourth-order energy."""
    if tf:
        for t in TERMS:
            term_on[t] = t in MP4_TERMS


def set_use_imsrg3_tensor(tf):
    """Commutator::SetUseIMSRG3_Tensor: IMSRG(3) on and all the tensor terms (the scalar terms are untouched)."""
    global use_imsrg3
    use_imsrg3 = bool(tf)
    for t in TENSOR_TERMS:
        term_on[t] = bool(tf)


def set_use_imsrg3_n7_tensor(tf):
    """Commutator::SetUseIMSRG3N7_Tensor: IMSRG(3) on with the tensor terms up to n^7, the others off."""
    global use_imsrg3
    use_imsrg3 = bool(tf)
    for t in TENSOR_TERMS:
        term_on[t] = bool(tf) if t in N7_TENSOR_TERMS else False


def tensor_terms_on():
    return use_imsrg3 and any(term_on[t] for t in TENSOR_TERMS)


def add_imsrg3_tensor_terms(X, Y, Z, terms=None):
    """The IMSRG(3) part of CommutatorScalarTensor (scalar X, tensor Y)."""
    if not use_imsrg3 or X.norm() <= threebody_threshold or Y.norm() <= threebody_threshold:
        return
    from . import imsrg3t
    for t in TENSOR_TERMS:
        if term_on[t] and (terms is None or t in terms):
            with config.profiler.time(t):
                getattr(imsrg3t, t)(X, Y, Z)


def set_threebody_threshold(x):
    global threebody_threshold
    threebody_threshold = float(x)


def add_imsrg3_terms(X, Y, Z, terms=None):
    """The IMSRG(3) part of CommutatorScalarScalar (Z has an allocated three-body part)."""
    if X.norm() <= threebody_threshold or Y.norm() <= threebody_threshold:
        return
    for t in ORDER:
        if term_on[t] and (terms is None or t in terms):
            with config.profiler.time(t):
                globals()[t](X, Y, Z)


def _sign(op):
    return 1 if op.herm == 1 else -1


# ----------------------------------------------------------------------------- channel data

class _ChannelOcc:
    """Occupation products and symmetry factors of the kets of every three-body channel."""

    def __init__(self, space):
        n = space.ms.occ
        self.O, self.U, self.S = [], [], []
        for c in space.channels:
            p, q, r = c.p, c.q, c.r
            self.O.append(config.to_device(n[p] * n[q] * n[r]))
            self.U.append(config.to_device((1 - n[p]) * (1 - n[q]) * (1 - n[r])))
            s = np.where((p == q) & (q == r), 1.0, np.where((p == q) | (q == r) | (p == r), 3.0, 6.0))
            self.S.append(config.to_device(s))


def _channel_occ(space):
    key = ("3b_occ", id(space))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _ChannelOcc(space)
    return ms.occ_cache[key]


class _TwoPlusOne:
    """For every three-body channel, the "2+1" states |(ab)J2, i; J> grouped by two-body channel:
    groups[ch3] = list of (ch2, orbits I (numpy), n2, R) with R the sparse (len(I)*n2 x n3) expansion on the sorted
    kets of ch3; rows ordered (i, ab)."""

    def __init__(self, space):
        ms = space.ms
        self.groups = []
        ti = config.to_index
        for c3 in space.channels:
            groups = []
            for ch2, tbc in enumerate(ms.channels):
                if tbc.nkets == 0:
                    continue
                I = np.array([i for i in range(ms.norbits)
                              if (tbc.parity + ms.l[i]) % 2 == c3.parity and 2 * tbc.Tz + ms.tz2[i] == c3.twoTz
                              and abs(2 * tbc.J - ms.j2[i]) <= c3.twoJ <= 2 * tbc.J + ms.j2[i]], dtype=np.int64)
                if len(I) == 0:
                    continue
                n2 = tbc.nkets
                a = np.tile(tbc.p, len(I))
                b = np.tile(tbc.q, len(I))
                i = np.repeat(I, n2)
                rows = len(I) * n2
                ei, ch, loc, coef = space.ket_expansion(ti(a), ti(b), ti(i), ti(np.full(rows, tbc.J)),
                                                        ti(np.full(rows, c3.twoJ)))
                assert bool((ch == c3.index).all()) if len(ch) else True
                R = torch.sparse_coo_tensor(torch.stack([ei, loc]), coef, (rows, c3.nkets)).coalesce()
                groups.append((ch2, I, n2, R))
            self.groups.append(groups)


def _two_plus_one(space):
    key = ("3b_2p1", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _TwoPlusOne(space)
    return ms.cache[key]


def _rmr(R, M):
    """R M R^T for a sparse R and a dense M."""
    RM = torch.sparse.mm(R, M)
    return torch.sparse.mm(R, RM.T.contiguous()).T


def _add_one_body_lower(Z, dZ, h):
    """Z1 += dZ for j <= i in the one-body channel of i (the C++ loops), mirrored with h."""
    dZ = dZ * config.to_device(Z.ms.one_body_mask(0, 0, 0))
    L = torch.tril(dZ, diagonal=-1)
    Z.one += L + torch.diag(torch.diagonal(dZ)) + h * L.T


def _three(op):
    return op.three if (op.particle_rank >= 3 and op.three is not None) else None


# ----------------------------------------------------------------------------- 0-body and 1-body outputs

def comm330ss(X, Y, Z):
    """Z0 += 1/36 sum (2J+1) s_abc s_def (n_abc nbar_def - nbar_abc n_def) X_abcdef Y_defabc  (ibra > iket)."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None or X3.norm() < 1e-8 or Y3.norm() < 1e-8:
        return
    sp = X3.space
    occ = _channel_occ(sp)
    z0 = torch.zeros((), dtype=config.DTYPE, device=config.device)
    for ib, (chb, chk) in enumerate(X3.layout.blocks):
        c = sp.channels[chb]
        x, y = X3.block(ib), Y3.get_block(chb, chk)
        O, U, S = occ.O[chb], occ.U[chb], occ.S[chb]
        F = O[:, None] * U[None, :] - U[:, None] * O[None, :]
        F = torch.where(torch.abs(F) < 1e-6, 0.0, F)
        W = torch.tril(F * S[:, None] * S[None, :] * (x * y.T - y * x.T), diagonal=-1)
        z0 = z0 + (c.twoJ + 1) / 36.0 * torch.sum(W)
    Z.zero += float(z0)


def comm331ss(X, Y, Z):
    """Z_ij += 1/12 sum (2J+1)/(2ji+1) s_ab s_cde (n_a n_b nbar_cde + nbar_a nbar_b n_cde) [X_abicde Y_cdeabj - Y X]."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    ms = Z.ms
    sp = X3.space
    occ = _channel_occ(sp)
    tpo = _two_plus_one(sp)
    n = ms.occ
    dZ = torch.zeros_like(Z.one)
    for c3 in sp.channels:
        x, y = X3.get_block(c3.index, c3.index), Y3.get_block(c3.index, c3.index)
        if x is None:
            continue
        sU = occ.S[c3.index] * occ.U[c3.index]
        sO = occ.S[c3.index] * occ.O[c3.index]
        MU = x @ (sU[:, None] * y) - y @ (sU[:, None] * x)
        MO = x @ (sO[:, None] * y) - y @ (sO[:, None] * x)
        for ch2, I, n2, R in tpo.groups[c3.index]:
            tbc = ms.channels[ch2]
            P = config.to_device(n[tbc.p] * n[tbc.q])
            Q = config.to_device((1 - n[tbc.p]) * (1 - n[tbc.q]))
            sab = config.to_device(np.where(tbc.p == tbc.q, 1.0, 2.0))
            ni = len(I)
            AU = _rmr(R, MU).view(ni, n2, ni, n2)
            AO = _rmr(R, MO).view(ni, n2, ni, n2)
            dU = torch.diagonal(AU, dim1=1, dim2=3)          # (ni, ni, n2): <(ab) i| .. |(ab) j>
            dO = torch.diagonal(AO, dim1=1, dim2=3)
            zij = (dU * (sab * P) + dO * (sab * Q)).sum(-1)
            jf = config.to_device(1.0 / (ms.j2[I] + 1.0))
            Ii = config.to_index(I)
            dZ[Ii[:, None], Ii[None, :]] += (c3.twoJ + 1) / 12.0 * jf[:, None] * zij
    _add_one_body_lower(Z, dZ, _sign(Z))


def comm231ss(X, Y, Z):
    """Z_ij += 1/(2ji+1) sum (2J+1) p_abcd [X_abcd Y_cdiabj - Y_abicdj X_cdab] - (X <-> Y), with (cd) <= (ab)."""
    ms = Z.ms
    n = ms.occ
    dZ = torch.zeros_like(Z.one)
    for OP2, OP3, sign in ((X, Y, 1.0), (Y, X, -1.0)):
        T3 = _three(OP3)
        if T3 is None or T3.norm() < 1e-8:
            continue
        sp = T3.space
        tpo = _two_plus_one(sp)
        for c3 in sp.channels:
            m = T3.get_block(c3.index, c3.index)
            if m is None:
                continue
            for ch2, I, n2, R in tpo.groups[c3.index]:
                tbc = ms.channels[ch2]
                blk = OP2.two.get_block(ch2, ch2)
                if blk is None:
                    continue
                na, nb = n[tbc.p], n[tbc.q]
                pfac = (na * nb)[:, None] * ((1 - na) * (1 - nb))[None, :] - ((1 - na) * (1 - nb))[:, None] * (na * nb)[None, :]
                pfac = np.where(np.abs(pfac) < 1e-8, 0.0, pfac)
                half = np.where(tbc.p == tbc.q, 0.5, 1.0)
                norm = np.where(tbc.p == tbc.q, np.sqrt(2.0), 1.0)
                w = config.to_device(np.tril(pfac * half[:, None] * half[None, :]) * norm[:, None] * norm[None, :])
                M2 = w * blk                                     # [ab, cd], cd <= ab, unnormalized X_abcd
                M2t = w * blk.T                                  # X_cdab
                ni = len(I)
                T = _rmr(R, m).view(ni, n2, ni, n2)
                zij = torch.einsum("icjd,dc->ij", T, M2) - torch.einsum("idjc,dc->ij", T, M2t)
                Ii = config.to_index(I)
                jf = config.to_device(1.0 / (ms.j2[I] + 1.0))
                dZ[Ii[:, None], Ii[None, :]] += sign * (c3.twoJ + 1) * jf[:, None] * zij
    _add_one_body_lower(Z, dZ, _sign(Z))


# ----------------------------------------------------------------------------- 2-body outputs

def comm132ss(X, Y, Z):
    """Z_ijkl += sum (2J3+1)/(2J+1) (n_a - n_b) [X_ab Y_ijbkla - Y_ab X_ijbkla] / sqrt((1+d_ij)(1+d_kl))."""
    ms = Z.ms
    n = ms.occ
    hZ = _sign(Z)
    sp = None
    terms = []
    for OP1, OP3, sign in ((X, Y, 1.0), (Y, X, -1.0)):
        T3 = _three(OP3)
        if T3 is None or T3.norm() < 1e-12:
            continue
        terms.append((OP1, T3, sign))
        sp = T3.space
    if not terms:
        return
    tpo = _two_plus_one(sp)
    dn = n[:, None] - n[None, :]                                  # n_a - n_b
    dn = np.where(np.abs(dn) < 1e-6, 0.0, dn)
    D = {ch2: torch.zeros((tbc.nkets, tbc.nkets), dtype=config.DTYPE, device=config.device)
         for ch2, tbc in enumerate(ms.channels) if tbc.nkets}
    for OP1, T3, sign in terms:
        W = config.to_device(dn) * OP1.one                       # W[a,b] = (n_a - n_b) X1_ab
        for c3 in sp.channels:
            m = T3.get_block(c3.index, c3.index)
            if m is None:
                continue
            for ch2, I, n2, R in tpo.groups[c3.index]:
                tbc = ms.channels[ch2]
                ni = len(I)
                T = _rmr(R, m).view(ni, n2, ni, n2)            # [b, ij, a, kl]
                Ii = config.to_index(I)
                Wg = W[Ii[:, None], Ii[None, :]]                 # [a, b]
                D[ch2] += sign * (c3.twoJ + 1) / (2 * tbc.J + 1) * torch.einsum("bxay,ab->xy", T, Wg)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb != chk or chb not in D:
            continue
        tbc = ms.channels[chb]
        norm = config.to_device(1.0 / np.sqrt(np.where(tbc.p == tbc.q, 2.0, 1.0)))
        z = D[chb] * norm[:, None] * norm[None, :]
        L = torch.tril(z)
        Z.two.block(ib).add_(L + hZ * torch.tril(z, diagonal=-1).T)


def _orbit_classes(ms):
    """Orbits grouped by (l mod 2, tz2), with the position of every orbit in its class."""
    key = ("orbit_classes",)
    if key not in ms.cache:
        cls = {}
        for o in range(ms.norbits):
            cls.setdefault((int(ms.l[o] % 2), int(ms.tz2[o])), []).append(o)
        cls = {k: np.array(v, dtype=np.int64) for k, v in cls.items()}
        pos = np.zeros(ms.norbits, dtype=np.int64)
        for v in cls.values():
            pos[v] = np.arange(len(v))
        ms.cache[key] = (cls, pos)
    return ms.cache[key]


def _orbit_class(ms, o):
    return int(ms.l[o] % 2), int(ms.tz2[o])


class _Stacked2p1:
    """All the "2+1" groups of a three-body channel stacked: R (n21 x n3) and the row offset of every group."""

    def __init__(self, space, tpo):
        self.R, self.offsets = [], []
        for c3, groups in zip(space.channels, tpo.groups):
            offs = np.cumsum([0] + [len(I) * n2 for _, I, n2, _ in groups])
            self.offsets.append(offs)
            if not groups:
                self.R.append(None)
                continue
            idx = torch.cat([R.indices() + torch.tensor([[o], [0]], device=R.device)
                             for (_, _, _, R), o in zip(groups, offs[:-1])], dim=1)
            val = torch.cat([R.values() for _, _, _, R in groups])
            self.R.append(torch.sparse_coo_tensor(idx, val, (int(offs[-1]), c3.nkets)).coalesce())


def _stacked2p1(space):
    key = ("3b_2p1_stacked", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Stacked2p1(space, _two_plus_one(space))
    return ms.cache[key]


class _PairGather:
    """<(c i) J| for c in a class of orbits and i in the class that completes the two-body channel ch:
    local ket index in ch and factor (phase, sqrt2 for c == i; zero where (c i) is not a ket of ch)."""

    def __init__(self, ms, ch, cclass):
        cls, _ = _orbit_classes(ms)
        tbc = ms.channels[ch]
        C = cls[cclass]
        iclass = ((tbc.parity + cclass[0]) % 2, 2 * tbc.Tz - cclass[1])
        Ic = cls.get(iclass, np.zeros(0, dtype=np.int64))
        self.iclass, self.Ic = iclass, Ic
        c, i = np.meshgrid(C, Ic, indexing="ij")
        J = tbc.J
        loc = ms.ket_local[J, c, i] if len(Ic) else np.zeros(c.shape, dtype=np.int64)
        ok = loc >= 0
        if len(Ic):
            ok &= ms.pair_channel(J, c, i) == ch
        self.kidx = config.to_index(np.where(ok, loc, 0))
        # unnormalized <(c i) J| (GetTBME_J of imsrg++): sqrt2 for c == i
        self.phase = config.to_device(np.where(ok, (ms.pair_phase(J, c, i) * np.where(c == i, np.sqrt(2.0), 1.0))
                                               if len(Ic) else 0.0, 0.0))


def _pair_gather(ms, ch, cclass):
    key = ("3b_pair_gather", ch, cclass)
    if key not in ms.cache:
        ms.cache[key] = _PairGather(ms, ch, cclass)
    return ms.cache[key]


class _Plan232:
    """comm232ss as in imsrg++ (comm232ss_srs_optimized_old): per one-body channel (j2, parity, tz) of the external
    orbit i,
      F[i, (kl) j] = sum_{(ab) c} X2MAT[i, (ab) c] Y3MAT[(ab) c, (kl) j],
      X2MAT[i, (ab) c] = occ_abc X_{ci,ab}  (unnormalized, 1/2 for a == b),
      Y3MAT[(ab) c, (kl) j] = sum_J3 (2J3+1) sqrt((2Jab+1)/(2Jkl+1)) {jj ji Jkl; jc J3 Jab} <(ab)Jab j| Y3 |(kl)Jkl c>.
    Holds the plans: "2+1" matrices -> Y3MAT, two-body storage -> X2MAT, and the gathers of F(i;j,kl), F(j;i,kl)
    for every ket pair of the two-body blocks."""

    def __init__(self, space, layout2):
        from ..kernels import tbme_flat_index
        ms = space.ms
        n = ms.occ
        j2, l, tz2 = ms.j2, ms.l, ms.tz2
        hx = (j2 - 1) // 2
        six = space.sixj
        by = _groups_by_channel(space)
        fl = _flat2p1(space)
        e = 2 * ms.n + ms.l
        in3 = e <= space.emax_3body
        chans = [ch for ch, tbc in enumerate(ms.channels) if tbc.nkets]
        # one-body channels of i
        keys = sorted({(int(j2[o]), int(l[o] % 2), int(tz2[o])) for o in range(ms.norbits)})
        self.keys = keys
        self.orbs = {k: np.array([o for o in range(ms.norbits) if (int(j2[o]), int(l[o] % 2), int(tz2[o])) == k])
                     for k in keys}
        pos = np.zeros(ms.norbits, dtype=np.int64)
        for k in keys:
            pos[self.orbs[k]] = np.arange(len(self.orbs[k]))
        self.ich_of = {o: keys.index((int(j2[o]), int(l[o] % 2), int(tz2[o]))) for o in range(ms.norbits)}
        # rows (ab) c and cols (kl) j per channel of i
        self.nrows, self.ncols = [], []
        rowidx, colidx, rowocc = {}, {}, {}
        orbs = np.arange(ms.norbits)
        for ik, (j2i, pi, ti) in enumerate(keys):
            nr = nc = 0
            for ch in chans:
                tbc = ms.channels[ch]
                c_ok = in3 & ((l + pi) % 2 == tbc.parity) & (tz2 + ti == 2 * tbc.Tz) \
                    & (np.abs(j2 - j2i) <= 2 * tbc.J) & (2 * tbc.J <= j2 + j2i)
                if c_ok.any():
                    na, nb = n[tbc.p][None, :], n[tbc.q][None, :]
                    nc_ = n[:, None]
                    f = na * nb * (1 - nc_) + (1 - na) * (1 - nb) * nc_
                    f = np.where(np.abs(f) < 1e-6, 0.0, f) * np.where(tbc.p == tbc.q, 0.5, 1.0)[None, :]
                    f = f * c_ok[:, None]
                    ri = -np.ones(f.shape, dtype=np.int64)
                    m = f != 0
                    ri[m] = nr + np.arange(int(m.sum()))
                    nr += int(m.sum())
                    rowidx[(ik, ch)] = ri
                    rowocc[(ik, ch)] = f
                # j: (i j) coupled to the channel of (kl)
                j_ok = in3 & ((l + pi) % 2 == tbc.parity) & (tz2 + ti == 2 * tbc.Tz) \
                    & (np.abs(j2 - j2i) <= 2 * tbc.J) & (2 * tbc.J <= j2 + j2i)
                if j_ok.any():
                    ci = -np.ones((ms.norbits, tbc.nkets), dtype=np.int64)
                    m = np.broadcast_to(j_ok[:, None], ci.shape)
                    ci[m] = nc + np.arange(int(m.sum()))
                    nc += int(m.sum())
                    colidx[(ik, ch)] = ci
            self.nrows.append(nr)
            self.ncols.append(nc)
        ni = np.array([len(self.orbs[k]) for k in keys], dtype=np.int64)
        self.nrows, self.ncols, self.ni = np.array(self.nrows), np.array(self.ncols), ni
        self.offY = np.concatenate([[0], np.cumsum(self.nrows * self.ncols)])
        self.offX = np.concatenate([[0], np.cumsum(ni * self.nrows)])
        self.offF = np.concatenate([[0], np.cumsum(ni * self.ncols)])
        kidx = {k: i for i, k in enumerate(keys)}
        # forward: <(ab) j| Y3 |(kl) c> -> Y3MAT[(ab) c, (kl) j]
        fsrc, fdst, fw = [], [], []
        for ch_ab in chans:
            if ch_ab not in by:
                continue
            tab = ms.channels[ch_ab]
            for ch_kl in chans:
                if ch_kl not in by:
                    continue
                tkl = ms.channels[ch_kl]
                for c3i in by[ch_ab]:
                    if c3i not in by[ch_kl]:
                        continue
                    c3 = space.channels[c3i]
                    _, I1, nab, _ = by[ch_ab][c3i]              # j
                    _, I2, nkl, _ = by[ch_kl][c3i]              # c
                    pi = int((tab.parity + l[I2[0]]) % 2)
                    ti = int(2 * tab.Tz - tz2[I2[0]])
                    n21 = int(fl.n21[c3i])
                    r21 = fl.rows(c3i, ch_ab, np.arange(len(I1)), nab)      # (j, ab)
                    c21 = fl.rows(c3i, ch_kl, np.arange(len(I2)), nkl)      # (c, kl)
                    iJ = (c3.twoJ - 1) // 2
                    for j2i in range(1, ms.one_body_jmax + 1, 2):
                        ik = kidx.get((j2i, pi, ti))
                        if ik is None or (ik, ch_ab) not in rowidx or (ik, ch_kl) not in colidx:
                            continue
                        R = rowidx[(ik, ch_ab)][I2]                          # (c, ab)
                        C = colidx[(ik, ch_kl)][I1]                          # (j, kl)
                        w = (c3.twoJ + 1) * np.sqrt((2 * tab.J + 1) / (2 * tkl.J + 1)) * six.t_np[
                            six.index(hx[I1][:, None], (j2i - 1) // 2, tkl.J, hx[I2][None, :], iJ, tab.J)]  # (j, c)
                        ok = (w != 0) & np.any(C >= 0, axis=1)[:, None] & np.any(R >= 0, axis=1)[None, :]
                        if not ok.any():
                            continue
                        jj, cc = np.nonzero(ok)
                        src = fl.off3[c3i] + r21[jj][:, :, None] * n21 + c21[cc][:, None, :]   # (p, ab, kl)
                        dst = self.offY[ik] + R[cc][:, :, None] * self.ncols[ik] + C[jj][:, None, :]
                        m = (R[cc][:, :, None] >= 0) & (C[jj][:, None, :] >= 0)
                        wk = np.broadcast_to(w[jj, cc][:, None, None], src.shape)
                        fsrc.append(src[m]); fdst.append(dst[m]); fw.append(wk[m])
        self.forward = _Plan(fsrc, fdst, fw, int(self.offY[-1]))
        # X2MAT gathers: X_{ci,ab} for every row (ab) c and i of the channel
        xs, xd, xf = [], [], []
        for (ik, ch), ri in rowidx.items():
            tbc = ms.channels[ch]
            c, ab = np.nonzero(ri >= 0)
            if len(c) == 0:
                continue
            I = self.orbs[keys[ik]]
            cc, ii = np.broadcast_arrays(c[None, :], I[:, None])
            a, b = np.broadcast_arrays(tbc.p[ab][None, :], I[:, None])[0], np.broadcast_arrays(tbc.q[ab][None, :], I[:, None])[0]
            flat, fac, _, valid = tbme_flat_index(layout2, tbc.J, tbc.J, cc, ii, a, b)
            fac = fac * np.where(cc == ii, np.sqrt(2.0), 1.0) * np.where(a == b, np.sqrt(2.0), 1.0) \
                * rowocc[(ik, ch)][c, ab][None, :]
            dst = self.offX[ik] + np.arange(len(I))[:, None] * self.nrows[ik] + ri[c, ab][None, :]
            m = valid & (fac != 0)
            xs.append(flat[m]); xd.append(dst[m]); xf.append(fac[m])
        cat = (lambda x, dt: np.concatenate(x).astype(dt) if x else np.zeros(0, dtype=dt))
        self.x_src, self.x_dst = config.to_index(cat(xs, np.int64)), config.to_index(cat(xd, np.int64))
        self.x_fac = config.to_device(cat(xf, np.float64))
        # assembly gathers per two-body channel: F(p; q, ket) and F(q; p, ket)
        self.gath = {}
        for ch in chans:
            tbc = ms.channels[ch]
            P, Q = tbc.p, tbc.q
            out = []
            for first, second in ((P, Q), (Q, P)):
                idx = np.full((tbc.nkets, tbc.nkets), -1, dtype=np.int64)
                for o in np.unique(first):
                    ik = self.ich_of[int(o)]
                    ci = colidx.get((ik, ch))
                    if ci is None:
                        continue
                    rows = np.where(first == o)[0]
                    cidx = ci[second[rows]]                              # (rows, kets)
                    idx[rows] = np.where(cidx >= 0, self.offF[ik] + pos[o] * self.ncols[ik] + cidx, -1)
                out.append(idx)
            self.gath[ch] = [(config.to_index(np.where(x >= 0, x, 0)), config.to_device((x >= 0).astype(float)))
                             for x in out]


def comm232ss(X, Y, Z):
    """Z_ijkl += [X2, Y3]_2b - [Y2, X3]_2b with three contracted lines (a b from X2 to Y3, c back):
    Z_ijkl = -1/sqrt((1+d_ij)(1+d_kl)) [phase_ij F(i;j,kl) - F(j;i,kl) - hX hY (phase_kl F(k;l,ij) - F(l;k,ij))],
    F(i;j,kl) = sum_{ab c Jab J3} (n_a n_b nbar_c + nbar_a nbar_b n_c) (2J3+1) sqrt((2Jab+1)/(2J+1))
                {jj ji J; jc J3 Jab} [X_{ci,ab} Y_{(ab)j,(kl)c} - Y_{ci,ab} X_{(ab)j,(kl)c}]   (a <= b, 1/2 for a == b,
                unnormalized two-body elements); see _Plan232."""
    if X.reduced or Y.reduced:
        raise ValueError("comm232ss with reduced matrix elements")
    X3, Y3 = _three(X), _three(Y)
    terms = [(OP2, T3, sign) for OP2, T3, sign in ((X, Y3, 1.0), (Y, X3, -1.0))
             if T3 is not None and OP2.two_body_norm() > 0]
    if not terms:
        return
    ms = Z.ms
    sp = terms[0][1].space
    key = ("3b_plan232", id(sp), id(X.layout))
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _Plan232(sp, X.layout)
    plan = ms.occ_cache[key]
    F = torch.zeros(int(plan.offF[-1]), dtype=config.DTYPE, device=config.device)
    for OP2, T3, sign in terms:
        Ymat = plan.forward.apply(_flat_2p1(T3, sp))
        Xmat = torch.zeros(int(plan.offX[-1]), dtype=config.DTYPE, device=config.device)
        Xmat[plan.x_dst] = plan.x_fac * OP2.two.data[plan.x_src]
        for ik in range(len(plan.keys)):
            ni, nr, nc = int(plan.ni[ik]), int(plan.nrows[ik]), int(plan.ncols[ik])
            if nr == 0 or nc == 0:
                continue
            xm = Xmat[int(plan.offX[ik]):int(plan.offX[ik + 1])].view(ni, nr)
            ym = Ymat[int(plan.offY[ik]):int(plan.offY[ik + 1])].view(nr, nc)
            F[int(plan.offF[ik]):int(plan.offF[ik + 1])] += sign * (xm @ ym).reshape(-1)
    hX, hY = _sign(X), _sign(Y)
    j2 = ms.j2
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb != chk or chb not in plan.gath:
            continue
        tbc = ms.channels[chb]
        P, Q = tbc.p, tbc.q
        (i1, m1), (i2, m2) = plan.gath[chb]
        phase = config.to_device(np.where(((j2[P] + j2[Q]) // 2 - tbc.J) % 2 == 0, 1.0, -1.0))
        G = phase[:, None] * F[i1] * m1 - F[i2] * m2
        norm = config.to_device(1.0 / np.sqrt(np.where(P == Q, 2.0, 1.0)))
        z = -(G - hX * hY * G.T) * norm[:, None] * norm[None, :]
        Z.two.block(ib).add_(z)


def comm332_ppph_hhhpss(X, Y, Z):
    """Z_ijkl += sum_{abc d J3} (2J3+1)/(2J+1) (nbar_abc n_d - n_abc nbar_d) s_abc/6
                 [hY X_{(ij)d,abc} Y_{(kl)d,abc} - hX Y_{(ij)d,abc} X_{(kl)d,abc}]   (1/sqrt2 for i == j, k == l):
    the pairs of X3 and Y3 connected by three lines and the spectator d."""
    if X.reduced or Y.reduced:
        raise ValueError("comm332_ppph_hhhpss with reduced matrix elements")
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    ms = Z.ms
    n = ms.occ
    sp = X3.space
    occ = _channel_occ(sp)
    tpo = _two_plus_one(sp)
    hX, hY = _sign(X), _sign(Y)
    D = {}
    for c3 in sp.channels:
        x, y = X3.get_block(c3.index, c3.index), Y3.get_block(c3.index, c3.index)
        if x is None or y is None:
            continue
        O, U, S = occ.O[c3.index], occ.U[c3.index], occ.S[c3.index]
        for ch2, I, n2, R in tpo.groups[c3.index]:
            tbc = ms.channels[ch2]
            nd = config.to_device(n[I])[:, None]
            f = U[None, :] * nd - O[None, :] * (1 - nd)                  # (d, abc)
            f = torch.where(torch.abs(f) < 1e-6, 0.0, f) * S[None, :] * ((c3.twoJ + 1) / (2 * tbc.J + 1) / 6.0)
            if not torch.any(f != 0):
                continue
            ni = len(I)
            AX = torch.sparse.mm(R, x).view(ni, n2, -1)                  # <(ij) d| X3 |abc>
            AY = torch.sparse.mm(R, y).view(ni, n2, -1)
            z = hY * torch.bmm(AX, (AY * f[:, None, :]).transpose(1, 2)).sum(0)
            z = z - hX * torch.bmm(AY, (AX * f[:, None, :]).transpose(1, 2)).sum(0)
            D[ch2] = D[ch2] + z if ch2 in D else z
    hZ = _sign(Z)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb != chk or chb not in D:
            continue
        tbc = ms.channels[chb]
        norm = config.to_device(np.where(tbc.p == tbc.q, 1.0 / np.sqrt(2.0), 1.0))
        z = D[chb] * norm[:, None] * norm[None, :]
        U_ = torch.triu(z)                                               # AddToTBME for iket >= ibra
        Z.two.block(ib).add_(U_ + hZ * torch.triu(z, diagonal=1).T)


class _OrderedPairs:
    """Ordered pairs (x, y) of the orbits in the three-body emax, per particle-hole channel (Jph, parity, |Tz|):
    lut[ich, x, y] = local index (-1 if absent), size[ich]; ich = (2 Jph + parity) * 2 + |Tz|."""

    def __init__(self, space):
        ms = space.ms
        e = 2 * ms.n + ms.l
        orbs = [o for o in range(ms.norbits) if e[o] <= space.emax_3body]
        nJ = ms.one_body_jmax + 1
        self.lut = -np.ones((4 * nJ, ms.norbits, ms.norbits), dtype=np.int64)
        self.size = np.zeros(4 * nJ, dtype=np.int64)
        for x in orbs:
            for y in orbs:
                par = (ms.l[x] + ms.l[y]) % 2
                Tz = abs(int(ms.tz2[x]) - int(ms.tz2[y])) // 2
                for Jph in range(abs(int(ms.j2[x]) - int(ms.j2[y])) // 2, (int(ms.j2[x]) + int(ms.j2[y])) // 2 + 1):
                    ich = self.index(Jph, par, Tz)
                    self.lut[ich, x, y] = self.size[ich]
                    self.size[ich] += 1
        self.offsets = np.concatenate([[0], np.cumsum(self.size ** 2)])
        self.pairs = []
        for ich in range(len(self.size)):
            xs, ys = np.nonzero(self.lut[ich] >= 0)
            order = np.argsort(self.lut[ich][xs, ys])
            self.pairs.append((xs[order], ys[order]))

    @staticmethod
    def index(Jph, par, Tz):
        return (2 * Jph + par) * 2 + Tz


def _ordered_pairs(space):
    key = ("3b_ordered_pairs", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _OrderedPairs(space)
    return ms.cache[key]


def _groups_by_channel(space):
    """ch2 -> {three-body channel index: group} for the "2+1" groups."""
    key = ("3b_2p1_by_ch2", id(space))
    ms = space.ms
    if key not in ms.cache:
        by = {}
        for c3, groups in zip(space.channels, _two_plus_one(space).groups):
            for g in groups:
                by.setdefault(g[0], {})[c3.index] = g
        ms.cache[key] = by
    return ms.cache[key]


def comm332_pphhss(X, Y, Z):
    """Z_ijkl += the pp-hh part of [X3, Y3]_2b (two lines in each direction plus one spectator on each side),
    through the particle-hole recoupled products
      Zb[(x,y),(u,v)] = sum_{ab cd} Xb[(x,y), abcd] Yb[abcd, (u,v)],
      Xb[(x,y), abcd] = sum_J3 (2J3+1) (-1)^(jx+J3) {Jcd Jab Jph; jx jy J3} <(ab)Jab x; J3| X3 |(cd)Jcd y; J3>,
      Yb[abcd, (u,v)] = sum_J3 (2J3+1) (-1)^(ju+J3) {Jcd Jab Jph; ju jv J3} <(cd) v| Y3 |(ab) u>
                        (nbar_a nbar_b n_c n_d - n_a n_b nbar_c nbar_d) (1/2 for a == b) (1/2 for c == d),
    over ordered pairs (x, y) (the four Z_bar matrices of imsrg++), then recoupled back to <ij|Z|kl>."""
    if X.reduced or Y.reduced:
        raise ValueError("comm332_pphhss with reduced matrix elements")
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    ms = Z.ms
    n = ms.occ
    sp = X3.space
    opairs = _ordered_pairs(sp)
    j2, l, tz2 = ms.j2, ms.l, ms.tz2
    plan = _ph_plan(sp, "pphh")
    xb = plan.forward.apply(_flat_2p1(X3, sp))
    yb = plan.forward.apply(_flat_2p1(Y3, sp, transpose=True))       # <(cd) y| Y3 |(ab) x>
    parts = []
    for ich in range(plan.nich):
        m, K = int(opairs.size[ich]), int(plan.K[ich])
        if m == 0:
            continue
        if K == 0:
            parts.append(torch.zeros(m * m, dtype=config.DTYPE, device=config.device))
            continue
        o = int(plan.offT[ich])
        xm, ym = xb[o:o + m * K].view(m, K), yb[o:o + m * K].view(m, K)
        parts.append((xm @ (ym * plan.occ[ich][None, :]).T).reshape(-1))
    Zb = torch.cat(parts) if parts else torch.zeros(0, dtype=config.DTYPE, device=config.device)
    # recouple back: Z_ijkl for iket >= ibra
    six = sp.sixj
    hZ = _sign(Z)
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb != chk:
            continue
        tbc = ms.channels[chb]
        nk = tbc.nkets
        if nk == 0:
            continue
        J = tbc.J
        P, Q = tbc.p, tbc.q
        i, j = P[:, None], Q[:, None]
        k, l_ = P[None, :], Q[None, :]
        ph_ij = np.where(((j2[P] + j2[Q]) // 2 - J) % 2 == 0, 1.0, -1.0)
        ph = ph_ij[:, None] * ph_ij[None, :]
        acc = torch.zeros((nk, nk), dtype=config.DTYPE, device=config.device)
        for (a1, a2, b1, b2, c1, c2, d1, d2, s1, s2, sign, f1, f2) in (
                (i, l_, k, j, j, k, l_, i, i, j, -1.0, None, ph),
                (j, l_, k, i, i, k, l_, j, j, i, 1.0, ph_ij[:, None], ph_ij[None, :])):
            par = (l[a1] + l[a2]) % 2
            Tz = np.abs(tz2[a1] - tz2[a2]) // 2
            for Jph in range(0, ms.one_body_jmax + 1):
                ich = opairs.index(Jph, par, Tz)
                r1, c1_ = opairs.lut[ich, a1, a2], opairs.lut[ich, b1, b2]
                r2, c2_ = opairs.lut[ich, c1, c2], opairs.lut[ich, d1, d2]
                sz = opairs.size[ich]
                off = opairs.offsets[ich]
                ok1 = (r1 >= 0) & (c1_ >= 0)
                ok2 = (r2 >= 0) & (c2_ >= 0)
                if not (ok1.any() or ok2.any()):
                    continue
                s6 = six.t_np[six.index((j2[s1] - 1) // 2, (j2[s2] - 1) // 2, J, (j2[k] - 1) // 2, (j2[l_] - 1) // 2, Jph)]
                if not np.any(s6 != 0):
                    continue
                v1 = Zb[config.to_index(np.where(ok1, off + r1 * sz + c1_, 0))] * config.to_device(ok1.astype(float))
                v2 = Zb[config.to_index(np.where(ok2, off + r2 * sz + c2_, 0))] * config.to_device(ok2.astype(float))
                if sign < 0:      # (2Jph+1) {ji jj J; jk jl Jph} (Zb[il,kj] + ph_ij ph_kl Zb[jk,li])
                    t = v1 + config.to_device(f2) * v2
                    acc += config.to_device((2 * Jph + 1) * s6) * t
                else:             # - (2Jph+1) {jj ji J; jk jl Jph} (ph_ij Zb[jl,ki] + ph_kl Zb[ik,lj])
                    t = config.to_device(f1) * v1 + config.to_device(f2) * v2
                    acc -= config.to_device((2 * Jph + 1) * s6) * t
        norm = config.to_device(1.0 / np.sqrt(np.where(P == Q, 2.0, 1.0)))
        acc = acc * norm[:, None] * norm[None, :]
        Z.two.block(ib).add_(torch.triu(acc) + hZ * torch.triu(acc, diagonal=1).T)


def _pandya_bar(OP, sp, opairs, ich, Jph):
    """Xbar[(x,y),(a,b)] = - sum_J' (2J'+1) {jx jy Jph; ja jb J'} X^J'_{xb,ay} (unnormalized) over the ordered pairs
    of the particle-hole channel ich."""
    from ..kernels import tbme_flat_index
    ms = sp.ms
    j2 = ms.j2
    six = sp.sixj
    P, Q = opairs.pairs[ich]
    m = len(P)
    out = torch.zeros((m, m), dtype=config.DTYPE, device=config.device)
    if m == 0:
        return out
    x, y = np.broadcast_to(P[:, None], (m, m)), np.broadcast_to(Q[:, None], (m, m))
    a, b = np.broadcast_to(P[None, :], (m, m)), np.broadcast_to(Q[None, :], (m, m))
    hx = (j2 - 1) // 2
    unnorm = np.where(x == b, np.sqrt(2.0), 1.0) * np.where(a == y, np.sqrt(2.0), 1.0)
    for Jp in range(ms.Jmax + 1):
        s6 = six.t_np[six.index(hx[x], hx[y], Jph, hx[a], hx[b], Jp)]
        if not np.any(s6 != 0):
            continue
        flat, fac, _, valid = tbme_flat_index(OP.layout, Jp, Jp, x, b, a, y)
        w = np.where(valid, -(2 * Jp + 1) * s6 * fac * unnorm, 0.0)
        if not np.any(w != 0):
            continue
        out += config.to_device(w) * OP.two.data[config.to_index(flat)]
    return out


class _Antisym3:
    """P(ij/k) on the "2+1" states: per three-body channel and two-body channel, the sparse map P (n3 x nI*n2) with
    z_sorted = sum P W P^T for W in the "2+1" basis |(I1 I2)J12, I3; J> (rows (I3, I1I2)), from the three terms
    (ij k), (kj i), (ik j) of imsrg++ (comm233_phss)."""

    def __init__(self, space):
        ms = space.ms
        j2 = ms.j2
        hx = (j2 - 1) // 2
        six = space.sixj
        by = _groups_by_channel(space)
        posI = {}
        for ch2, d in by.items():
            for c3i, (_, I, n2, _) in d.items():
                arr = -np.ones(ms.norbits, dtype=np.int64)
                arr[I] = np.arange(len(I))
                posI[(c3i, ch2)] = (arr, n2)
        self.P = {}
        for c3 in space.channels:
            iJ = (c3.twoJ - 1) // 2
            entries = {}
            for s in range(c3.nkets):
                l, m, n, J2 = int(c3.p[s]), int(c3.q[s]), int(c3.r[s]), int(c3.Jpq[s])
                terms = [((l, m, n), J2, 1.0)]
                for J2p in range(max(abs(j2[n] - j2[m]), abs(c3.twoJ - j2[l])) // 2,
                                 min(j2[n] + j2[m], c3.twoJ + j2[l]) // 2 + 1):
                    terms.append(((n, m, l), J2p, np.sqrt((2 * J2 + 1) * (2 * J2p + 1))
                                  * six.t_np[six.index(hx[l], hx[m], J2, hx[n], iJ, J2p)]))
                for J2p in range(max(abs(j2[l] - j2[n]), abs(c3.twoJ - j2[m])) // 2,
                                 min(j2[l] + j2[n], c3.twoJ + j2[m]) // 2 + 1):
                    ph = -1.0 if ((j2[m] + j2[n]) // 2 + J2 + J2p) % 2 == 0 else 1.0
                    terms.append(((l, n, m), J2p, ph * np.sqrt((2 * J2 + 1) * (2 * J2p + 1))
                                  * six.t_np[six.index(hx[m], hx[l], J2, hx[n], iJ, J2p)]))
                for (I1, I2, I3), J12, coef in terms:
                    if (I1 == I2 and J12 % 2) or coef == 0:
                        continue
                    lo, hi = min(I1, I2), max(I1, I2)
                    if I1 > I2:
                        coef *= -1.0 if ((j2[I1] + j2[I2]) // 2 - J12) % 2 == 0 else 1.0
                    loc = int(ms.ket_local[J12, lo, hi])
                    if loc < 0:
                        continue
                    ch2 = int(ms.pair_channel(J12, lo, hi))
                    arr, n2 = posI[(c3.index, ch2)]
                    e = entries.setdefault(ch2, ([], [], []))
                    e[0].append(s); e[1].append(int(arr[I3]) * n2 + loc); e[2].append(coef)
            for ch2, (rows, cols, vals) in entries.items():
                arr, n2 = posI[(c3.index, ch2)]
                nI = int((arr >= 0).sum())
                idx = torch.stack([config.to_index(rows), config.to_index(cols)])
                self.P[(c3.index, ch2)] = torch.sparse_coo_tensor(idx, config.to_device(vals),
                                                                  (c3.nkets, nI * n2)).coalesce()


def _antisym3(space):
    key = ("3b_antisym_2p1", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Antisym3(space)
    return ms.cache[key]


def comm233_phss(X, Y, Z):
    """Z3 += P(ij/k) P(lm/n) sum_ab (n_a - n_b) [X_{bk,an} Y_{ija,lmb} - Y_{bk,an} X_{ija,lmb}] (the particle-hole
    ring of a two-body and a three-body operator), through the particle-hole channels Jph:
      Zbar[(k,n), (ij)(lm)] = sum_(a,b) Xbar2[(k,n),(a,b)] (n_a - n_b) Ybar3[(a,b), (ij)(lm)] - (X <-> Y),
      Ybar3[(a,b), (ij)(lm)] = - sum_J3 (-1)^(ja+J3) (2J3+1) {Jij Jlm Jph; jb ja J3} <(ij) a| Y3 |(lm) b>,
      W[(ij) k, (lm) n; J] = sum_Jph (-1)^(J+jk) (2Jph+1) {Jij Jlm Jph; jn jk J} Zbar[(k,n), (ij)(lm)],
    then antisymmetrized with the three terms of P(ij/k) on each side."""
    if X.reduced or Y.reduced:
        raise ValueError("comm233_phss with reduced matrix elements")
    X3, Y3 = _three(X), _three(Y)
    terms = [(OP2, T3, sign) for OP2, T3, sign in ((X, Y3, 1.0), (Y, X3, -1.0)) if T3 is not None]
    if not terms:
        return
    ms = Z.ms
    n = ms.occ
    Z3 = Z.allocate_three()
    sp = Z3.space
    opairs = _ordered_pairs(sp)
    plan = _ph_plan(sp, "phss")
    tb = [plan.forward.apply(_flat_2p1(T3, sp)) for _, T3, _ in terms]
    parts = []
    for ich in range(plan.nich):
        m, K = int(opairs.size[ich]), int(plan.K[ich])
        if m == 0 or K == 0:
            continue
        o = int(plan.offT[ich])
        P, Q = opairs.pairs[ich]
        dn = n[P] - n[Q]
        dn = config.to_device(np.where(np.abs(dn) < 1e-6, 0.0, dn))
        z = None
        for (OP2, _, sign), t in zip(terms, tb):
            xbar = _pandya_bar(OP2, sp, opairs, ich, ich // 4) * dn[None, :]
            v = sign * (xbar @ t[o:o + m * K].view(m, K))
            z = v if z is None else z + v
        parts.append(z.reshape(-1))
    zbar = torch.cat(parts) if parts else torch.zeros(0, dtype=config.DTYPE, device=config.device)
    _apply_antisym(Z3, plan.back.apply(zbar), sp, _sign(Z), upper=True)


class _PPHSpace:
    """Particle-particle-hole channels phi = (2Jph, parity, 2Tz) of comm333_pph_hhpss: states |(ij)Jij, n^-1; Jph>
    with parity l_n + pi_ij and 2Tz = 2 Tz_ij - tz_n (n in the three-body emax).  The rows of a channel are blocks
    per two-body channel ch, ordered (n, ket); cols are the subset with a nonzero occupation
    n_i n_j nbar_n + nbar_i nbar_j n_n (1/2 for i == j)."""

    def __init__(self, space):
        ms = space.ms
        e = 2 * ms.n + ms.l
        occ = ms.occ
        self.orbs = np.array([o for o in range(ms.norbits) if e[o] <= space.emax_3body], dtype=np.int64)
        o = self.orbs
        self.channels = {}       # phi -> dict(rows=int, blocks={ch: (off, N, posN)}, cols=int, colidx={ch: array})
        for twoJ in range(1, space.twoJ_pph + 1, 2):
            for par in (0, 1):
                for twoTz in (-3, -1, 1, 3):
                    blocks, colidx, occs = {}, {}, []
                    nrow = ncol = 0
                    for ch, tbc in enumerate(ms.channels):
                        if tbc.nkets == 0:
                            continue
                        sel = ((ms.l[o] + tbc.parity) % 2 == par) & (2 * tbc.Tz - ms.tz2[o] == twoTz) \
                            & (np.abs(2 * tbc.J - ms.j2[o]) <= twoJ) & (twoJ <= 2 * tbc.J + ms.j2[o])
                        N = o[sel]
                        if len(N) == 0:
                            continue
                        posN = -np.ones(ms.norbits, dtype=np.int64)
                        posN[N] = np.arange(len(N))
                        blocks[ch] = (nrow, N, posN)
                        nrow += len(N) * tbc.nkets
                        na, nb = occ[tbc.p][None, :], occ[tbc.q][None, :]
                        nn = occ[N][:, None]
                        f = na * nb * (1 - nn) + (1 - na) * (1 - nb) * nn
                        f = f * np.where(tbc.p == tbc.q, 0.5, 1.0)[None, :]
                        keep = np.abs(f) > 1e-8                                       # (n, ket)
                        ci = -np.ones(keep.shape, dtype=np.int64)
                        ci[keep] = ncol + np.arange(int(keep.sum()))
                        ncol += int(keep.sum())
                        colidx[ch] = ci
                        occs.append(f[keep])
                    if nrow and ncol:
                        self.channels[(twoJ, par, twoTz)] = dict(rows=nrow, blocks=blocks, cols=ncol, colidx=colidx,
                                                                 occ=config.to_device(np.concatenate(occs)))


def _pph_space(space):
    key = ("3b_pph_space", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _PPHSpace(space)
    return ms.cache[key]


class _Flat2p1:
    """Layout of the concatenated "2+1" matrices R T3 R^T of all three-body channels (_flat_2p1):
    off3[c3] = offset of the n21 x n21 block of channel c3, goff[(c3, ch2)] = row offset of a group."""

    def __init__(self, space):
        st = _stacked2p1(space)
        self.n21 = np.array([int(o[-1]) for o in st.offsets], dtype=np.int64)
        self.off3 = np.concatenate([[0], np.cumsum(self.n21 ** 2)])
        self.goff = {}
        for c3, groups, offs in zip(space.channels, _two_plus_one(space).groups, st.offsets):
            for (ch2, _, _, _), o in zip(groups, offs[:-1]):
                self.goff[(c3.index, ch2)] = int(o)

    def rows(self, c3i, ch2, pos, n2):
        """Stacked "2+1" row of (spectator position pos, ket) of the group ch2: array (len(pos), n2)."""
        return self.goff[(c3i, ch2)] + np.asarray(pos)[:, None] * n2 + np.arange(n2)[None, :]


def _flat2p1(space):
    key = ("3b_flat2p1", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Flat2p1(space)
    return ms.cache[key]


def _flat_2p1(T3, space, transpose=False):
    """All the "2+1" matrices R T3 R^T (or R T3^T R^T), flattened and concatenated (layout _Flat2p1)."""
    st = _stacked2p1(space)
    parts = []
    for c3 in space.channels:
        R = st.R[c3.index]
        if R is None:
            continue
        m = T3.get_block(c3.index, c3.index)
        if transpose:
            m = m.T.contiguous()
        parts.append(_rmr(R, m).reshape(-1))
    if not parts:
        return torch.zeros(0, dtype=config.DTYPE, device=config.device)
    return torch.cat(parts)


class _Antisym3All:
    """The P(ij/k) maps of _Antisym3 stacked per three-body channel in the "2+1" row order (n3 x n21)."""

    def __init__(self, space):
        asym = _antisym3(space)
        fl = _flat2p1(space)
        self.P = []
        for c3, groups in zip(space.channels, _two_plus_one(space).groups):
            idx, val = [], []
            for ch2, _, _, _ in groups:
                P = asym.P.get((c3.index, ch2))
                if P is None:
                    continue
                i = P.indices().clone()
                i[1] += fl.goff[(c3.index, ch2)]
                idx.append(i)
                val.append(P.values())
            n21 = int(fl.n21[c3.index])
            if not idx:
                self.P.append(None)
                continue
            self.P.append(torch.sparse_coo_tensor(torch.cat(idx, 1), torch.cat(val), (c3.nkets, n21)).coalesce())


def _antisym3_all(space):
    key = ("3b_antisym_all", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Antisym3All(space)
    return ms.cache[key]


def _apply_antisym(Z3, Wflat, space, hZ, upper):
    """Z3 += P W P^T per three-body channel, W the "2+1" matrices in Wflat (layout _Flat2p1); the C++ loops fill the
    lower (upper=False) or upper (upper=True) triangle, mirrored with hZ."""
    fl = _flat2p1(space)
    A = _antisym3_all(space)
    for ib, (chb, chk) in enumerate(Z3.layout.blocks):
        P = A.P[chb]
        if P is None:
            continue
        n21 = int(fl.n21[chb])
        W = Wflat[int(fl.off3[chb]):int(fl.off3[chb + 1])].view(n21, n21)
        PW = torch.sparse.mm(P, W)
        z = torch.sparse.mm(P, PW.T.contiguous()).T
        _add_three_lower(Z3, ib, hZ * z.T if upper else z, hZ)


class _Plan:
    """out[dst] += w * src_vector[src] (index_add), from lists of numpy pieces."""

    def __init__(self, src, dst, w, size):
        cat = (lambda x: np.concatenate(x) if x else np.zeros(0))
        self.src = config.to_index(cat(src).astype(np.int64))
        self.dst = config.to_index(cat(dst).astype(np.int64))
        self.w = config.to_device(cat(w))
        self.size = int(size)

    def apply(self, v, out=None):
        if out is None:
            out = torch.zeros(self.size, dtype=config.DTYPE, device=config.device)
        out.index_add_(0, self.dst, self.w * v[self.src])
        return out


class _PHPlan:
    """Particle-hole recoupling of the "2+1" matrices onto the ordered pairs (x, y) of the channels
    ich = (Jph, parity, |Tz|) (_OrderedPairs):
      T_ich[(x,y), (A B)] = s sum_J3 (2J3+1) (-1)^(jx+J3) {J_B J_A Jph; jx jy J3} <(A)J_A x; J3| T3 |(B)J_B y; J3>
    with A a ket of the two-body channel ch_x, B of ch_y.  The columns of a channel are blocks (ch_x, ch_y) of the
    pairs (A, B): all of them for kind 'phss' (s = -1), those with a nonzero pp-hh occupation for 'pphh' (s = 1,
    occupation in self.occ).  For 'phss' also the back recoupling
      W[(k, A), (n, B); J] = sum_Jph (2Jph+1) (-1)^(J+jk) {J_B J_A Jph; jk jn J} Zbar_ich[(k,n), (A B)]."""

    def __init__(self, space, kind):
        ms = space.ms
        n = ms.occ
        opairs = _ordered_pairs(space)
        by = _groups_by_channel(space)
        fl = _flat2p1(space)
        six6 = space.sixj_ph
        j2 = ms.j2
        hx = (j2 - 1) // 2
        sgn = -1.0 if kind == "phss" else 1.0
        nich = len(opairs.size)
        chans = [ch for ch in range(len(ms.channels)) if ch in by]
        self.K = np.zeros(nich, dtype=np.int64)
        blocks, sel = {}, {}
        occ_parts = [[] for _ in range(nich)]
        for ch_x in chans:
            tx = ms.channels[ch_x]
            for ch_y in chans:
                ty = ms.channels[ch_y]
                Tz = abs(ty.Tz - tx.Tz)
                if Tz > 1 or not any(c3i in by[ch_y] for c3i in by[ch_x]):
                    continue
                par = (tx.parity + ty.parity) % 2
                if kind == "pphh":
                    na, nb, nc, nd = n[tx.p], n[tx.q], n[ty.p], n[ty.q]
                    A = np.where((na * nb >= 1e-8) | ((1 - na) * (1 - nb) >= 1e-8))[0]
                    occ = ((1 - na[A]) * (1 - nb[A]))[:, None] * (nc * nd)[None, :] \
                        - (na[A] * nb[A])[:, None] * ((1 - nc) * (1 - nd))[None, :]
                    occ = np.where(np.abs(occ) < 1e-6, 0.0, occ)
                    occ = occ * np.where(tx.p[A] == tx.q[A], 0.5, 1.0)[:, None] \
                        * np.where(ty.p == ty.q, 0.5, 1.0)[None, :]
                    rok, cok = np.any(occ != 0, axis=1), np.any(occ != 0, axis=0)
                    if not rok.any():
                        continue
                    Ar, C = A[rok], np.where(cok)[0]
                    occ = occ[rok][:, C].reshape(-1)
                else:
                    Ar, C, occ = np.arange(tx.nkets), np.arange(ty.nkets), None
                sel[(ch_x, ch_y)] = (Ar, C)
                for Jph in range(abs(tx.J - ty.J), min(tx.J + ty.J, ms.one_body_jmax) + 1):
                    ich = opairs.index(Jph, par, Tz)
                    if opairs.size[ich] == 0:
                        continue
                    blocks.setdefault((ch_x, ch_y), {})[ich] = int(self.K[ich])
                    self.K[ich] += len(Ar) * len(C)
                    if occ is not None:
                        occ_parts[ich].append(occ)
        self.offT = np.concatenate([[0], np.cumsum(opairs.size * self.K)])
        self.occ = [config.to_device(np.concatenate(o)) if o else None for o in occ_parts]
        fsrc, fdst, fw, bw = [], [], [], []
        for (ch_x, ch_y), cols in blocks.items():
            tx, ty = ms.channels[ch_x], ms.channels[ch_y]
            Ar, C = sel[(ch_x, ch_y)]
            nA, nC = len(Ar), len(C)
            for c3i in by[ch_x]:
                if c3i not in by[ch_y]:
                    continue
                c3 = space.channels[c3i]
                _, I1, nx, _ = by[ch_x][c3i]
                _, I2, ny, _ = by[ch_y][c3i]
                iJ3 = (c3.twoJ - 1) // 2
                n21 = int(fl.n21[c3i])
                r21 = fl.rows(c3i, ch_x, np.arange(len(I1)), nx)[:, Ar]       # (I1, nA)
                c21 = fl.rows(c3i, ch_y, np.arange(len(I2)), ny)[:, C]        # (I2, nC)
                phx = np.where(((j2[I1] + c3.twoJ) // 2) % 2 == 0, 1.0, -1.0)
                for ich, coff in cols.items():
                    Jph = ich // 4
                    rows = opairs.lut[ich][I1[:, None], I2[None, :]]
                    s6 = six6.t_np[six6.index(ty.J, tx.J, Jph, hx[I1][:, None], hx[I2][None, :], iJ3)]
                    w = sgn * (c3.twoJ + 1) * phx[:, None] * s6
                    ok = (rows >= 0) & (w != 0)
                    if not ok.any():
                        continue
                    xi, yi = np.nonzero(ok)
                    src = fl.off3[c3i] + r21[xi][:, :, None] * n21 + c21[yi][:, None, :]
                    dst = (self.offT[ich] + rows[xi, yi][:, None, None] * self.K[ich] + coff
                           + np.arange(nA)[None, :, None] * nC + np.arange(nC)[None, None, :])
                    wk = np.broadcast_to(w[xi, yi][:, None, None], src.shape)
                    fsrc.append(src.reshape(-1)); fdst.append(dst.reshape(-1)); fw.append(wk.reshape(-1))
                    bw.append((wk * ((2 * Jph + 1) / (sgn * (c3.twoJ + 1)))).reshape(-1))
        self.forward = _Plan(fsrc, fdst, fw, int(self.offT[-1]))
        self.back = _Plan(fdst, fsrc, bw, int(fl.off3[-1])) if kind == "phss" else None
        self.nich = nich


def _ph_plan(space, kind):
    key = ("3b_ph_plan", kind, id(space))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _PHPlan(space, kind)
    return ms.occ_cache[key]


class _PPHPlan:
    """Precomputed recouplings of comm333_pph_hhpss between the "2+1" matrices and the pph channels:
    forward: M[(c, ij), (n, ab)] -> Tbar_phi[(ij) n, (ab) c] (cols with a nonzero occupation), weight
    (2J'+1) {jn Jph Jij; jc J' Jab}; back: zbar_phi[(ij) n, (lm) k] -> W[(k, ij), (n, lm)], weight
    (2Jph+1) {jk J Jij; jn Jph Jlm}."""

    def __init__(self, space):
        ms = space.ms
        pph = _pph_space(space)
        six = space.sixj_big
        by = _groups_by_channel(space)
        fl = _flat2p1(space)
        j2 = ms.j2
        hx = (j2 - 1) // 2
        self.phis = list(pph.channels)
        self.offB, self.offZ = {}, {}
        ob = oz = 0
        for phi in self.phis:
            d = pph.channels[phi]
            self.offB[phi], self.offZ[phi] = ob, oz
            ob += d["rows"] * d["cols"]
            oz += d["rows"] * d["rows"]
        fsrc, fdst, fw, bsrc, bdst, bw = [], [], [], [], [], []
        chans = [ch for ch in range(len(ms.channels)) if ch in by]
        for ch_x in chans:
            tx = ms.channels[ch_x]
            for ch_y in chans:
                ty = ms.channels[ch_y]
                for c3i in by[ch_x]:
                    if c3i not in by[ch_y]:
                        continue
                    c3 = space.channels[c3i]
                    _, I1, nx, _ = by[ch_x][c3i]                 # bra spectator (c forward, k back)
                    _, I2, ny, _ = by[ch_y][c3i]                 # ket spectator (n)
                    par = int((ms.l[I2[0]] + tx.parity) % 2)
                    twoTz = int(2 * tx.Tz - ms.tz2[I2[0]])
                    iJ = (c3.twoJ - 1) // 2
                    n21 = int(fl.n21[c3i])
                    r21 = fl.rows(c3i, ch_x, np.arange(len(I1)), nx)      # (I1, nx)
                    c21 = fl.rows(c3i, ch_y, np.arange(len(I2)), ny)      # (I2, ny)
                    for twoJph in range(1, space.twoJ_pph + 1, 2):
                        phi = (twoJph, par, twoTz)
                        d = pph.channels.get(phi)
                        if d is None or ch_x not in d["blocks"] or ch_y not in d["blocks"]:
                            continue
                        offx, _, posx = d["blocks"][ch_x]
                        offy, _, posy = d["blocks"][ch_y]
                        pn = posx[I2]                              # n as the spectator of the (ij) row
                        pc = posy[I1]                              # c (k) as the spectator of the (ab) column
                        okn, okc = pn >= 0, pc >= 0
                        if not (okn.any() and okc.any()):
                            continue
                        # forward: weight (n, c)
                        wf = (c3.twoJ + 1) * six.t_np[six.index(hx[I2][:, None], (twoJph - 1) // 2, tx.J,
                                                                hx[I1][None, :], iJ, ty.J)]
                        # back: weight (k, n) = (2Jph+1) {jk J Jij; jn Jph Jlm}
                        wb = (twoJph + 1) * six.t_np[six.index(hx[I1][:, None], iJ, tx.J, hx[I2][None, :],
                                                               (twoJph - 1) // 2, ty.J)]
                        nsel, csel = np.where(okn)[0], np.where(okc)[0]
                        rowphi = offx + pn[nsel][:, None] * nx + np.arange(nx)[None, :]     # (n, ij)
                        colrow = offy + pc[csel][:, None] * ny + np.arange(ny)[None, :]     # (c, ab) as a row index
                        # forward: src M[(c, ij), (n, ab)], dst Tbar[(ij) n, (ab) c] for occupied columns
                        ci = d["colidx"][ch_y][pc[csel]]                                    # (c, ab) -> col
                        if (ci >= 0).any():
                            src = (fl.off3[c3i] + r21[csel][:, :, None, None] * n21
                                   + c21[nsel][None, None, :, :])                           # (c, ij, n, ab)
                            dst = (self.offB[phi] + rowphi.T[None, :, :, None] * d["cols"]
                                   + ci[:, None, None, :])                                  # (c, ij, n, ab)
                            w = np.broadcast_to(wf[np.ix_(nsel, csel)].T[:, None, :, None], src.shape)
                            m = np.broadcast_to((ci >= 0)[:, None, None, :], src.shape) & (w != 0)
                            fsrc.append(src[m]); fdst.append(dst[m]); fw.append(w[m])
                        # back: src zbar[(ij) n, (lm) k], dst W[(k, ij), (n, lm)]
                        src = (self.offZ[phi] + rowphi.T[None, :, :, None] * d["rows"]
                               + colrow[:, None, None, :])                                  # (k, ij, n, lm)
                        dst = (fl.off3[c3i] + r21[csel][:, :, None, None] * n21 + c21[nsel][None, None, :, :])
                        w = np.broadcast_to(wb[np.ix_(csel, nsel)][:, None, :, None], src.shape)
                        m = w != 0
                        bsrc.append(src[m]); bdst.append(dst[m]); bw.append(w[m])
        self.forward = _Plan(fsrc, fdst, fw, ob)
        self.back = _Plan(bsrc, bdst, bw, int(fl.off3[-1]))


def _pph_plan(space):
    key = ("3b_pph_plan", id(space))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _PPHPlan(space)
    return ms.occ_cache[key]


def comm333_pph_hhpss(X, Y, Z):
    """Z3 += the pph/hhp part of [X3, Y3]_3b (two lines one way, one line the other), through the pph channels:
      Xbar[(ij) n, (ab) c] = sum_J' (2J'+1) {jn Jph Jij; jc J' Jab} <(ij)Jij c; J'| X3 |(ab)Jab n; J'>,
      zbar = hY Xbar occ Ybar^T - hX hY (...)^T,
      W[(ij) k, (lm) n; J] = sum_Jph (2Jph+1) {jk J Jij; jn Jph Jlm} zbar[(ij) n, (lm) k],
    then antisymmetrized with P(ij/k) P(lm/n) (the three terms of imsrg++ on each side)."""
    if X.reduced or Y.reduced:
        raise ValueError("comm333_pph_hhpss with reduced matrix elements")
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    pph = _pph_space(sp)
    plan = _pph_plan(sp)
    hX, hY = _sign(X), _sign(Y)
    xb = plan.forward.apply(_flat_2p1(X3, sp))
    yb = plan.forward.apply(_flat_2p1(Y3, sp))
    zparts = []
    for phi in plan.phis:
        d = pph.channels[phi]
        r, c = d["rows"], d["cols"]
        o = plan.offB[phi]
        xm, ym = xb[o:o + r * c].view(r, c), yb[o:o + r * c].view(r, c)
        z = hY * (xm * d["occ"][None, :]) @ ym.T
        zparts.append((z - hX * hY * z.T).reshape(-1))
    zbar = torch.cat(zparts) if zparts else torch.zeros(0, dtype=config.DTYPE, device=config.device)
    _apply_antisym(Z3, plan.back.apply(zbar), sp, _sign(Z), upper=False)


def _rmr2(R1, M, R2):
    """R1 M R2^T for sparse R1, R2 and a dense M."""
    RM = torch.sparse.mm(R1, M)
    return torch.sparse.mm(R2, RM.T.contiguous()).T


# ----------------------------------------------------------------------------- 3-body outputs

def _add_three_lower(Z3, ib, z, hZ):
    """Z3 block += z for ket <= bra (AddToME_pn_ch on the stored triangle) and its mirror with hZ."""
    blk = Z3.block(ib)
    L = torch.tril(z)
    if hZ == -1:
        L = L - torch.diag(torch.diagonal(L))        # anti-hermitian: the diagonal reads as zero in imsrg++
    blk += L + hZ * torch.tril(z, diagonal=-1).T


class _Plan223:
    """The terms of [X2, Y2]_3b (solver.triples.w_block_terms) for the lower triangle of every diagonal block of the
    three-body storage, concatenated: Z3.data[dst] += w (X[x6a] Y[r3a] - Y[x6a] X[r3a])."""

    def __init__(self, space, layout2, layout3):
        from ..solver.triples import w_block_terms
        parts = []
        for ib, (chb, chk) in enumerate(layout3.blocks):
            if chb != chk:
                continue
            c = space.channels[chb]
            states = (c.p, c.q, c.r, c.Jpq)
            off = int(layout3.offsets[ib])
            for x6a, r3a, w, dst in w_block_terms(space.ms, layout2, space.sixj, c.twoJ, states, states,
                                                  keep=lambda b, k: b >= k):
                parts.append((x6a, r3a, w, dst + off))
        cat = (lambda i: torch.cat([p[i] for p in parts]) if parts else torch.zeros(0, dtype=torch.int64))
        self.x6a, self.r3a, self.w, self.dst = cat(0), cat(1), cat(2), cat(3)


def comm223ss(X, Y, Z):
    """Z3 += [X2, Y2]_3b (the induced three-body part)."""
    if X.reduced or Y.reduced:
        raise ValueError("comm223ss with reduced matrix elements")
    if X.two_body_norm() * Y.two_body_norm() < 1e-6:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    key = ("3b_plan223", id(sp), id(X.layout))
    ms = Z.ms
    if key not in ms.cache:
        ms.cache[key] = _Plan223(sp, X.layout, Z3.layout)
    plan = ms.cache[key]
    xd, yd = X.two.data, Y.two.data
    z = torch.zeros_like(Z3.data)
    z.index_add_(0, plan.dst, plan.w * (gather(xd, plan.x6a) * gather(yd, plan.r3a)
                                        - gather(yd, plan.x6a) * gather(xd, plan.r3a)))
    hZ = _sign(Z)
    lay = Z3.layout
    for ib, (chb, chk) in enumerate(lay.blocks):
        if chb == chk:
            nr, nc = lay.shapes[ib]
            _add_three_lower(Z3, ib, z[lay.offsets[ib]:lay.offsets[ib] + nr * nc].view(nr, nc), hZ)


class _Lifted3:
    """A one-body operator acting on one orbit of the three-body kets, recoupled to the sorted kets:
    <ijk| X1 = sum_a X1(i,a) <ajk| + ... , as sparse matrices per three-body channel (comm133ss)."""

    def __init__(self, space):
        ms = space.ms
        N = ms.norbits
        ti = config.to_index
        partners = ms.one_body_structure(0, 0, 0)
        self.per_channel = []
        for c in space.channels:
            orbs = np.stack([c.p, c.q, c.r], axis=1)
            rows, orig, a_l, I_, J_, K_ = [], [], [], [], [], []
            for iperm in range(3):
                for ibra in range(c.nkets):
                    o = int(orbs[ibra, iperm])
                    for a in partners[o]:
                        ijk = orbs[ibra].copy()
                        ijk[iperm] = a
                        rows.append(ibra); orig.append(o); a_l.append(a)
                        I_.append(ijk[0]); J_.append(ijk[1]); K_.append(ijk[2])
            if not rows:
                self.per_channel.append(None)
                continue
            rows, orig, a_l = (np.array(x, dtype=np.int64) for x in (rows, orig, a_l))
            Jpq = c.Jpq[rows]
            ei, ch, loc, coef = space.ket_expansion(ti(I_), ti(J_), ti(K_), ti(Jpq), ti(np.full(len(rows), c.twoJ)))
            keep = ch == c.index
            ei, loc, coef = ei[keep], loc[keep], coef[keep]
            self.per_channel.append((torch.stack([ti(rows)[ei], loc]), ti(orig * N + a_l)[ei], coef, c.nkets))

    def matrix(self, ich, X1):
        entry = self.per_channel[ich]
        if entry is None:
            return None
        idx, xidx, coef, n = entry
        return torch.sparse_coo_tensor(idx, coef * X1.reshape(-1)[xidx], (n, n)).coalesce()


def _lifted3(space):
    key = ("3b_lifted1b", id(space))
    ms = space.ms
    if key not in ms.cache:
        ms.cache[key] = _Lifted3(space)
    return ms.cache[key]


def comm133ss(X, Y, Z):
    """Z3 += [X1, Y3] - [Y1, X3]."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    L = _lifted3(sp)
    hX, hY = _sign(X), _sign(Y)
    for ib, (chb, chk) in enumerate(Z3.layout.blocks):
        A = None
        if Y3 is not None:
            LX = L.matrix(chb, X.one)
            if LX is not None:
                A = torch.sparse.mm(LX, Y3.get_block(chb, chk))
        if X3 is not None:
            LY = L.matrix(chb, Y.one)
            if LY is not None:
                t = torch.sparse.mm(LY, X3.get_block(chb, chk))
                A = -t if A is None else A - t
        if A is None:
            continue
        Z3.block(ib).add_(A - hX * hY * A.T)


def comm333_ppp_hhhss(X, Y, Z):
    """Z3 += X3 (n n n + nbar nbar nbar) s/6 Y3 - (X <-> Y): the three-body ladder."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None or Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    occ = _channel_occ(sp)
    hX, hY = _sign(X), _sign(Y)
    for ib, (chb, chk) in enumerate(Z3.layout.blocks):
        f = occ.O[chb] + occ.U[chb]
        f = torch.where(torch.abs(f) < 1e-6, 0.0, f) * occ.S[chb] / 6.0
        A = X3.get_block(chb, chk) @ (f[:, None] * Y3.get_block(chb, chk))
        Z3.block(ib).add_(A - hX * hY * A.T)


class _Lifted2pp:
    """A two-body operator acting on the pairs of the three-body kets, with the pp/hh factor (1 - n_a - n_b)
    (the X2MAT of comm233_pp_hhss): sparse per three-body channel, values filled from the operator."""

    def __init__(self, space, layout):
        from ..kernels import tbme_flat_index
        ms = space.ms
        j2, l, tz2 = ms.j2, ms.l, ms.tz2
        n = ms.occ
        six = space.sixj
        ti = config.to_index
        self.per_channel = []
        for c in space.channels:
            iJ = (c.twoJ - 1) // 2
            rows, xa, xb, xc, Jab_l, ga, gb, gc, gd, geo = [], [], [], [], [], [], [], [], [], []
            for ibra in range(c.nkets):
                i, j, k, Jij = int(c.p[ibra]), int(c.q[ibra]), int(c.r[ibra]), int(c.Jpq[ibra])
                # (pair, spectator, Jab range, geometric factor function)
                terms = [((i, j), k, [Jij], lambda Jab: 1.0, lambda Jab: 1.0)]
                for (p1, p2), spec, sgn in (((k, j), i, 1), ((i, k), j, -1)):
                    Js = []
                    for Jab in range(abs(j2[p1] - j2[p2]) // 2, (j2[p1] + j2[p2]) // 2 + 1):
                        if not (abs(2 * Jab - j2[spec]) <= c.twoJ <= 2 * Jab + j2[spec]):
                            continue
                        oth = j if spec == i else i               # triangle (Jab, j_other, jk)
                        if not (abs(2 * Jab - j2[oth]) <= j2[k] <= 2 * Jab + j2[oth]):
                            continue
                        Js.append(Jab)
                    if sgn == 1:       # {ji jj Jij; jk J Jab}
                        s6 = (lambda Jab, i=i, j=j, k=k, Jij=Jij:
                              six.t_np[six.index((j2[i] - 1) // 2, (j2[j] - 1) // 2, Jij, (j2[k] - 1) // 2, iJ, Jab)])
                        f = (lambda Jab, Jij=Jij, s6=s6: np.sqrt((2 * Jij + 1) * (2 * Jab + 1)) * s6(Jab))
                    else:              # -(-1)^(jj+jk-Jij-Jab) {jj ji Jij; jk J Jab}
                        s6 = (lambda Jab, i=i, j=j, k=k, Jij=Jij:
                              six.t_np[six.index((j2[j] - 1) // 2, (j2[i] - 1) // 2, Jij, (j2[k] - 1) // 2, iJ, Jab)])
                        f = (lambda Jab, j=j, k=k, Jij=Jij, s6=s6: -(1 if ((j2[j] + j2[k]) // 2 - Jij - Jab) % 2 == 0 else -1)
                             * np.sqrt((2 * Jij + 1) * (2 * Jab + 1)) * s6(Jab))
                    terms.append(((p1, p2), spec, Js, f, s6))
                for (p1, p2), spec, Js, f, s6 in terms:
                    for Jab in Js:
                        if abs(s6(Jab)) <= 1e-6:                  # the 6j cut of imsrg++
                            continue
                        g = f(Jab)
                        ch2 = int(ms.pair_channel(Jab, p1, p2))
                        tbc = ms.channels[ch2]
                        if tbc.nkets == 0 or (2 * tbc.Tz + tz2[spec]) != c.twoTz or (tbc.parity + l[spec] + c.parity) % 2:
                            continue
                        m = tbc.nkets
                        rows.append(np.full(m, ibra)); xa.append(tbc.p); xb.append(tbc.q); xc.append(np.full(m, spec))
                        Jab_l.append(np.full(m, Jab))
                        ga.append(np.full(m, p1)); gb.append(np.full(m, p2)); gc.append(tbc.p); gd.append(tbc.q)
                        geo.append(np.full(m, 0.5 * g) * np.where(tbc.p == tbc.q, 1.0, 2.0))
            if not rows:
                self.per_channel.append(None)
                continue
            cat = np.concatenate
            rows, xa, xb, xc, Jab_l, ga, gb, gc, gd, geo = (cat(x) for x in (rows, xa, xb, xc, Jab_l, ga, gb, gc, gd, geo))
            flat, fac, trans, valid = tbme_flat_index(layout, Jab_l, Jab_l, ga, gb, gc, gd)
            fac = fac * np.where(ga == gb, np.sqrt(2.0), 1.0) * np.where(gc == gd, np.sqrt(2.0), 1.0)   # unnormalized
            occ = 1 - n[xa] - n[xb]
            occ = np.where(np.abs(occ) < 1e-6, 0.0, occ)
            keep = valid & (occ != 0)
            rows, xa, xb, xc, Jab_l, flat, w = (x[keep] for x in (rows, xa, xb, xc, Jab_l, flat, (geo * fac * occ)))
            ei, ch, loc, coef = space.ket_expansion(ti(xa), ti(xb), ti(xc), ti(Jab_l), ti(np.full(len(xa), c.twoJ)))
            ok = ch == c.index
            ei, loc, coef = ei[ok], loc[ok], coef[ok]
            self.per_channel.append((torch.stack([ti(rows)[ei], loc]), ti(flat)[ei], config.to_device(w)[ei] * coef, c.nkets))

    def matrix(self, ich, data):
        entry = self.per_channel[ich]
        if entry is None:
            return None
        idx, flat, w, n = entry
        return torch.sparse_coo_tensor(idx, w * data[flat], (n, n)).coalesce()


def _lifted2pp(space, layout):
    key = ("3b_lifted2pp", id(space))
    ms = space.ms
    if key not in ms.occ_cache:
        ms.occ_cache[key] = _Lifted2pp(space, layout)
    return ms.occ_cache[key]


def comm233_pp_hhss(X, Y, Z):
    """Z3 += [X2, Y3]_pp/hh - [Y2, X3]_pp/hh (two-body ladder inside the three-body states)."""
    X3, Y3 = _three(X), _three(Y)
    if X3 is None and Y3 is None:
        return
    Z3 = Z.allocate_three()
    sp = Z3.space
    L = _lifted2pp(sp, X.layout)
    hX, hY = _sign(X), _sign(Y)
    for ib, (chb, chk) in enumerate(Z3.layout.blocks):
        A = None
        if Y3 is not None:
            LX = L.matrix(chb, X.two.data)
            if LX is not None:
                A = torch.sparse.mm(LX, Y3.get_block(chb, chk))
        if X3 is not None:
            LY = L.matrix(chb, Y.two.data)
            if LY is not None:
                t = torch.sparse.mm(LY, X3.get_block(chb, chk))
                A = -t if A is None else A - t
        if A is None:
            continue
        Z3.block(ib).add_(A - hX * hY * A.T)
