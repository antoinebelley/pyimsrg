"""Neutrinoless double-beta decay operators (port of imsrg_util/M0nu.cc).

All operators are J=0, rank_T=2 (pp <- nn), parity +, hermitian two-body operators stored as
reduced matrix elements, exactly like the imsrg++ ones.  They are defined in the relative
frame (momentum-space neutrino potentials through the partial-wave decomposition of pwd.py,
or simple radial functions) and brought to the lab frame with the Talmi-Moshinsky
transformation of TwoBody_Scalar_operator / TalmiMoshinkyTransform:

    <ab J|O|cd J> = asNorm_ab asNorm_cd Jhat sum_S w_S sum_{Lf Li} [ab;Lf S J] ( [cd;Li S J] T(ab Lf, cd Li)
                                                       - (-1)^(jc+jd-J) [dc;Li S J] T(ab Lf, dc Li) )
    T = sum_{N Lam n l n' l'} <N Lam n l|a b>_Lf <N Lam n' l'|c d>_Li X^{S J Lam}_{(n l Lf),(n' l' Li)}
    X = sum_Jrel c(Lam l Lf S J Jrel) c(Lam l' Li S J Jrel) I_S^Jrel(n l, n' l')

with [ab;L S J] the normalized LS-jj 9j symbol.  Instead of looping over matrix elements the
sums are matrix products per (J, parity, S, Lam): lab jj kets -> lab LS states (9j) -> CM/rel LS
states (Moshinsky) -> relative operator X.  The selection rules of the C++ loops (triangle(Lf,
Li, rank), triangle(l, l', rank), la+lb == lc+ld for the DGT family, ...) are applied as masks.

Moshinsky brackets: within a block of fixed total quanta E and L, the brackets form the
orthogonal matrix of the particle-1/2 rotation by pi/4.  With G the (E, L) block of the
generator r1.grad2 - r2.grad1 (analytic one-body reduced elements of r, grad),
    <N Lam, n l | n1 l1, n2 l2>_L = (-1)^(Lam+L) [expm(pi/4 G)]_{(N Lam n l),(n1 l1 n2 l2)},
which reproduces AngMom::Moshinsky to ~1e-14.  One expm per (E, L) block gives every bracket.

Scaling: the setup (brackets, relative integrals) is O(e2max^5) small dense algebra; the
transformation costs O(sum_{J,P,S,Lam} n_LS * N_cm * n_rel * (n_rel + n_LS)) dense flops,
done with torch matmuls on config.device.  Measured on CPU (8 threads), any name: emax 4 ~1-3 s,
emax 8 ~5 s, emax 12 ~25 s (24.6M matrix elements, ~1.5 GB peak); imsrg++ takes ~45-75 s at emax 4.
Precision: all operators follow imsrg++ to ~1e-13 except DGTRLocal at large emax, whose CM factor
(radial_integral_gauss) imsrg++ evaluates with large cancellations; here it is exact, and the
difference to imsrg++ (its round-off) is ~1e-8 (relative to the largest element) at emax 8 and
~4e-7 at emax 10, with single small elements off by up to ~6e-5 at emax 10 and ~1e-3 at emax 12.
"""
import math
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch
from scipy.linalg import expm
from scipy.special import eval_genlaguerre

from .. import config
from ..angmom.wigner import sixj_array
from ..operator import Operator
from ..physconst import (F_PI, HBARC, INVSQRT2, M_ELECTRON, M_NUCLEON, M_PION_CHARGED, M_PROTON,
                         NUCLEON_AXIAL_G, NUCLEON_VECTOR_G, PI, SQRT2, SQRTPI)
from .pwd import PWD, gl_fixed

MAGMOM = 4.706   # magnetic moment
CUTV = 850.0     # vector cut off [MeV]
CUTA = 1086.0    # axial cut off [MeV]
R0 = 1.2         # R = R0 A^(1/3) [fm]


# ----------------------------------------------------------------------------- form factors

def gv_func(qsq):
    return NUCLEON_VECTOR_G / (1.0 + qsq / (CUTV * CUTV)) ** 2


def ga_func(qsq):
    return NUCLEON_AXIAL_G / (1.0 + qsq / (CUTA * CUTA)) ** 2


def gp_func(qsq):
    return (2 * M_PROTON * ga_func(qsq)) / (qsq + M_PION_CHARGED * M_PION_CHARGED)


def gm_func(qsq):
    return MAGMOM * gv_func(qsq)


def hF_VV(qsq):
    return gv_func(qsq) * gv_func(qsq) / (NUCLEON_VECTOR_G * NUCLEON_VECTOR_G)


def hGT_AA(qsq):
    return ga_func(qsq) * ga_func(qsq) / (NUCLEON_AXIAL_G * NUCLEON_AXIAL_G)


def hGT_AP(qsq):
    return -(ga_func(qsq) * gp_func(qsq) * qsq) / (3 * M_NUCLEON * NUCLEON_AXIAL_G * NUCLEON_AXIAL_G)


def hGT_PP(qsq):
    return (gp_func(qsq) * qsq) ** 2 / (12 * M_NUCLEON * M_NUCLEON * NUCLEON_AXIAL_G * NUCLEON_AXIAL_G)


def hGT_MM(qsq):
    gM = gm_func(qsq)
    return (gM * gM * qsq) / (6 * M_NUCLEON * M_NUCLEON * NUCLEON_AXIAL_G * NUCLEON_AXIAL_G)


hT_AA, hT_AP, hT_PP = hGT_AA, hGT_AP, hGT_PP


def hT_MM(qsq):
    return -hGT_MM(qsq) / 2


def GTFormFactor(qsq):
    return hGT_AA(qsq) + hGT_AP(qsq) + hGT_PP(qsq) + hGT_MM(qsq)


def FermiFormFactor(qsq):
    return hF_VV(qsq)


def TensorFormFactor(qsq):
    return hT_AP(qsq) + hT_PP(qsq) + hT_MM(qsq)


def potential_closure(p, pp, z, Eclosure, formfactor):
    q = np.sqrt(p * p + pp * pp - 2 * p * pp * z) * HBARC
    return HBARC * HBARC * formfactor(q * q) / (q * q + Eclosure * q)


def potential_heavy_neutrino(p, pp, z, formfactor):
    return formfactor((p * p + pp * pp - 2 * p * pp * z) * HBARC * HBARC)


# ----------------------------------------------------------------------------- radial functions

def _dfact(n):
    return math.prod(range(n, 0, -2)) if n > 0 else 1


def _ho_norm(n, l, b3):
    return 2 * math.sqrt(math.factorial(n) * 2.0 ** (n + l) / SQRTPI / _dfact(2 * n + 2 * l + 1) * b3)


def ho_radial_psi_mom(n, l, hw, p):
    """M0nu::HO_Radial_psi_mom (relative motion, includes (-1)^n)."""
    b = math.sqrt((HBARC * HBARC) / (hw * M_NUCLEON * 0.5))
    x = np.asarray(p) * b
    return (-1) ** n * _ho_norm(n, l, b ** 3) * x ** l * np.exp(-x * x * 0.5) * eval_genlaguerre(n, l + 0.5, x * x)


def ho_radial_psi(n, l, hw, r):
    """M0nu::HO_Radial_psi (relative motion, positive at the origin)."""
    b = math.sqrt((HBARC * HBARC) / (hw * M_NUCLEON * 0.5))
    x = np.asarray(r) / b
    return _ho_norm(n, l, b ** -3) * x ** l * np.exp(-x * x * 0.5) * eval_genlaguerre(n, l + 0.5, x * x)


def talmi_b(na, la, nb, lb, p):
    """AngMom::TalmiB / M0nu::TalmiB without the p-independent factor sqrt(talmi_b_root(...)), as an exact Fraction."""
    if (la + lb) % 2:
        return Fraction(0)
    f = math.factorial
    q = (la + lb) // 2
    B = sum((Fraction(f(la + k) * f(p - (la - lb) // 2 - k),
                      f(k) * f(2 * la + 2 * k + 1) * f(na - k) * f(2 * p - la + lb - 2 * k + 1) * f(nb - p + q + k) * f(p - q - k))
             for k in range(max(0, p - q - nb), min(na, p - q) + 1)), Fraction(0))
    return (-1) ** (p - q) * B * Fraction(f(2 * p + 1), 2 ** (na + nb) * f(p))


def talmi_b_root(na, la, nb, lb):
    f = math.factorial
    return Fraction(f(na) * f(nb) * f(2 * na + 2 * la + 1) * f(2 * nb + 2 * lb + 1), f(na + la) * f(nb + lb))


def _dec(x):
    x = Fraction(x)
    return Decimal(x.numerator) / Decimal(x.denominator)


def radial_integral_gauss(na, la, nb, lb, sigma, one_minus=False):
    """M0nu::RadialIntegral_Gauss = sum_p B_p (1+kappa)^-(p+3/2), kappa = 1/(2 sigma^2) (1 - that if one_minus).

    The B_p alternate and reach ~1e10 at 2n+l = 24 while the sum is O(1), so the sum is done with
    exact Talmi coefficients in 50-digit decimals.  imsrg++ uses double lgamma: the relative error
    of its 1 - I is ~1e-11 at 2N+Lam = 8, ~2e-9 at 12, ~1e-7 at 16, ~1e-5 at 20 and ~4e-4 at 24.
    """
    kappa = 1.0 / (2 * sigma * sigma)
    pmin = (la + lb) // 2
    with localcontext() as ctx:
        ctx.prec = 50
        x = 1 / (1 + Decimal(kappa))
        poly = sum((_dec(talmi_b(na, la, nb, lb, p)) * x ** (p - pmin) for p in range(pmin, pmin + na + nb + 1)), Decimal(0))
        I = _dec(talmi_b_root(na, la, nb, lb)).sqrt() * x ** pmin * x * x.sqrt() * poly
        return float(1 - I) if one_minus else float(I)


# ----------------------------------------------------------------------------- Moshinsky blocks

def _r_reduced(n1, l1, n, l):
    """<n1 l1 || r || n l> for HO states (b = 1, radial functions positive at the origin)."""
    n1, l1, n, l = (np.asarray(x, dtype=np.int64) for x in (n1, l1, n, l))
    out = np.zeros(np.broadcast(n1, l1, n, l).shape)
    up = l1 == l + 1
    dn = l1 == l - 1
    out = np.where(up & (n1 == n), np.sqrt((l + 1) * (n + l + 1.5)), out)
    out = np.where(up & (n1 == n - 1), -np.sqrt((l + 1) * np.maximum(n, 0)), out)
    out = np.where(dn & (n1 == n), -np.sqrt(np.maximum(l, 0) * (n + l + 0.5)), out)
    out = np.where(dn & (n1 == n + 1), np.sqrt(np.maximum(l, 0) * (n + 1)), out)
    return out


class MoshinskyBlocks:
    """All brackets <N Lam, n lam | n1 l1, n2 l2>_L with 2N+Lam+2n+lam <= e2max (AngMom::Moshinsky)."""

    def __init__(self, e2max):
        self.e2max = e2max
        nmax = e2max // 2
        self.pos = -np.ones((e2max + 1, nmax + 1, e2max + 1, nmax + 1, e2max + 1), dtype=np.int32)
        self.off = np.zeros((e2max + 1, e2max + 1), dtype=np.int64)
        self.dim = np.zeros((e2max + 1, e2max + 1), dtype=np.int64)
        flat, off = [], 0
        for E in range(e2max + 1):
            n1, l1, n2, l2 = self._states(E)
            for L in range(E + 1):
                sel = (np.abs(l1 - l2) <= L) & (L <= l1 + l2)
                a1, b1, a2, b2 = n1[sel], l1[sel], n2[sel], l2[sel]
                d = len(a1)
                self.pos[L, a1, b1, a2, b2] = np.arange(d)
                self.off[E, L], self.dim[E, L] = off, d
                if d == 0:
                    continue
                B = (-1.0) ** ((b1 + L) % 2)[:, None] * expm(0.25 * PI * self._generator(L, a1, b1, a2, b2))
                flat.append(B.ravel())
                off += d * d
        self.flat = np.concatenate(flat)

    @staticmethod
    def _states(E):
        s = [(n1, l1, n2, E - 2 * n1 - l1 - 2 * n2) for n1 in range(E // 2 + 1) for l1 in range(E - 2 * n1 + 1)
             for n2 in range((E - 2 * n1 - l1) // 2 + 1)]
        return tuple(np.array(c, dtype=np.int64) for c in zip(*s))

    @staticmethod
    def _generator(L, n1, l1, n2, l2):
        """(E, L) block of r1.grad2 - r2.grad1 = a1+.a2 - a2+.a1 (Edmonds 7.1.6)."""
        B = (slice(None), None)
        K = (None, slice(None))
        r1 = _r_reduced(n1[B], l1[B], n1[K], l1[K])
        r2 = _r_reduced(n2[B], l2[B], n2[K], l2[K])
        # r(1) grad(2) - grad(1) r(2) = +-2 r(1) r(2): grad = -r when raising, +r when lowering
        up1 = (2 * n1 + l1)[B] > (2 * n1 + l1)[K]
        sj = sixj_array(2 * L, 2 * l2[B], 2 * l1[B], 2, 2 * l1[K], 2 * l2[K])
        ph = 1.0 - 2.0 * ((l1[K] + l2[B] + L) % 2)
        return np.where(up1, 2.0, -2.0) * ph * sj * r1 * r2

    def get(self, E, L, rowpos, colpos):
        return self.flat[self.off[E, L] + rowpos * self.dim[E, L] + colpos]


@lru_cache(maxsize=2)
def moshinsky_blocks(e2max):
    return MoshinskyBlocks(e2max)


def moshinsky_bracket(N, Lam, n, lam, n1, l1, n2, l2, L):
    """Single bracket from the block tables (same convention as angmom.moshinsky.moshinsky)."""
    E = 2 * n1 + l1 + 2 * n2 + l2
    if E != 2 * N + Lam + 2 * n + lam or not (abs(l1 - l2) <= L <= l1 + l2 and abs(Lam - lam) <= L <= Lam + lam):
        return 0.0
    mb = moshinsky_blocks(max(E, 2))
    return float(mb.get(E, L, mb.pos[L, N, Lam, n, lam], mb.pos[L, n1, l1, n2, l2]))


# ----------------------------------------------------------------------------- lab-frame assembly

def _ls_jj(l1, l2, L, S, j2a, j2b, J):
    """sqrt((2L+1)(2S+1)(2ja+1)(2jb+1)) {la lb L; 1/2 1/2 S; ja jb J}, vectorized (9j as a sum of 6j's)."""
    l1, l2, L, S, j2a, j2b, J = np.broadcast_arrays(*(np.asarray(x, dtype=np.int64) for x in (l1, l2, L, S, j2a, j2b, J)))
    # {j1 j2 j12; j3 j4 j34; j13 j24 J} = sum_x (-1)^2x (2x+1) {j1 j3 j13; j24 J x}{j2 j4 j24; j3 x j34}{j12 j34 J; x j1 j2}
    out = np.zeros(l1.shape)
    for dx in (-1, 1):
        x2 = j2b + dx  # 2x, x = jb -+ 1/2
        ok = x2 >= 0
        x2c = np.where(ok, x2, 0)
        term = (-1.0) ** x2c * (x2c + 1) * sixj_array(2 * l1, 1, j2a, j2b, 2 * J, x2c) \
            * sixj_array(2 * l2, 1, j2b, 1, x2c, 2 * S) * sixj_array(2 * L, 2 * S, 2 * J, x2c, 2 * l1, 2 * l2)
        out += np.where(ok, term, 0.0)
    return np.sqrt((2 * L + 1) * (2 * S + 1) * (j2a + 1) * (j2b + 1)) * out


def _rel_states(e2max):
    """Relative HO states (n, l) with 2n+l <= e2max and the index table ridx[n, l]."""
    nl = [(n, l) for l in range(e2max + 1) for n in range((e2max - l) // 2 + 1)]
    ridx = -np.ones((e2max // 2 + 1, e2max + 1), dtype=np.int64)
    for i, (n, l) in enumerate(nl):
        ridx[n, l] = i
    n, l = (np.array(c, dtype=np.int64) for c in zip(*nl))
    return n, l, ridx


def _relative_X(Irel, S, J, Lam, psi_n, psi_l, psi_L, ridx, rank):
    """X_{(n l Lf),(n' l' Li)} = sum_Jrel c c I_S^Jrel with the selection rules of TalmiMoshinkyTransform."""
    npsi = len(psi_n)
    r = ridx[psi_n, psi_l]
    X = np.zeros((npsi, npsi))
    # c[psi, t] for Jrel = l + t, t = -S..S
    Jr = psi_l[:, None] + np.arange(-S, S + 1)[None, :]
    Lc = psi_L[:, None]
    ct = np.sqrt((2 * Jr + 1.0).clip(0) * (2 * Lc + 1.0)) * (1.0 - 2.0 * ((Lc + psi_l[:, None] + J + S) % 2)) \
        * sixj_array(2 * Lam, 2 * psi_l[:, None], 2 * Lc, 2 * S, 2 * J, 2 * Jr.clip(0))
    ct[Jr < 0] = 0.0
    for Jrel in range(Irel.shape[1]):
        sel = np.nonzero(np.abs(psi_l - Jrel) <= S)[0]
        if len(sel) == 0:
            continue
        I = Irel[S, Jrel][np.ix_(r[sel], r[sel])]
        if not I.any():
            continue
        c = ct[sel, Jrel - psi_l[sel] + S]
        X[np.ix_(sel, sel)] += c[:, None] * c[None, :] * I
    mask = (np.abs(psi_L[:, None] - psi_L[None, :]) <= rank) & (psi_L[:, None] + psi_L[None, :] >= rank)
    mask &= (np.abs(psi_l[:, None] - psi_l[None, :]) <= rank) & (psi_l[:, None] + psi_l[None, :] >= rank)
    mask &= (psi_l[:, None] - psi_l[None, :]) % 2 == 0
    return np.where(mask, X, 0.0)


def rel_to_lab(ms, Irel, rank, s_weights, prefactor=1.0, cm_factor=None, same_l_sum=False):
    """Lab-frame operator from relative-frame matrix elements (TwoBody_Scalar_operator + TalmiMoshinkyTransform).

    Irel[S, Jrel, r, r'] are the relative elements I(n l, n' l'; S, Jrel) with r = ridx[n, l]
    (bra = the (a,b) side).  s_weights = {S: weight} (Seval for the DGT family), cm_factor(N, Lam)
    an optional weight of the CM motion (DGT_R_SurfaceLocalization) and same_l_sum the
    la+lb == lc+ld condition of the DGT family.  Returns the reduced J=0, rank_T=2 operator.
    """
    e2max = ms.e2max
    mb = moshinsky_blocks(e2max)
    _, _, ridx = _rel_states(e2max)
    dev = config.device
    op = Operator(ms, 0, 2, 0, 2, herm=1, reduced=True)
    n_, l_, j2_ = ms.n, ms.l, ms.j2
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        tb, tk = ms.channels[chb], ms.channels[chk]
        J, par = tb.J, tb.parity
        a, b, c, d = tb.p, tb.q, tk.p, tk.q
        M = torch.zeros((tb.nkets, tk.nkets), dtype=config.DTYPE, device=dev)
        for S, wS in s_weights.items():
            # ---- lab LS states alpha = (n1 l1 n2 l2 L): bra (a b), ket (c d) and (d c)
            pairs = [(a, b), (c, d), (d, c)]
            rows = []
            for (x, y) in pairs:
                for Lf in range(abs(J - S), J + S + 1):
                    ok = (np.abs(l_[x] - l_[y]) <= Lf) & (Lf <= l_[x] + l_[y])
                    rows.append(np.stack([n_[x][ok], l_[x][ok], n_[y][ok], l_[y][ok], np.full(ok.sum(), Lf)], 1))
            alpha = np.unique(np.concatenate(rows), axis=0)
            if len(alpha) == 0:
                continue
            nal = len(alpha)
            key = {tuple(r): i for i, r in enumerate(alpha)}
            a_n1, a_l1, a_n2, a_l2, a_L = alpha.T
            a_E = 2 * a_n1 + a_l1 + 2 * a_n2 + a_l2
            a_col = mb.pos[a_L, a_n1, a_l1, a_n2, a_l2]

            def coupling(x, y):
                """[xy; Lf S J] as a (kets x alpha) matrix."""
                Lf = np.arange(abs(J - S), J + S + 1)[None, :]
                ok = (np.abs(l_[x] - l_[y])[:, None] <= Lf) & (Lf <= (l_[x] + l_[y])[:, None])
                idx, il = np.nonzero(ok)
                cols = [key[k] for k in zip(n_[x[idx]], l_[x[idx]], n_[y[idx]], l_[y[idx]], Lf[0, il])]
                C = np.zeros((len(x), nal))
                C[idx, cols] = _ls_jj(l_[x[idx]], l_[y[idx]], Lf[0, il], S, j2_[x[idx]], j2_[y[idx]], J)
                return C

            Cb = coupling(a, b)
            ph = 1.0 - 2.0 * (((j2_[c] + j2_[d]) // 2 - J) % 2)
            Ck = (coupling(c, d) - ph[:, None] * coupling(d, c)) * np.where(c == d, INVSQRT2, 1.0)[:, None]

            # ---- O_LS = sum_{Lam, N} B_{N Lam} X_Lam B_{N Lam}^T
            O = torch.zeros((nal, nal), dtype=config.DTYPE, device=dev)
            for Lam in range(e2max + 1):
                nN = (e2max - Lam) // 2 + 1
                psi = [(n, l, Lf) for l in range(e2max - Lam + 1) if (l + Lam) % 2 == par
                       for Lf in range(max(abs(Lam - l), abs(J - S)), min(Lam + l, J + S) + 1)
                       for n in range((e2max - Lam - l) // 2 + 1)]
                if not psi:
                    continue
                p_n, p_l, p_L = (np.array(v, dtype=np.int64) for v in zip(*psi))
                X = _relative_X(Irel, S, J, Lam, p_n, p_l, p_L, ridx, rank)
                if not X.any():
                    continue
                twoN = a_E[:, None] - Lam - (2 * p_n + p_l)[None, :]
                ia, ip = np.nonzero((a_L[:, None] == p_L[None, :]) & (twoN >= 0) & (twoN % 2 == 0))
                if len(ia) == 0:
                    continue
                N = twoN[ia, ip] // 2
                Ea, La = a_E[ia], a_L[ia]
                vals = mb.get(Ea, La, mb.pos[La, N, Lam, p_n[ip], p_l[ip]], a_col[ia])
                Bm = np.zeros((nal, nN, len(psi)))
                Bm[ia, N, ip] = vals
                Bt = config.to_device(Bm)
                Y = (Bt.reshape(-1, len(psi)) @ config.to_device(X)).reshape(nal, nN, len(psi))
                if cm_factor is not None:
                    Y = Y * config.to_device(np.array([cm_factor(Nc, Lam) for Nc in range(nN)]))[None, :, None]
                O += Y.reshape(nal, -1) @ Bt.reshape(nal, -1).T
            if same_l_sum:
                ls = a_l1 + a_l2
                O = O * config.to_device((ls[:, None] == ls[None, :]).astype(np.float64))
            M += wS * (config.to_device(Cb) @ O @ config.to_device(Ck).T)
        asb = config.to_device(np.where(a == b, INVSQRT2, 1.0))
        op.two.block(ib).copy_(prefactor * math.sqrt(2 * J + 1) * asb[:, None] * M)
    return op


# ----------------------------------------------------------------------------- relative-frame elements

def _momentum_wavefunctions(e2max, hw, p, w):
    """Phi[l] = (n_max+1, nmesh) array of w_i p_i^2 psi_nl(p_i)."""
    return [np.stack([w * p * p * ho_radial_psi_mom(n, l, hw, p) for n in range((e2max - l) // 2 + 1)])
            for l in range(e2max + 1)]


def _pwd_relative(pwd, e2max, hw, s_list, rank, index=None):
    """I_S^Jrel(n l, n' l') = int dp dp' p^2 p'^2 psi_nl(p) psi_n'l'(p') W(p, p') (integrate_dq / dq_pp)."""
    p, w = pwd.momentum_mesh(truncate=True)
    Phi = _momentum_wavefunctions(e2max, hw, p, w)
    n_r, l_r, ridx = _rel_states(e2max)
    nrel = len(n_r)
    Irel = np.zeros((2, e2max + 2, nrel, nrel))
    for S in s_list:
        for Jrel in range(e2max + 2):
            for l in range(max(Jrel - S, 0), min(Jrel + S, e2max) + 1):
                for lp in range(l - rank, l + rank + 1, 2):
                    if lp < 0 or lp > e2max or not (abs(lp - S) <= Jrel <= lp + S):
                        continue
                    W = pwd.get_W(S, l, lp, Jrel, p)
                    if W is None:
                        continue
                    if index is None:
                        blk = Phi[l] @ W @ Phi[lp].T
                    else:
                        i, j = index
                        blk = np.outer(Phi[l][:, i], Phi[lp][:, j]) * W[i, j]
                    rl = ridx[:(e2max - l) // 2 + 1, l]
                    rlp = ridx[:(e2max - lp) // 2 + 1, lp]
                    Irel[S, Jrel][np.ix_(rl, rlp)] = blk
    # GetM0nuIntegral only stores the lexicographically smaller (n,l,n',l') and swaps the others.
    # This matters for the single-mesh-point integrands, which are not symmetric.
    canon = (n_r[:, None] < n_r[None, :]) | ((n_r[:, None] == n_r[None, :]) & (l_r[:, None] <= l_r[None, :]))
    Irel = np.where(canon[None, None], Irel, Irel.transpose(0, 1, 3, 2))
    # TalmiMoshinkyTransform: if (std::abs(intval) < 1e-16) continue;
    return np.where(np.abs(Irel) < 1e-16, 0.0, Irel)


def _rnuc(ms):
    return R0 * int(ms.target_mass) ** (1.0 / 3.0)


def _pwd_operator(ms, setup, rank, s_list, mesh=(500, 25), index=None):
    if index is not None and not all(0 <= i < mesh[0] for i in index):
        # gsl_integration_glfixed_point rejects i >= n (a negative int becomes a huge size_t)
        raise ValueError(f"momentum mesh indices {index} out of range [0, {mesh[0]})")
    pwd = PWD()
    pwd.initialize_angular_mesh(100)
    pwd.initialize_momentum_mesh(mesh[0])
    pwd.set_max_momentum(mesh[1])
    setup(pwd)
    pwd.calc_A(ms.e2max, 0)
    Irel = _pwd_relative(pwd, ms.e2max, ms.hbar_omega, s_list, rank, index)
    return rel_to_lab(ms, Irel, rank, {S: 1.0 for S in s_list})


def _closure_setup(kind, prefact, Eclosure, formfactor):
    def setup(pwd):
        if kind == "GT":
            pwd.set_potential(lambda p, pp, z: prefact * potential_closure(p, pp, z, Eclosure, formfactor), "spin-spin")
        elif kind == "F":
            pwd.set_potential(lambda p, pp, z: prefact * potential_closure(p, pp, z, Eclosure, formfactor), "central")
        else:
            pwd.set_potential(lambda p, pp, z: prefact * (3 / (p * p + pp * pp - 2 * p * pp * z))
                              * potential_closure(p, pp, z, Eclosure, formfactor), "tensor")
            pwd.set_potential(lambda p, pp, z: -prefact * potential_closure(p, pp, z, Eclosure, formfactor), "spin-spin")
    return setup


def _heavy_setup(kind, prefact, formfactor):
    def setup(pwd):
        if kind == "GT":
            pwd.set_potential(lambda p, pp, z: prefact * potential_heavy_neutrino(p, pp, z, formfactor), "spin-spin")
        elif kind == "F":
            pwd.set_potential(lambda p, pp, z: prefact * potential_heavy_neutrino(p, pp, z, formfactor), "central")
        else:
            pwd.set_potential(lambda p, pp, z: prefact * (3 / (p * p + pp * pp - 2 * p * pp * z))
                              * potential_heavy_neutrino(p, pp, z, formfactor), "tensor")
            pwd.set_potential(lambda p, pp, z: -prefact * potential_heavy_neutrino(p, pp, z, formfactor), "spin-spin")
    return setup


def _contact_setup(prefact, cutoff, power):
    def setup(pwd):
        pwd.set_regulator(cutoff, power, "nonlocal")
        pwd.set_potential(lambda p, pp, z: np.full(np.broadcast(p, pp, z).shape, prefact), "central")
    return setup


_RANK_S = {"GT": (0, (0, 1)), "F": (0, (0, 1)), "T": (2, (1,))}


# ----------------------------------------------------------------------------- operators

def gamow_teller(ms, Eclosure, src="none", formfactor=GTFormFactor):
    """M0nu::GamowTeller: R/(2 pi^2) h_GT(q)/(q(q+Ec)) sigma1.sigma2 tau+tau+ (src is unused, as in imsrg++)."""
    return _pwd_operator(ms, _closure_setup("GT", _rnuc(ms) / (PI * PI), Eclosure, formfactor), 0, (0, 1))


def fermi(ms, Eclosure, src="none", formfactor=FermiFormFactor):
    """M0nu::Fermi."""
    return _pwd_operator(ms, _closure_setup("F", _rnuc(ms) / (PI * PI), Eclosure, formfactor), 0, (0, 1))


def tensor(ms, Eclosure, src="none", formfactor=TensorFormFactor):
    """M0nu::Tensor (S=1 only, rank-2 in L)."""
    return _pwd_operator(ms, _closure_setup("T", _rnuc(ms) / (PI * PI), Eclosure, formfactor), 2, (1,))


def _contact_prefact(ms):
    scale_ct = (M_NUCLEON * NUCLEON_AXIAL_G * NUCLEON_AXIAL_G * HBARC) / (4 * F_PI * F_PI)
    return -_rnuc(ms) / (16 * SQRT2 * PI * PI * PI) * scale_ct * scale_ct


def contact(ms, regulator_cutoff, regulator_power):
    """M0nu::Contact: non-local regulated contact term (missing gvv/gA^2), S=0 only."""
    return _pwd_operator(ms, _contact_setup(_contact_prefact(ms), regulator_cutoff, regulator_power), 0, (0,))


def _heavy_prefact(ms):
    return _rnuc(ms) * HBARC * HBARC / (PI * PI * M_PROTON * M_ELECTRON)


def gamow_teller_heavy(ms, src="none", formfactor=hGT_AA):
    return _pwd_operator(ms, _heavy_setup("GT", _heavy_prefact(ms), formfactor), 0, (0, 1))


def fermi_heavy(ms, src="none", formfactor=hF_VV):
    return _pwd_operator(ms, _heavy_setup("F", _heavy_prefact(ms), formfactor), 0, (0, 1))


def tensor_heavy(ms, src="none", formfactor=hT_AP):
    return _pwd_operator(ms, _heavy_setup("T", _heavy_prefact(ms), formfactor), 2, (1,))


def integrand_operator(ms, kind, Eclosure, formfactor, index_p, index_pp):
    """M0nu::{GamowTeller,Fermi,Tensor}_integrand: one (p, p') point of the 10-point mesh on [0, 2] fm^-1."""
    rank, s_list = _RANK_S[kind]
    setup = _closure_setup(kind, _rnuc(ms) / (PI * PI), Eclosure, formfactor)
    return _pwd_operator(ms, setup, rank, s_list, mesh=(10, 2), index=(index_p, index_pp))


def contact_integrand(ms, regulator_cutoff, regulator_power, index_p, index_pp):
    setup = _contact_setup(_contact_prefact(ms), regulator_cutoff, regulator_power)
    return _pwd_operator(ms, setup, 0, (0,), mesh=(10, 2), index=(index_p, index_pp))


_SEVAL = {0: -3.0, 1: 1.0}  # sigma1.sigma2 = 2S(S+1) - 3


def _diag_relative(e2max, f):
    """Irel for relative operators diagonal in (n, l) and independent of S, Jrel."""
    n_r, l_r, _ = _rel_states(e2max)
    vals = np.array([f(n, l) for n, l in zip(n_r, l_r)])
    return np.broadcast_to(np.diag(vals), (2, e2max + 2, len(n_r), len(n_r)))


def dgt(ms):
    """M0nu::DGT_Op: 2 sigma1.sigma2 tau+tau+ (double Gamow-Teller)."""
    return rel_to_lab(ms, _diag_relative(ms.e2max, lambda n, l: 1.0), 0, _SEVAL, 2.0, same_l_sum=True)


def dgt_r(ms, r12):
    """M0nu::DGT_R: radial density of the DGT operator (energy-diagonal relative part only, as in imsrg++)."""
    r12 = r12 * SQRT2
    hw = ms.hbar_omega
    Irel = _diag_relative(ms.e2max, lambda n, l: r12 * r12 * ho_radial_psi(n, l, hw, r12) ** 2)
    return rel_to_lab(ms, Irel, 0, _SEVAL, 2.0 / math.sqrt(3), same_l_sum=True)


def dgt_r_surface_localization(ms, r12):
    """M0nu::DGT_R_SurfaceLocalization: DGT_R weighted by 1 - <N Lam|exp(-R^2/2Rnuc^2)|N Lam> for the CM motion."""
    r12 = r12 * SQRT2
    hw = ms.hbar_omega
    Rnuc = _rnuc(ms)
    Irel = _diag_relative(ms.e2max, lambda n, l: r12 * r12 * ho_radial_psi(n, l, hw, r12) ** 2 * math.exp(-r12 * r12 * 0.5))
    rcom = {}

    def cm(N, Lam):
        if (N, Lam) not in rcom:
            rcom[(N, Lam)] = radial_integral_gauss(N, Lam, N, Lam, Rnuc, one_minus=True)
        return rcom[(N, Lam)]
    return rel_to_lab(ms, Irel, 0, _SEVAL, 2.0 / math.sqrt(3), cm_factor=cm, same_l_sum=True)


def bessel_j0(x):
    """gsl_sf_bessel_j0: Taylor series for |x| < 0.5 (so j0(0) = 1), sin(x)/x otherwise."""
    x = np.asarray(x, dtype=np.float64)
    y = x * x
    series = 1.0 + y * (-1.0 / 6.0 + y * (1.0 / 120.0 + y * (-1.0 / 5040.0 + y * (1.0 / 362880.0 + y * (
        -1.0 / 39916800.0 + y * (1.0 / 6227020800.0))))))
    small = np.abs(x) < 0.5
    return np.where(small, series, np.sin(x) / np.where(small, 1.0, x))


def integrate_dq_radial_gt(Eclosure, r12, npoints=1000):
    q, w = gl_fixed(npoints, 0.0, 30.0)
    return float(np.sum(w * bessel_j0(q * r12) * q * GTFormFactor(q * HBARC) / (q + Eclosure / HBARC)))


def gamow_teller_r(ms, Eclosure, r12):
    """M0nu::GamowTeller_R: radial density of the GT operator (note GTFormFactor(q*HBARC), as in imsrg++)."""
    r12 = r12 * SQRT2
    hw, e2max = ms.hbar_omega, ms.e2max
    F = integrate_dq_radial_gt(Eclosure, r12)
    n_r, l_r, _ = _rel_states(e2max)
    psi = np.array([ho_radial_psi(n, l, hw, r12) for n, l in zip(n_r, l_r)])
    I = np.where(l_r[:, None] == l_r[None, :], r12 * r12 * np.outer(psi, psi) * F, 0.0)
    Irel = np.broadcast_to(I, (2, e2max + 2) + I.shape)
    return rel_to_lab(ms, Irel, 0, _SEVAL, 4 * _rnuc(ms) / PI)


# ----------------------------------------------------------------------------- dispatch

def _num(s, kind):
    """std::istringstream >> int/double on one '_' field; a failed read gives 0 (C++11), e.g. M0nu_C_7.72_none."""
    pat = r"\s*[+-]?\d+" if kind is int else r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"
    m = re.match(pat, s)
    return kind(0) if m is None else kind(m.group(0))


_FF_DEFAULT = {"GT": GTFormFactor, "F": FermiFormFactor, "T": TensorFormFactor}
_FF_LIGHT = {"GT": {"AA": hGT_AA, "AP": hGT_AP, "PP": hGT_PP, "MM": hGT_MM},
             "T": {"AA": hT_AA, "AP": hT_AP, "PP": hT_PP, "MM": hT_MM}}
_LIGHT = {"GT": gamow_teller, "F": fermi, "T": tensor}
_NFIELDS = {"M0nu": 4, "M0nuHeavy": 4, "M0nuIntegrand": 6, "M0nuR": 3, "DGTR": 2, "DGTRLocal": 2}


def operator_from_string_0vbb(ms, name):
    """The 0vbb branches of imsrg_util::OperatorFromString (imsrg_util.cc:131, 328-473, 513-532).

    Recognized: DGT, M0nu_{GT,F,T}_<Ec>_<src>[_<AA|AP|PP|MM>], M0nu_C_<cutoff>_<power>,
    M0nuHeavy_{GT,F,T}_<src>_<ff>, M0nuIntegrand_{GT,F,T}_<Ec>_<src>_<ip>_<ipp>,
    M0nuIntegrand_C_<cutoff>_<power>_<ip>_<ipp>, M0nuR_<Ec>_<r12>, DGTR_<r12>, DGTRLocal_<r12>.
    Returns None for names imsrg++ does not map to an operator (it returns an empty one or crashes);
    raises ValueError for missing fields or integrand mesh indices outside [0, 10).
    """
    s = name.split("_")
    head = s[0]
    if name == "DGT":
        return dgt(ms)
    if head in _NFIELDS and len(s) < _NFIELDS[head]:
        # imsrg++ reads opnamesplit[k] unchecked here
        raise ValueError(f"0vbb operator '{name}': {head} needs at least {_NFIELDS[head]} '_'-separated fields")
    if head == "M0nu":
        kind = s[1]
        if kind == "C":
            return contact(ms, _num(s[2], float), _num(s[3], int))
        Ec = _num(s[2], float)
        if kind not in _LIGHT:
            return None
        if len(s) == 4:
            return _LIGHT[kind](ms, Ec, s[3], _FF_DEFAULT[kind])
        if len(s) == 5 and s[4] in _FF_LIGHT.get(kind, {}):
            return _LIGHT[kind](ms, Ec, s[3], _FF_LIGHT[kind][s[4]])
        return None
    if head == "M0nuHeavy":
        kind, src, ff = s[1], s[2], s[3]
        if kind == "GT" and ff in ("AA", "AP", "PP"):
            return gamow_teller_heavy(ms, src, _FF_LIGHT["GT"][ff])
        if kind == "F":
            return fermi_heavy(ms, src, hF_VV)
        if kind == "T" and ff in ("AP", "PP"):
            return tensor_heavy(ms, src, _FF_LIGHT["T"][ff])
        return None
    if head == "M0nuIntegrand":
        kind = s[1]
        if kind == "C":
            return contact_integrand(ms, _num(s[2], float), _num(s[3], int), _num(s[4], int), _num(s[5], int))
        if kind not in _FF_DEFAULT:
            return None
        return integrand_operator(ms, kind, _num(s[2], float), _FF_DEFAULT[kind], _num(s[4], int), _num(s[5], int))
    if head == "M0nuR":
        return gamow_teller_r(ms, _num(s[1], float), _num(s[2], float))
    if head == "DGTR":
        return dgt_r(ms, _num(s[1], float))
    if head == "DGTRLocal":
        return dgt_r_surface_localization(ms, _num(s[1], float))
    return None
