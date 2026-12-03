"""Parity- (and time-reversal-) violating operators (ports of the imsrg_util functions).

* anapole_moment / anapole_moment_axial (imsrg_util::AnapoleMoment, AnapoleMomentAxial)
* schiff_op, schiff_op_rr2, schiff_op_r3 (imsrg_util::SchiffOp, SchiffOp_rr2, SchiffOp_r3)
* tviolating_potential_op (imsrg_util::TViolatingPotential_Op): the parity- and time-reversal-violating
  one-pion-exchange potential, a rank_J = 0, parity-odd two-body operator (operator name ``VPT_a0_a1_a2``).

Tensor and parity-odd operators hold reduced matrix elements, exactly as filled by imsrg++.
"""
import math
from functools import lru_cache

import numpy as np

from .. import config
from ..angmom.moshinsky import moshinsky
from ..angmom.wigner import ninej, phase, sixj, threej
from ..operator import Operator
from ..physconst import HBARC, M_NUCLEON, M_PION_CHARGED, M_PION_NEUTRAL, NEUTRON_SPIN_G, PI, PROTON_SPIN_G
from .ho import radial, radial_integral
from .onebody import _set_one, oscillator_b2

SQRT2 = math.sqrt(2.0)


def _partners(ms, op):
    return ms.one_body_structure(op.rank_J, op.rank_T, op.parity)


# ---------------------------------------------------------------- anapole moments
def anapole_moment(ms):
    """Anapole moment mu_i r x sigma (PhysRevA.102.052828) without the factor -i sqrt(2) of
    r x sigma = -i sqrt(2) [r Y1 x sigma]^1 (imsrg_util::AnapoleMoment): rank 1, parity odd, anti-hermitian."""
    op = Operator(ms, 1, 0, 1, 2, herm=-1, reduced=True)
    bL = math.sqrt(oscillator_b2(ms))
    M = np.zeros((ms.norbits, ms.norbits))
    partners = _partners(ms, op)
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    for i in range(ms.norbits):
        ji = 0.5 * j2[i]
        mu = PROTON_SPIN_G / 2.0 if tz2[i] < 0 else NEUTRON_SPIN_G / 2.0
        for j in partners[i]:
            if j < i:
                continue
            if abs(int(l[i]) - int(l[j])) > 1 or l[i] == l[j] or tz2[i] != tz2[j] or abs(int(n[i]) - int(n[j])) > 1:
                continue
            jj = 0.5 * j2[j]
            if abs(ji - jj) > 1 or ji + jj < 1:
                continue
            li, lj = int(l[i]), int(l[j])
            r = radial_integral(int(n[i]), li, int(n[j]), lj, 1) * bL
            nj = ninej(li, 0.5, ji, lj, 0.5, jj, 1, 1, 1)
            hat = math.sqrt((2 * ji + 1) * (2 * jj + 1) * (2 * li + 1) * (2 * lj + 1))
            M[i, j] = 3 * SQRT2 * mu * r * hat * nj * phase(li) * threej(li, 1, lj, 0, 0, 0)
            M[j, i] = -phase((int(j2[i]) - int(j2[j])) // 2) * M[i, j]
    return _set_one(op, M)


def anapole_moment_axial(ms, pn="both"):
    """Axial (spin) part of the anapole moment, tz sigma (imsrg_util::AnapoleMomentAxial): rank 1, parity even,
    hermitian; ``pn`` = 'both', 'proton' or 'neutron' (operator names AnapoleAxial, AnapoleAxial_p, AnapoleAxial_n)."""
    op = Operator(ms, 1, 0, 0, 2, herm=1, reduced=True)
    M = np.zeros((ms.norbits, ms.norbits))
    partners = _partners(ms, op)
    l, j2, tz2 = ms.l, ms.j2, ms.tz2
    for i in range(ms.norbits):
        if (pn == "proton" and tz2[i] > 0) or (pn == "neutron" and tz2[i] < 0):
            continue
        ji = 0.5 * j2[i]
        for j in partners[i]:
            if j < i or l[i] != l[j] or tz2[i] != tz2[j]:
                continue
            jj = 0.5 * j2[j]
            if abs(ji - jj) > 1 or ji + jj < 1:
                continue
            hat = math.sqrt((2 * ji + 1) * (2 * jj + 1))
            sj = sixj(0.5, 0.5, 1, ji, jj, int(l[i]))
            # ModelSpace::phase(l + ji + 1.5), an integer
            M[i, j] = int(tz2[i]) * hat * math.sqrt(6) * sj * phase(int(l[i]) + (int(j2[i]) + 3) // 2)
            M[j, i] = phase((int(j2[i]) - int(j2[j])) // 2) * M[i, j]
    return _set_one(op, M)


# ---------------------------------------------------------------- Schiff moment
def _schiff(ms, radial_fn):
    op = Operator(ms, 1, 0, 1, 2, reduced=True)
    M = np.zeros((ms.norbits, ms.norbits))
    partners = _partners(ms, op)
    n, l, j2 = ms.n, ms.l, ms.j2
    for i in ms.proton_orbits:
        ji = 0.5 * j2[i]
        for j in partners[i]:
            if j < i:
                continue
            jj = 0.5 * j2[j]
            r = radial_fn(int(n[i]), int(l[i]), int(n[j]), int(l[j]))
            M[i, j] = (phase((int(j2[j]) + 1) // 2) * math.sqrt((2 * ji + 1) * (2 * jj + 1) * 3 / 4. / PI)
                       * threej(ji, jj, 1.0, 0.5, -0.5, 0) * r)
            M[j, i] = phase((int(j2[i]) - int(j2[j])) // 2) * M[i, j]
    _set_one(op, M)
    return op / 10


def schiff_op(ms, Rms):
    """Schiff moment (r^3 - 5/3 Rms^2 r) Y1 / 10 over protons, e fm^3, PRC 89, 014335 (imsrg_util::SchiffOp)."""
    b2 = oscillator_b2(ms)
    bL, bLp = b2 ** 1.5, b2 ** 0.5
    return _schiff(ms, lambda *a: radial_integral(*a, 3) * bL - 5.0 / 3.0 * radial_integral(*a, 1) * bLp * Rms * Rms)


def schiff_op_rr2(ms, Rms):
    """The -5/3 Rms^2 r Y1 / 10 part of the Schiff moment (imsrg_util::SchiffOp_rr2)."""
    bLp = oscillator_b2(ms) ** 0.5
    return _schiff(ms, lambda *a: -5.0 / 3.0 * radial_integral(*a, 1) * bLp * Rms * Rms)


def schiff_op_r3(ms, Rms):
    """The r^3 Y1 / 10 part of the Schiff moment (imsrg_util::SchiffOp_r3; Rms is not used)."""
    bL = oscillator_b2(ms) ** 1.5
    return _schiff(ms, lambda *a: radial_integral(*a, 3) * bL)


# ---------------------------------------------------------------- T- and P-violating pion exchange
def _yukawa_derivative_integrals(ms):
    """I[n,l,n',l'] = int r^2 R_nl(r) R_n'l'(r) f'(sqrt2 r) dr with f'(x) = -e^(-m x)/x (1 + 1/(m x)) (m in fm^-1),
    by the same rectangle rule as imsrg++ (r = 0.001, 0.011, ... <= 5b, dr = 0.01; R = HO_Radial_psi)."""
    hw = ms.hbar_omega
    bosc = HBARC / math.sqrt(hw * M_NUCLEON)
    mpi = (2 * M_PION_CHARGED + M_PION_NEUTRAL) / 3
    emax = ms.emax
    rs = []
    r, dr, rmax = 0.001, 0.01, 5 * bosc
    while r <= rmax:          # same floating-point accumulation as the C++ loop
        rs.append(r)
        r += dr
    r = np.array(rs)
    x = SQRT2 * r
    fprime = -np.exp(-mpi * x / HBARC) / x * (1 + 1 / (mpi * x / HBARC))
    nl = [(n, l) for n in range(emax + 1) for l in range(0, 2 * emax - 2 * n + 1)]
    psi = {k: radial(k[0], k[1], r / bosc) / bosc ** 1.5 for k in nl}
    w = r * r * fprime * dr
    return {(a[0], a[1], b[0], b[1]): float(np.sum(psi[a] * psi[b] * w)) for a in nl for b in nl}


def tviolating_potential_op(ms, LECs):
    """Parity- and time-reversal-violating one-pion-exchange potential (imsrg_util::TViolatingPotential_Op).

    ``LECs`` = (alpha0, alpha1, alpha2) = g gbar_{0,1,2} m_pi^2 / (8 pi M_N) for the isoscalar, isovector and
    isotensor couplings.  Returns a rank_J = 0, parity-odd, hermitian two-body operator with reduced matrix
    elements (operator name ``VPT_<alpha0>_<alpha1>_<alpha2>``).
    """
    if len(LECs) < 3:
        raise ValueError("TViolatingPotential_Op needs three LECs (alpha0, alpha1, alpha2)")
    a0, a1, a2 = (float(x) for x in LECs[:3])
    op = Operator(ms, 0, 0, 1, 2)
    integral = _yukawa_derivative_integrals(ms)

    def isoA(T, Tp, Tz):
        if T != Tp:
            return 0.0
        return a0 * (4 * T - 3) + 2 * a1 * Tz + 2 * a2 * (T == 1) * ((abs(Tz) == 1) - 2 * (Tz == 0))

    def isoB(T, Tp):
        return 2 * a1 * ((T + Tp) == 1)

    @lru_cache(maxsize=None)
    def spatial(na, la, nb, lb, nc, lc, nd, ld, L, Lp):
        """Relative/CM sum split by the parity of l'_rel: (Q_even, Q_odd)."""
        ebra, eket = 2 * na + la + 2 * nb + lb, 2 * nc + lc + 2 * nd + ld
        Q = [0.0, 0.0]
        emin = min(ebra, eket)
        for Ncm in range(emin // 2 + 1):
            for Lcm in range(emin - 2 * Ncm + 1):
                ecm = 2 * Ncm + Lcm
                for nrel in range((ebra - ecm) // 2 + 1):
                    lrel = ebra - ecm - 2 * nrel
                    m1 = moshinsky(Ncm, Lcm, nrel, lrel, na, la, nb, lb, L)
                    if m1 == 0.0:
                        continue
                    for nprel in range((eket - ecm) // 2 + 1):
                        lprel = eket - ecm - 2 * nprel
                        t3 = threej(lrel, lprel, 1, 0, 0, 0)
                        if t3 == 0.0:
                            continue
                        s6 = sixj(lrel, L, Lcm, Lp, lprel, 1)
                        if s6 == 0.0:
                            continue
                        m2 = moshinsky(Ncm, Lcm, nprel, lprel, nc, lc, nd, ld, Lp)
                        Q[lprel % 2] += (phase(Lcm) * math.sqrt((2 * lrel + 1) * (2 * lprel + 1)) * t3 * s6 * m1 * m2
                                         * integral[(nrel, lrel, nprel, lprel)])
        return tuple(Q)

    def aplusb(S, Sp, lprel_parity, Tz, pn_case):
        s = 0.0
        for Tp in range(abs(Tz), 2):
            asym = 1 - phase(lprel_parity + Sp + Tp)
            if asym == 0:
                continue
            for T in range(abs(Tz), 2):
                iso = 1.0
                if pn_case == "npnp":
                    iso = 0.5
                elif pn_case == "pnpn":
                    iso = 0.5 * phase(T + Tp)
                elif pn_case == "nppn":
                    iso = 0.5 * phase(Tp + 1)
                elif pn_case == "pnnp":
                    iso = 0.5 * phase(T + 1)
                if S + Sp == 1:
                    s += iso * asym * isoA(T, Tp, Tz)
                if S == 1 and Sp == 1:
                    s += iso * asym * isoB(T, Tp) * SQRT2
        return s

    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        tb, tk = ms.channels[chb], ms.channels[chk]
        J, Tz = tb.J, tb.Tz
        M = np.zeros((tb.nkets, tk.nkets))
        for ibra in range(tb.nkets):
            a, b = int(tb.p[ibra]), int(tb.q[ibra])
            na, la, ja, nb, lb, jb = int(n[a]), int(l[a]), 0.5 * j2[a], int(n[b]), int(l[b]), 0.5 * j2[b]
            for iket in range(tk.nkets):
                c, d = int(tk.p[iket]), int(tk.q[iket])
                nc, lc, jc, nd, ld, jd = int(n[c]), int(l[c]), 0.5 * j2[c], int(n[d]), int(l[d]), 0.5 * j2[d]
                pn_case = "".join("p" if tz2[o] == -1 else "n" for o in (a, b, c, d))
                v = 0.0
                for S in (0, 1):
                    for Sp in (0, 1):
                        if S + Sp == 0:
                            continue
                        A = (aplusb(S, Sp, 0, Tz, pn_case), aplusb(S, Sp, 1, Tz, pn_case))
                        if A == (0.0, 0.0):
                            continue
                        for L in range(max(J - S, 0), J + S + 1):
                            nj1 = ninej(la, 0.5, ja, lb, 0.5, jb, L, S, J)
                            if nj1 == 0.0:
                                continue
                            for Lp in range(max(J - Sp, 0), J + Sp + 1):
                                if abs(L - Lp) > 1:
                                    continue
                                s6 = sixj(L, S, J, Sp, Lp, 1)
                                nj2 = ninej(lc, 0.5, jc, ld, 0.5, jd, Lp, Sp, J)
                                if s6 == 0.0 or nj2 == 0.0:
                                    continue
                                Q = spatial(na, la, nb, lb, nc, lc, nd, ld, L, Lp)
                                v += (math.sqrt((2 * S + 1) * (2 * Sp + 1)) * (2 * L + 1) * (2 * Lp + 1) * s6 * nj1 * nj2
                                      * (A[0] * Q[0] + A[1] * Q[1]))
                v *= phase(J) * 2 * math.sqrt(3) * math.sqrt((2 * ja + 1) * (2 * jb + 1) * (2 * jc + 1) * (2 * jd + 1))
                v *= math.sqrt(2 * J + 1.)     # reduced matrix element (parity-odd scalar)
                if a == b:
                    v /= SQRT2
                if c == d:
                    v /= SQRT2
                M[ibra, iket] = v
        op.two.block(ib).copy_(config.to_device(M))
    return op
