"""Talmi-Moshinsky brackets (port of AngMom::Moshinsky and ModelSpace::GetMoshinsky).

Algorithm of Buck et al., Nucl. Phys. A 600 (1996) 387, with the phase changed
to Moshinsky's convention.  Brackets are <N L, n l | n1 l1, n2 l2>_lam for equal
masses (beta = pi/4).
"""
from functools import lru_cache
from math import atan, cos, sin, sqrt, factorial

from .wigner import cg, ninej, phase

MOSH_BETA_1 = atan(1.0)


def _double_fact(x):
    r = 1
    while x > 1:
        r *= x
        x -= 2
    return r


@lru_cache(maxsize=None)
def _moshinsky_raw(N, L, n, l, n1, l1, n2, l2, lam, B=MOSH_BETA_1):
    f1 = 2 * n1 + l1
    f2 = 2 * n2 + l2
    F = 2 * N + L
    f = 2 * n + l
    if f1 + f2 != f + F:
        return 0.0
    cB, sB = cos(B), sin(B)
    mosh1 = phase((l1 + l2 + L + l) // 2) / 2.0 ** ((l1 + l2 + L + l) / 4.0)
    mosh1 *= sqrt(factorial(n1) * factorial(n2) * factorial(N) * factorial(n))
    mosh1 *= sqrt(_double_fact(2 * (n1 + l1) + 1))
    mosh1 *= sqrt(_double_fact(2 * (n2 + l2) + 1))
    mosh1 *= sqrt(_double_fact(2 * (N + L) + 1))
    mosh1 *= sqrt(_double_fact(2 * (n + l) + 1))

    mosh2 = 0.0
    for la in range(0, min(f1, F) + 1):
        for lb in range((la + l1) % 2, min(l1 + la, f1 - la) + 1, 2):
            cg_ab = cg(la, 0, lb, 0, l1, 0)
            if cg_ab == 0:
                continue
            amax = (f1 - la - lb) // 2
            if amax < 0:
                continue
            for lc in range((la + L) % 2, min(la + L, F - la) + 1, 2):
                cg_ac = cg(la, 0, lc, 0, L, 0)
                if cg_ac == 0:
                    continue
                ldmax = min(min(lb + l, l2 + lc), f2 - F + 2 * amax + la)
                for ld in range((lb + l) % 2, ldmax + 1, 2):
                    cg_bd = cg(lb, 0, ld, 0, l, 0)
                    if cg_bd == 0:
                        continue
                    cg_cd = cg(lc, 0, ld, 0, l2, 0)
                    if cg_cd == 0:
                        continue
                    nj = ninej(la, lb, l1, lc, ld, l2, L, l, lam)
                    pre = (phase(la + lb + lc) * 2.0 ** ((la + lb + lc + ld) / 2.0) * nj
                           * cg_ab * cg_ac * cg_bd * cg_cd
                           * (2 * la + 1) * (2 * lb + 1) * (2 * lc + 1) * (2 * ld + 1))
                    mosh3 = 0.0
                    for a in range(0, amax + 1):
                        b = (f1 - 2 * a - la - lb) // 2
                        c = (F - 2 * a - la - lc) // 2
                        d = (f2 - F + 2 * a + la - ld) // 2
                        if b < 0 or c < 0 or d < 0:
                            continue
                        mosh3 += (sB ** (2 * a + la + 2 * d + ld) * cB ** (2 * b + lb + 2 * c + lc)
                                  / (factorial(a) * _double_fact(2 * (a + la) + 1)
                                     * factorial(b) * _double_fact(2 * (b + lb) + 1)
                                     * factorial(c) * _double_fact(2 * (c + lc) + 1)
                                     * factorial(d) * _double_fact(2 * (d + ld) + 1)))
                    mosh2 += mosh3 * pre
    return phase(l + L + lam) * mosh1 * mosh2


def moshinsky(N, Lam, n, lam, n1, l1, n2, l2, L):
    """<N Lam, n lam | n1 l1, n2 l2>_L, canonicalized like ModelSpace::GetMoshinsky."""
    ph = 1
    switches = 10
    while switches > 0:
        switches = 0
        if n2 > n1 or (n2 == n1 and l2 > l1):
            n1, n2 = n2, n1
            l1, l2 = l2, l1
            ph *= phase(Lam + L)
            switches += 1
        if n > N or (n == N and lam > Lam):
            n, N = N, n
            lam, Lam = Lam, lam
            ph *= phase(l1 + L)
            switches += 1
        if (n1 > N or (n1 == N and l1 > Lam) or (n1 == N and l1 == Lam and n2 > n)
                or (n1 == N and l1 == Lam and n2 == n and l2 > lam)):
            n1, N = N, n1
            l1, Lam = Lam, l1
            n2, n = n, n2
            l2, lam = lam, l2
            switches += 1
    return ph * _moshinsky_raw(N, Lam, n, lam, n1, l1, n2, l2, L)
