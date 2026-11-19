"""Wigner 3j/6j/9j symbols and Clebsch-Gordan coefficients.

Conventions follow imsrg++ AngMom.cc (which calls GSL).  Two flavours are provided:

* scalar functions (``sixj``, ``ninej``, ``cg``, ...) taking ordinary (possibly
  half-integer) angular momenta.  They are evaluated with exact integer
  arithmetic and cached, so they are accurate to the last bit.
* ``sixj_array`` taking numpy arrays of *doubled* angular momenta, for building
  large tables (e.g. the 6j table used by the Pandya transformation).
"""
from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt

import numpy as np
from scipy.special import gammaln


def phase(x):
    """(-1)^x for integer x."""
    return -1 if int(x) % 2 else 1


def triangle2(a, b, c):
    """Triangle condition for doubled angular momenta a, b, c."""
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def triangle(j1, j2, j3):
    """Triangle condition, same rounding as AngMom::Triangle."""
    a, b, c = round(2 * j1), round(2 * j2), round(2 * j3)
    return a + b >= c and abs(a - b) <= c


def _two(x):
    t = round(2 * x)
    if abs(2 * x - t) > 1e-8:
        raise ValueError(f"{x} is not a multiple of 1/2")
    return t


def _delta2(a, b, c):
    """Squared triangle coefficient for doubled arguments, as a Fraction."""
    return Fraction(factorial((a + b - c) // 2) * factorial((a - b + c) // 2) * factorial((-a + b + c) // 2),
                    factorial((a + b + c) // 2 + 1))


@lru_cache(maxsize=None)
def sixj2(a, b, c, d, e, f):
    """6j symbol {a b c; d e f} with doubled integer arguments."""
    if not (triangle2(a, b, c) and triangle2(a, e, f) and triangle2(d, b, f) and triangle2(d, e, c)):
        return 0.0
    tmin = max(a + b + c, a + e + f, d + b + f, d + e + c) // 2
    tmax = min(a + b + d + e, b + c + e + f, c + a + f + d) // 2
    s = 0
    for t in range(tmin, tmax + 1):
        den = (factorial(t - (a + b + c) // 2) * factorial(t - (a + e + f) // 2)
               * factorial(t - (d + b + f) // 2) * factorial(t - (d + e + c) // 2)
               * factorial((a + b + d + e) // 2 - t) * factorial((b + c + e + f) // 2 - t)
               * factorial((c + a + f + d) // 2 - t))
        s += Fraction((-1) ** t * factorial(t + 1), den)
    if s == 0:
        return 0.0
    tri = _delta2(a, b, c) * _delta2(a, e, f) * _delta2(d, b, f) * _delta2(d, e, c)
    val = sqrt(s * s * tri)
    return val if s > 0 else -val


@lru_cache(maxsize=None)
def threej2(a, b, c, ma, mb, mc):
    """3j symbol (a b c; ma mb mc), doubled integer arguments."""
    if ma + mb + mc != 0 or not triangle2(a, b, c):
        return 0.0
    if abs(ma) > a or abs(mb) > b or abs(mc) > c:
        return 0.0
    if (a + ma) % 2 or (b + mb) % 2 or (c + mc) % 2:
        return 0.0
    kmin = max(0, (b - c - ma) // 2, (a - c + mb) // 2)
    kmax = min((a + b - c) // 2, (a - ma) // 2, (b + mb) // 2)
    s = 0
    for k in range(kmin, kmax + 1):
        den = (factorial(k) * factorial((a + b - c) // 2 - k) * factorial((a - ma) // 2 - k)
               * factorial((b + mb) // 2 - k) * factorial((c - b + ma) // 2 + k) * factorial((c - a - mb) // 2 + k))
        s += Fraction((-1) ** k, den)
    if s == 0:
        return 0.0
    pre = (_delta2(a, b, c) * factorial((a + ma) // 2) * factorial((a - ma) // 2) * factorial((b + mb) // 2)
           * factorial((b - mb) // 2) * factorial((c + mc) // 2) * factorial((c - mc) // 2))
    val = sqrt(s * s * pre)
    sign = phase((a - b - mc) // 2)
    return sign * val if s > 0 else -sign * val


@lru_cache(maxsize=None)
def ninej2(a, b, c, d, e, f, g, h, i):
    """9j symbol {a b c; d e f; g h i}, doubled integer arguments."""
    if not (triangle2(a, b, c) and triangle2(d, e, f) and triangle2(g, h, i)
            and triangle2(a, d, g) and triangle2(b, e, h) and triangle2(c, f, i)):
        return 0.0
    xmin = max(abs(a - i), abs(b - f), abs(d - h))
    xmax = min(a + i, b + f, d + h)
    s = 0.0
    for x in range(xmin, xmax + 1, 2):
        # x is doubled, so (-1)^{2x} -> (-1)^x
        s += phase(x) * (x + 1) * sixj2(a, d, g, h, i, x) * sixj2(b, e, h, d, x, f) * sixj2(c, f, i, x, a, b)
    return s


def sixj(j1, j2, j3, J1, J2, J3):
    return sixj2(_two(j1), _two(j2), _two(j3), _two(J1), _two(J2), _two(J3))


def ninej(j1, j2, j12, j3, j4, j34, j13, j24, J):
    return ninej2(_two(j1), _two(j2), _two(j12), _two(j3), _two(j4), _two(j34), _two(j13), _two(j24), _two(J))


def norm_ninej(j1, j2, j12, j3, j4, j34, j13, j24, J):
    """sqrt((2j12+1)(2j34+1)(2j13+1)(2j24+1)) * 9j, as AngMom::NormNineJ."""
    return sqrt((2 * j12 + 1) * (2 * j34 + 1) * (2 * j13 + 1) * (2 * j24 + 1)) * ninej(j1, j2, j12, j3, j4, j34, j13, j24, J)


def threej(j1, j2, j3, m1, m2, m3):
    return threej2(_two(j1), _two(j2), _two(j3), _two(m1), _two(m2), _two(m3))


def cg(ja, ma, jb, mb, J, M):
    """Clebsch-Gordan <ja ma jb mb | J M>."""
    return phase(round(ja - jb + M)) * sqrt(2 * J + 1) * threej(ja, jb, J, ma, mb, -M)


# ----------------------------------------------------------------------------
# Vectorized 6j for large tables
# ----------------------------------------------------------------------------

def sixj_array(a, b, c, d, e, f):
    """Vectorized 6j {a b c; d e f} for integer arrays of *doubled* angular momenta.

    Uses the Racah formula with log-factorials in float64.  For the j values
    met in nuclear structure (j <= ~30) the absolute error is ~1e-13 or better,
    comparable to the GSL routine used by imsrg++.
    """
    a, b, c, d, e, f = np.broadcast_arrays(*(np.asarray(x, dtype=np.int64) for x in (a, b, c, d, e, f)))
    shape = a.shape
    a, b, c, d, e, f = (x.ravel() for x in (a, b, c, d, e, f))

    def tri_ok(x, y, z):
        return (np.abs(x - y) <= z) & (z <= x + y) & ((x + y + z) % 2 == 0)

    ok = tri_ok(a, b, c) & tri_ok(a, e, f) & tri_ok(d, b, f) & tri_ok(d, e, c)
    out = np.zeros(a.shape, dtype=np.float64)
    if not ok.any():
        return out.reshape(shape)
    a, b, c, d, e, f = (x[ok] for x in (a, b, c, d, e, f))

    def ldelta(x, y, z):
        return 0.5 * (gammaln((x + y - z) // 2 + 1) + gammaln((x - y + z) // 2 + 1)
                      + gammaln((-x + y + z) // 2 + 1) - gammaln((x + y + z) // 2 + 2))

    lpre = ldelta(a, b, c) + ldelta(a, e, f) + ldelta(d, b, f) + ldelta(d, e, c)
    s1, s2, s3, s4 = (a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2
    r1, r2, r3 = (a + b + d + e) // 2, (b + c + e + f) // 2, (c + a + f + d) // 2
    tmin = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))
    tmax = np.minimum(np.minimum(r1, r2), r3)
    nterm = tmax - tmin + 1
    total = np.zeros(a.shape, dtype=np.float64)
    for k in range(int(nterm.max())):
        t = tmin + k
        valid = k < nterm
        tt = np.where(valid, t, tmin)
        lterm = (gammaln(tt + 2) - gammaln(tt - s1 + 1) - gammaln(tt - s2 + 1) - gammaln(tt - s3 + 1)
                 - gammaln(tt - s4 + 1) - gammaln(r1 - tt + 1) - gammaln(r2 - tt + 1) - gammaln(r3 - tt + 1))
        term = np.where(tt % 2 == 0, 1.0, -1.0) * np.exp(lterm + lpre)
        total += np.where(valid, term, 0.0)
    out[ok] = total
    return out.reshape(shape)
