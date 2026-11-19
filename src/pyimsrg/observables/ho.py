"""Harmonic-oscillator radial functions and reduced one-body matrix elements.

Radial functions follow imsrg_util::HO_Radial_psi (positive at the origin):
    R_nl(r) = N r^l exp(-r^2/2) L_n^{l+1/2}(r^2)     (r in units of b)

Reduced matrix elements use Edmonds' convention
    <j'm'|T^k_q|jm> = (-1)^(j'-m') (j' k j; -m' q m) <j'||T^k||j>.
"""
from functools import lru_cache
from math import factorial, sqrt, pi, gamma as tgamma

import numpy as np
from scipy.special import eval_genlaguerre, gamma

from ..angmom.wigner import sixj, phase, threej

_R_MAX = 30.0
_NPTS = 800


@lru_cache(maxsize=1)
def _grid():
    x, w = np.polynomial.legendre.leggauss(_NPTS)
    r = 0.5 * _R_MAX * (x + 1.0)
    return r, 0.5 * _R_MAX * w


def _norm(n, l):
    # 2 sqrt( n! 2^(n+l) / sqrt(pi) / (2n+2l+1)!! )   (b = 1)
    df = 1.0
    for k in range(2 * n + 2 * l + 1, 0, -2):
        df *= k
    return 2.0 * sqrt(factorial(n) * 2.0 ** (n + l) / sqrt(pi) / df)


def radial(n, l, r):
    return _norm(n, l) * r ** l * np.exp(-0.5 * r * r) * eval_genlaguerre(n, l + 0.5, r * r)


def radial_deriv(n, l, r):
    x = r * r
    L = eval_genlaguerre(n, l + 0.5, x)
    dL = -eval_genlaguerre(n - 1, l + 1.5, x) if n > 0 else 0.0 * x
    e = np.exp(-0.5 * x)
    rl = r ** l
    rlm1 = l * r ** (l - 1) if l > 0 else 0.0 * r
    return _norm(n, l) * e * (rlm1 * L - r * rl * L + 2 * r * rl * dL)


@lru_cache(maxsize=None)
def grad_reduced_orbital(n1, l1, n2, l2):
    """<n1 l1 || grad || n2 l2> for spinless HO states (b = 1)."""
    r, w = _grid()
    if l1 == l2 + 1:
        f = radial_deriv(n2, l2, r) - (l2 / r) * radial(n2, l2, r)
        return sqrt(l2 + 1) * float(np.sum(w * r * r * radial(n1, l1, r) * f))
    if l1 == l2 - 1:
        f = radial_deriv(n2, l2, r) + ((l2 + 1) / r) * radial(n2, l2, r)
        return -sqrt(l2) * float(np.sum(w * r * r * radial(n1, l1, r) * f))
    return 0.0


@lru_cache(maxsize=None)
def r_power_integral(n1, l1, n2, l2, k):
    """Radial integral  int R_n1l1 r^k R_n2l2 r^2 dr  (b = 1)."""
    r, w = _grid()
    return float(np.sum(w * r ** (k + 2) * radial(n1, l1, r) * radial(n2, l2, r)))


def spin_orbit_coupled_reduced(l1, j2_1, l2, j2_2, k, red_orbital):
    """<l1 1/2 j1 || T^k(orbital) || l2 1/2 j2> from the orbital reduced element (Edmonds 7.1.7)."""
    j1, j2 = j2_1 / 2.0, j2_2 / 2.0
    return (phase(round(l1 + 0.5 + j2 + k)) * sqrt((2 * j1 + 1) * (2 * j2 + 1))
            * sixj(l1, j1, 0.5, j2, l2, k) * red_orbital)


def grad_reduced_matrix(ms):
    """norb x norb matrix of <a||grad||b> (dimensionless, b=1), zero unless tz_a == tz_b."""
    key = ("grad_reduced",)
    if key in ms.cache:
        return ms.cache[key]
    N = ms.norbits
    D = np.zeros((N, N))
    for a in range(N):
        for b in range(N):
            if ms.tz2[a] != ms.tz2[b] or abs(int(ms.l[a]) - int(ms.l[b])) != 1:
                continue
            red = grad_reduced_orbital(int(ms.n[a]), int(ms.l[a]), int(ms.n[b]), int(ms.l[b]))
            if red == 0.0:
                continue
            D[a, b] = spin_orbit_coupled_reduced(int(ms.l[a]), int(ms.j2[a]), int(ms.l[b]), int(ms.j2[b]), 1, red)
    ms.cache[key] = D
    return D


@lru_cache(maxsize=None)
def radial_integral(na, la, nb, lb, L):
    """int R_na,la r^L R_nb,lb r^2 dr (b = 1), Suhonen eq. (6.41) as in imsrg_util::RadialIntegral.

    Like imsrg++, the closed form is used whenever la+lb+L is even (it is only exact for
    L >= |la-lb|); otherwise the integral is done by quadrature (RadialIntegral_RpowK).
    """
    if (la + lb + L) % 2:
        return r_power_integral(na, la, nb, lb, L)
    tau_a = max((lb - la + L) // 2, 0)
    tau_b = max((la - lb + L) // 2, 0)
    smin = max(na - tau_a, nb - tau_b, 0)
    smax = min(na, nb)
    f = lambda x: float(factorial(x))
    term1 = (phase(na + nb) * f(tau_a) * f(tau_b)
             * sqrt(f(na) * f(nb) / (tgamma(na + la + 1.5) * tgamma(nb + lb + 1.5))))
    term2 = 0.0
    for s in range(smin, smax + 1):
        term2 += tgamma(0.5 * (la + lb + L) + s + 1.5) / (f(s) * f(na - s) * f(nb - s) * f(s + tau_a - na) * f(s + tau_b - nb))
    return term1 * term2


def r_reduced_matrix(ms):
    """norb x norb matrix of <a||r||b> = <a||r C^1||b> (b = 1), zero unless tz_a == tz_b."""
    key = ("r_reduced",)
    if key in ms.cache:
        return ms.cache[key]
    N = ms.norbits
    D = np.zeros((N, N))
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    for a, b in zip(*np.nonzero((tz2[:, None] == tz2[None, :]) & (np.abs(l[:, None] - l[None, :]) == 1))):
        la, lb = int(l[a]), int(l[b])
        # <la||C^1||lb> = (-1)^la sqrt((2la+1)(2lb+1)) (la 1 lb; 0 0 0)
        c1 = phase(la) * sqrt((2 * la + 1) * (2 * lb + 1)) * float(threej(la, 1, lb, 0, 0, 0))
        red = radial_integral(int(n[a]), la, int(n[b]), lb, 1) * c1
        D[a, b] = spin_orbit_coupled_reduced(la, int(j2[a]), lb, int(j2[b]), 1, red)
    ms.cache[key] = D
    return D
