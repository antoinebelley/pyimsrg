"""Partial-wave decomposition of scalar two-body operators (port of imsrg_util/Pwd.cc).

A scalar operator in momentum space is split as V = sum_i Psi_i(p, p', z) Omega_i with the six
spin structures Omega_i = central, spin-spin, spin-orbit, sigma_L, tensor, sigma_k
(Nucl. Phys. A 176 (1971) 413).  The angular integrals
    A^l_J(p, p') = pi * int_{-1}^{1} dz Psi(p, p', z) z^l P_J(z)
are tabulated on the momentum mesh (PWD::calcA / PrecalculateA) and combined into the
relative-frame kernel W_{S L L' J}(p, p') (PWD::getW).  Everything is vectorized over the
(p, p') mesh: potentials and regulators are numpy functions of broadcast arrays (p, pp, z).

Gauss-Legendre meshes reproduce gsl_integration_glfixed: sizes with a tabulated rule in GSL
are exact, the others use GSL's Newton iteration with its 1e-10 tolerance, whose weights are
off by up to ~1e-7 (relative) for n=500-1000.  Reproducing that is needed to agree with
imsrg++ beyond ~1e-8.
"""
import math
import sys
from functools import lru_cache

import numpy as np

from ..physconst import HBARC, PI

TYPES = ("central", "spin-spin", "spin-orbit", "sigma_L", "tensor", "sigma_k")
TYPES_LMAX = {"central": 0, "spin-spin": 0, "spin-orbit": 0, "sigma_L": 2, "tensor": 1, "sigma_k": 1}

# n for which glfixed.c has a precomputed (exact) table
GSL_TABULATED = set(range(2, 21)) | {32, 64, 96, 100, 128, 256, 512, 1024}


# ----------------------------------------------------------------------------- quadrature

def _gsl_newton_table(n, eps=1e-10):
    """Positive abscissae/weights of glfixed.c:gauss_legendre_tbl (same arithmetic and tolerance)."""
    m = (n + 1) >> 1
    t0 = 1.0 - (1.0 - 1.0 / n) / (8.0 * n * n)
    t1 = 1.0 / (4.0 * n + 2.0)
    ltbl = [0.0, 0.0] + [(k - 1) / k for k in range(2, n + 1)]
    x = np.zeros(m)
    w = np.zeros(m)
    for i in range(1, m + 1):
        x0 = math.cos(math.pi * ((i << 2) - 1) * t1) * t0
        j, w0 = 0, 0.0
        while True:
            P_1, P0 = 1.0, x0
            for k in range(2, n + 1):
                P_2, P_1 = P_1, P0
                t2 = x0 * P_1
                P0 = t2 + ltbl[k] * (t2 - P_2)
            dpdx = ((x0 * P0 - P_1) * n) / (x0 * x0 - 1.0)
            x1 = x0 - P0 / dpdx
            w1 = 2.0 / ((1.0 - x1 * x1) * dpdx * dpdx)
            if j == 0:
                w0 = 2.0 / ((1.0 - x0 * x0) * dpdx * dpdx)
            dx, dw = x0 - x1, w0 - w1
            x0, w0 = x1, w1
            j += 1
            if not ((abs(dx) > eps or abs(dw) > eps) and j < 100):
                break
        x[m - i] = x1
        w[m - i] = w1
    return x, w


def _exact_table(n):
    """Positive abscissae/weights correctly rounded (GSL's tabulated rules): float Newton, then mpmath polish."""
    m = (n + 1) >> 1
    x0 = np.polynomial.legendre.leggauss(n)[0][n - m:]
    try:
        import mpmath
    except ImportError:  # double-precision Newton only, ~1e-13
        P = np.polynomial.legendre.Legendre.basis(n)
        for _ in range(2):
            x0 = x0 - P(x0) / P.deriv()(x0)
        dP = P.deriv()(x0)
        return x0, 2.0 / ((1.0 - x0 * x0) * dP * dP)
    xs, ws = np.zeros(m), np.zeros(m)
    with mpmath.workdps(32):
        for i, xf in enumerate(x0):
            x = mpmath.mpf(float(xf))
            for it in range(3):
                p0, p1 = mpmath.mpf(1), x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                if it < 2:
                    x -= p1 / dp
            xs[i] = float(x)
            ws[i] = float(2 / ((1 - x * x) * dp * dp))
    return xs, ws


@lru_cache(maxsize=None)
def _gl_table(n):
    return _exact_table(n) if n in GSL_TABULATED else _gsl_newton_table(n)


def gl_fixed(n, a, b):
    """All n points/weights of gsl_integration_glfixed_point(a, b, i, ...), i = 0..n-1 (ascending)."""
    x, w = _gl_table(n)
    A, B = (b - a) / 2.0, (a + b) / 2.0
    if n % 2:
        xs = np.concatenate([B - A * x[:0:-1], B + A * x])
        ws = np.concatenate([A * w[:0:-1], A * w])
    else:
        xs = np.concatenate([B - A * x[::-1], B + A * x])
        ws = np.concatenate([A * w[::-1], A * w])
    return xs, ws


def legendre_table(lmax, z):
    """P_l(z) for l = 0..lmax (gsl_sf_legendre_Pl recursion), shape (lmax+1, len(z))."""
    z = np.asarray(z, dtype=np.float64)
    P = np.zeros((lmax + 1, z.size))
    P[0] = 1.0
    if lmax >= 1:
        P[1] = z
    if lmax >= 2:
        P[2] = 0.5 * (3.0 * z * z - 1.0)
    for l in range(3, lmax + 1):
        P[l] = (z * (2 * l - 1) * P[l - 1] - (l - 1) * P[l - 2]) / l
    return P


# ----------------------------------------------------------------------------- regulators

def regulator_local(q, cutoff, power):
    return np.exp(-np.power(q * HBARC / cutoff, 2 * power))


def regulator_nonlocal(p, pp, cutoff, power):
    return np.exp(-np.power(p * HBARC / cutoff, 2 * power)) * np.exp(-np.power(pp * HBARC / cutoff, 2 * power))


def _cdiv(a, b):
    """C integer division (truncation toward zero), used where Pwd.cc divides ints."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


# ----------------------------------------------------------------------------- PWD

class PWD:
    """Port of the PWD class.  Potentials are vectorized callables f(p, pp, z) (p in fm^-1)."""

    def __init__(self):
        self.potentials = {}
        self.regulator = None
        self.A = {}
        self.momentum_mesh_size = self.angular_mesh_size = 0
        self.max_momentum = 0.0

    def initialize_momentum_mesh(self, size):
        self.momentum_mesh_size = size

    def initialize_angular_mesh(self, size):
        self.angular_mesh_size = size

    def set_max_momentum(self, pmax):
        self.max_momentum = pmax

    def momentum_mesh(self, truncate=False):
        """Mesh on [0, max_momentum].  integrate_dq/dq_pp store the cutoff in an int (truncate=True)."""
        pmax = int(self.max_momentum) if truncate else self.max_momentum
        return gl_fixed(self.momentum_mesh_size, 0.0, pmax)

    def set_potential(self, func, ptype):
        if ptype not in TYPES:
            raise ValueError(f"unknown potential type {ptype}")
        self.potentials[ptype] = func

    def set_regulator(self, cutoff, power, rtype):
        if rtype == "local":
            self.regulator = lambda p, pp, z: regulator_local(np.sqrt(p * p + pp * pp - 2 * p * pp * z), cutoff, power)
        elif rtype == "nonlocal":
            self.regulator = lambda p, pp, z: regulator_nonlocal(p, pp, cutoff, power)

    def calc_A(self, e2max, lmax, chunk=2_000_000):
        """PWD::calcA: A[type][J, l] (n x n, symmetric), J = 0..e2max+1, l = 0..min(lmax_type, lmax)."""
        p, _ = self.momentum_mesh()
        z, wz = gl_fixed(self.angular_mesh_size, -1.0, 1.0)
        n, nz = len(p), len(z)
        Jmax = e2max + 1
        PJ = legendre_table(Jmax, z)
        # like PrecalculateA, only index_p <= index_pp is evaluated; GetA swaps the indices
        iu, ju = np.triu_indices(n)
        step = max(1, chunk // nz)
        for ptype in TYPES:
            if ptype not in self.potentials:
                continue
            lt = min(TYPES_LMAX[ptype], lmax)
            Q = np.stack([(wz * z ** l)[None, :] * PJ for l in range(lt + 1)], axis=0)  # [l, J, k]
            Q = Q.reshape(-1, nz).T  # [k, (l, J)]
            out = np.zeros((n, n, Q.shape[1]))
            for k0 in range(0, len(iu), step):
                i, j = iu[k0:k0 + step], ju[k0:k0 + step]
                P_, PP_, Z_ = p[i, None], p[j, None], z[None, :]
                V = self.potentials[ptype](P_, PP_, Z_)
                if self.regulator is not None:
                    V = V * self.regulator(P_, PP_, Z_)
                V = np.broadcast_to(V, (len(i), nz))
                out[i, j] = PI * (V @ Q)
            out[ju, iu] = out[iu, ju]
            self.A[ptype] = out.reshape(n, n, lt + 1, Jmax + 1).transpose(3, 2, 0, 1).copy()

    def clear_A(self):
        self.A = {}

    def _get_A(self, ptype, J, l):
        tab = self.A[ptype]
        if J < 0 or J >= tab.shape[0] or l >= tab.shape[1]:
            raise KeyError(f"A integral ({ptype}, J={J}, l={l}) was not precalculated")
        return tab[J, l]

    def get_W(self, S, L, Lp, J, p=None):
        """PWD::getW on the whole momentum mesh: W[i, j] with p = p_i (bra), pp = p_j (ket); None if zero."""
        if p is None:
            p, _ = self.momentum_mesh()
        P, PP = p[:, None], p[None, :]
        W = None
        for ptype in TYPES:
            if ptype in self.potentials:
                w = _DECOMPOSITION[ptype](self, P, PP, S, L, Lp, J)
                if w is not None:
                    W = w if W is None else W + w
        return W


# --------------------------------------------------- the six decompositions (Pwd.cc, same branches)

def _central(pwd, p, pp, S, L, Lp, J):
    A = lambda j, l: pwd._get_A("central", j, l)
    if (S == 0 and L == J and Lp == J) or (S == 1 and L == Lp and L in (J, J - 1, J + 1)):
        return 2 * A(L, 0)
    return None


def _spin_spin(pwd, p, pp, S, L, Lp, J):
    A = lambda j, l: pwd._get_A("spin-spin", j, l)
    if S == 0 and L == J and Lp == J:
        return -6 * A(J, 0)
    if S == 1 and L == Lp and L in (J, J - 1, J + 1):
        return 2 * A(L, 0)
    return None


def _spin_orbit(pwd, p, pp, S, L, Lp, J):
    A = lambda j, l: pwd._get_A("spin-orbit", j, l)
    if S == 1 and L == Lp:
        if L == J:
            return 2 * p * pp / (2 * J + 1) * (A(J + 1, 0) - A(J - 1, 0))
        if L == J - 1:
            return 2 * p * pp * (J - 1) / (2 * J + 1) * (A(J - 2, 0) - A(J, 0))
        if L == J + 1:
            return 2 * p * pp * (J + 2) / (2 * J + 1) * (A(J + 2, 0) - A(J, 0))
    return None


def _sigma_L(pwd, p, pp, S, L, Lp, J):
    A = lambda j, l: pwd._get_A("sigma_L", j, l)
    p2pp2 = p * p * pp * pp
    if S == 0 and L == J and Lp == J:
        return 2 * p2pp2 * (A(J, 2) - A(J, 0))
    if S == 1:
        if L == Lp:
            if L == J:
                c = _cdiv(J - 1, 2 * J + 1)
                return 2 * p2pp2 * (-A(J, 0) + c * A(J + 1, 1) + c * A(J - 1, 1))
            if L == J - 1:
                return 2 * p2pp2 * (_cdiv(2 * J - 1, 2 * J + 1) * A(J - 1, 0) - _cdiv(2, 2 * J + 1) * A(J, 1) - A(J - 1, 1))
            if L == J + 1:
                return 2 * p2pp2 * (_cdiv(2 * J + 3, 2 * J + 1) * A(J + 1, 0) - _cdiv(2, 2 * J + 1) * A(J, 1) - A(J + 1, 1))
        elif (Lp == J - 1 and L == J + 1) or (Lp == J + 1 and L == J - 1):
            return 4 * p2pp2 * math.sqrt(J * (J + 1)) / (2 * J + 1) / (2 * J + 1) * (A(J + 1, 0) - A(J - 1, 0))
    return None


def _tensor(pwd, p, pp, S, L, Lp, J):
    A = lambda j, l: pwd._get_A("tensor", j, l)
    s2 = p * p + pp * pp
    if S == 0 and L == J and Lp == J:
        return 2 * (-s2 * A(J, 0) + 2 * p * pp * A(J, 1))
    if S == 1:
        if L == Lp:
            if L == J:
                return 2 * (s2 * A(J, 0) - 2 * p * pp / (2 * J + 1) * (J * A(J + 1, 0) + (J + 1) * A(J - 1, 0)))
            if L == J - 1:
                return 2 * (s2 * A(J - 1, 0) - 2 * p * pp * A(J, 0)) / (2 * J + 1)
            if L == J + 1:
                return 2 * (-s2 * A(J + 1, 0) + 2 * p * pp * A(J, 0)) / (2 * J + 1)
        elif Lp == J + 1 and L == J - 1:
            return -4 * (math.sqrt(J * (J + 1)) / (2 * J + 1)) * (p * p * A(J + 1, 0) + pp * pp * A(J - 1, 0) - 2 * p * pp * A(J, 0))
        elif Lp == J - 1 and L == J + 1:
            return -4 * (math.sqrt(J * (J + 1)) / (2 * J + 1)) * (p * p * A(J - 1, 0) + pp * pp * A(J + 1, 0) - 2 * p * pp * A(J, 0))
    return None


def _sigma_k(pwd, p, pp, S, L, Lp, J):
    # Pwd.cc writes the diagonal prefactors as 1 / 2 (integer division): those terms vanish.
    A = lambda j, l: pwd._get_A("sigma_k", j, l)
    if S == 0 and L == J and Lp == J:
        return 0.0 * A(J, 0) * A(J, 1)
    if S == 1:
        if L == Lp:
            if L == J:
                return 0.0 * (A(J, 0) + A(J + 1, 0) + A(J - 1, 0))
            if L == J - 1:
                return 0.0 * (A(J - 1, 0) + A(J, 0))
            if L == J + 1:
                return 0.0 * (A(J + 1, 0) + A(J, 0))
        elif Lp == J - 1 and L == J + 1:
            return math.sqrt(J * (J + 1)) / (2 * J + 1) * (p * p * A(J + 1, 0) + pp * pp * A(J - 1, 0) + 2 * p * pp * A(J, 0))
        elif Lp == J + 1 and L == J - 1:
            return math.sqrt(J * (J + 1)) / (2 * J + 1) * (p * p * A(J - 1, 0) + pp * pp * A(J + 1, 0) + 2 * p * pp * A(J, 0))
    return None


_DECOMPOSITION = {"central": _central, "spin-spin": _spin_spin, "spin-orbit": _spin_orbit,
                  "sigma_L": _sigma_L, "tensor": _tensor, "sigma_k": _sigma_k}
