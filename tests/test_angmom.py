"""Angular momentum algebra: Wigner symbols vs sympy (exact), Moshinsky brackets vs imsrg++."""
import itertools
import math
import random

import numpy as np
import pytest
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan, wigner_3j, wigner_6j, wigner_9j

from pyimsrg.angmom.moshinsky import moshinsky
from pyimsrg.angmom.wigner import cg, ninej, norm_ninej, sixj, sixj2, sixj_array, threej

HALVES = [Rational(k, 2) for k in range(0, 10)]  # 0 .. 9/2


def _tri(a, b, c):
    return abs(a - b) <= c <= a + b and (a + b + c).is_integer


def _sample_6j(n, rng):
    out = []
    while len(out) < n:
        a, b, d, e = (rng.choice(HALVES) for _ in range(4))
        cs = [c for c in HALVES if _tri(a, b, c) and _tri(d, e, c)]
        fs = [f for f in HALVES if _tri(a, e, f) and _tri(d, b, f)]
        if cs and fs:
            out.append((a, b, rng.choice(cs), d, e, rng.choice(fs)))
    return out


@pytest.mark.parametrize("args", _sample_6j(250, random.Random(1)))
def test_sixj_vs_sympy(args):
    exact = float(wigner_6j(*args))
    assert sixj(*map(float, args)) == pytest.approx(exact, abs=1e-14)


def test_sixj_zero_when_not_triangular():
    assert sixj(0.5, 0.5, 3, 0.5, 0.5, 1) == 0.0
    assert sixj(0.5, 1.5, 1, 2.5, 0.5, 2) == 0.0


def _sample_9j(n, rng):
    js = HALVES[:8]
    out = []
    while len(out) < n:
        j1, j2, j3, j4 = (rng.choice(js) for _ in range(4))
        j12 = [x for x in js if _tri(j1, j2, x)]
        j34 = [x for x in js if _tri(j3, j4, x)]
        j13 = [x for x in js if _tri(j1, j3, x)]
        j24 = [x for x in js if _tri(j2, j4, x)]
        if not (j12 and j34 and j13 and j24):
            continue
        a, b, c, d = rng.choice(j12), rng.choice(j34), rng.choice(j13), rng.choice(j24)
        Js = [x for x in js if _tri(a, b, x) and _tri(c, d, x)]
        if Js:
            out.append((j1, j2, a, j3, j4, b, c, d, rng.choice(Js)))
    return out


@pytest.mark.parametrize("args", _sample_9j(80, random.Random(2)))
def test_ninej_vs_sympy(args):
    exact = float(wigner_9j(*args, prec=None))
    assert ninej(*map(float, args)) == pytest.approx(exact, abs=1e-14)
    j12, j34, j13, j24 = (float(args[i]) for i in (2, 5, 6, 7))
    hat = math.sqrt((2 * j12 + 1) * (2 * j34 + 1) * (2 * j13 + 1) * (2 * j24 + 1))
    assert norm_ninej(*map(float, args)) == pytest.approx(hat * exact, abs=1e-13)


def _sample_cg(n, rng):
    out = []
    while len(out) < n:
        ja, jb = rng.choice(HALVES), rng.choice(HALVES)
        Js = [J for J in HALVES if _tri(ja, jb, J)]
        if not Js:
            continue
        J = rng.choice(Js)
        ma = rng.choice([-ja + k for k in range(int(2 * ja) + 1)])
        mb = rng.choice([-jb + k for k in range(int(2 * jb) + 1)])
        out.append((ja, ma, jb, mb, J, ma + mb))
    return out


@pytest.mark.parametrize("args", _sample_cg(250, random.Random(3)))
def test_cg_and_threej_vs_sympy(args):
    ja, ma, jb, mb, J, M = args
    assert cg(*map(float, args)) == pytest.approx(float(clebsch_gordan(ja, jb, J, ma, mb, M)), abs=1e-14)
    assert threej(*map(float, (ja, jb, J, ma, mb, -M))) == pytest.approx(float(wigner_3j(ja, jb, J, ma, mb, -M)), abs=1e-14)


def test_sixj_array_matches_exact():
    j = np.arange(0, 12)  # doubled angular momenta 0 .. 11/2
    grid = np.array(list(itertools.product(j, repeat=6)))
    rng = np.random.default_rng(0)
    grid = grid[rng.choice(len(grid), 60000, replace=False)]
    got = sixj_array(*grid.T)
    ref = np.array([sixj2(*map(int, g)) for g in grid])
    assert np.count_nonzero(ref) > 1000
    np.testing.assert_allclose(got, ref, atol=1e-13, rtol=0)


@pytest.mark.cpp
def test_wigner_vs_cpp(cpp):
    rng = random.Random(4)
    for a in _sample_6j(100, rng):
        assert sixj(*map(float, a)) == pytest.approx(cpp.SixJ(*map(float, a)), abs=1e-12)
    for a in _sample_9j(40, rng):
        assert ninej(*map(float, a)) == pytest.approx(cpp.NineJ(*map(float, a)), abs=1e-12)
    for a in _sample_cg(100, rng):
        assert cg(*map(float, a)) == pytest.approx(cpp.CG(*map(float, a)), abs=1e-12)


def _mosh_args(Nmax):
    """All (N, Lam, n, lam, n1, l1, n2, l2, L) with 2n1+l1+2n2+l2 = 2N+Lam+2n+lam <= Nmax."""
    nl = [(n, l) for e in range(Nmax + 1) for l in range(e % 2, e + 1, 2) for n in [(e - l) // 2]]
    out = []
    for (n1, l1), (n2, l2) in itertools.product(nl, nl):
        E = 2 * n1 + l1 + 2 * n2 + l2
        if E > Nmax:
            continue
        for (N, Lam), (n, lam) in itertools.product(nl, nl):
            if 2 * N + Lam + 2 * n + lam != E or (l1 + l2 + Lam + lam) % 2:
                continue
            for L in range(max(abs(l1 - l2), abs(Lam - lam)), min(l1 + l2, Lam + lam) + 1):
                out.append((N, Lam, n, lam, n1, l1, n2, l2, L))
    return out


@pytest.mark.cpp
def test_moshinsky_vs_cpp(cpp):
    cms = cpp.ModelSpace(2, "He4", "He4")
    args = _mosh_args(6)
    assert len(args) > 1000
    worst = max(abs(moshinsky(*a) - cms.GetMoshinsky(*a)) for a in args)
    assert worst < 1e-12


def test_moshinsky_orthogonality():
    """sum_{N Lam n lam} <N Lam n lam|n1 l1 n2 l2>_L <N Lam n lam|n1' l1' n2' l2'>_L = delta."""
    Nmax = 6
    args = _mosh_args(Nmax)
    by_L_E = {}
    for N, Lam, n, lam, n1, l1, n2, l2, L in args:
        key = (L, 2 * n1 + l1 + 2 * n2 + l2)
        by_L_E.setdefault(key, set()).add((n1, l1, n2, l2))
    for (L, E), lab in by_L_E.items():
        lab = sorted(lab)
        cm = sorted({(N, Lam, n, lam) for (N, Lam, n, lam, *_rest, LL) in args
                     if LL == L and 2 * N + Lam + 2 * n + lam == E})
        M = np.array([[moshinsky(N, Lam, n, lam, n1, l1, n2, l2, L) for (n1, l1, n2, l2) in lab]
                      for (N, Lam, n, lam) in cm])
        np.testing.assert_allclose(M.T @ M, np.eye(len(lab)), atol=1e-12)
