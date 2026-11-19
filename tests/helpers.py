"""Small helpers shared by the tests (conversion to/from pyIMSRG, comparisons, .snt parsing)."""
import pathlib

import numpy as np

from pyimsrg import config
from pyimsrg.modelspace import ModelSpace
from pyimsrg.operator import Operator

from .reference import cpp_bridge

GOLDEN = pathlib.Path(__file__).resolve().parent / "data" / "golden"


def make_ms(emax, ref, valence=None, hw=20.0, A=None, e3max=None):
    ms = ModelSpace(emax, ref, valence if valence is not None else ref)
    ms.hbar_omega = hw
    if A is not None:
        ms.set_target_mass(A)
    if e3max is not None:
        ms.e3max = e3max
    return ms


def py_from_cpp(cop, ms, rank_J=0, rank_T=0, parity=0, herm=1):
    """Python Operator holding the same numbers as the pyIMSRG operator ``cop``."""
    op = Operator(ms, rank_J, rank_T, parity, 2, herm=herm, reduced=bool(cop.IsReduced()))
    z, o, t = cpp_bridge.cpp_to_numpy(cop, op)
    op.zero = float(z)
    op.one = config.to_device(o)
    op.two.data = config.to_device(t)
    return op


def new_cpp_op(cms, rank_J=0, rank_T=0, parity=0, herm=1):
    pyIMSRG = cpp_bridge.pyIMSRG
    cop = pyIMSRG.Operator(cms, rank_J, rank_T, parity, 2)
    {1: cop.SetHermitian, -1: cop.SetAntiHermitian, 0: cop.SetNonHermitian}[herm]()
    return cop


def diffs(op, cop):
    """(d0, d1, d2) max abs differences between a Python and a pyIMSRG operator."""
    return cpp_bridge.max_diff(op, cop)


def assert_close_to_cpp(op, cop, rtol=1e-10, atol=1e-12, what=""):
    """All parts agree to rtol relative to the operator scale max(|Z0|, ||Z||, 1)."""
    d0, d1, d2 = diffs(op, cop)
    scale = max(abs(cop.ZeroBody), cop.Norm(), 1.0)
    tol = rtol * scale + atol
    assert d0 <= tol and d1 <= tol and d2 <= tol, (
        f"{what}: |d0|={d0:.3e} |d1|={d1:.3e} |d2|={d2:.3e} exceed {tol:.3e} (scale {scale:.3e})")


def random_pair(cms, ms, hx, hy, rank=(0, 0, 0), seed_shift=0):
    """Random C++ operators X (scalar) and Y and their Python copies."""
    ut = cpp_bridge.pyIMSRG.UnitTest(cms)
    cX = ut.RandomOp(cms, 0, 0, 0, 2, hx)
    cY = ut.RandomOp(cms, rank[0], rank[1], rank[2], 2, hy)
    X = py_from_cpp(cX, ms, 0, 0, 0, hx)
    Y = py_from_cpp(cY, ms, *rank, herm=hy)
    return cX, cY, X, Y


def parse_snt(path):
    """Numbers of a Tokyo .snt file: (header dict, list of numeric rows), ignoring the version line."""
    header = {}
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("!"):
                if "Zero body term" in s:
                    header["zero"] = float(s.split(":")[1])
                elif "e1max" in s:
                    toks = s.lstrip("!").replace(":", " ").split()
                    for k, v in zip(toks[::2], toks[1::2]):
                        header[k] = float(v)
                continue
            rows.append([float(x) for x in s.split()])
    return header, rows


def compare_snt(path, golden, rtol=1e-10, atol=1e-10, header_rtol=1e-7):
    """Assert two .snt files hold the same numbers (structure exact, values to tolerance).

    Header numbers (zero-body term, ...) are printed with ~9 significant digits, hence header_rtol.
    """
    h1, r1 = parse_snt(path)
    h2, r2 = parse_snt(golden)
    assert h1.keys() == h2.keys()
    for k in h2:
        assert abs(h1[k] - h2[k]) <= atol + header_rtol * abs(h2[k]), f"header {k}: {h1[k]} vs {h2[k]}"
    assert len(r1) == len(r2), f"{path}: {len(r1)} rows, golden has {len(r2)}"
    worst = 0.0
    for i, (a, b) in enumerate(zip(r1, r2)):
        assert len(a) == len(b), f"row {i}: {a} vs {b}"
        a, b = np.array(a), np.array(b)
        d = np.abs(a - b)
        worst = max(worst, float(d.max(initial=0)))
        assert np.all(d <= atol + rtol * np.abs(b)), f"row {i}: {a.tolist()} vs golden {b.tolist()}"
    return worst
