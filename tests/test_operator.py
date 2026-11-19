"""Operator storage, norms, reduced <-> non-reduced conversion and element access vs imsrg++."""
import math

import numpy as np
import pytest
import torch

from pyimsrg import config
from pyimsrg.operator import Operator

from .helpers import make_ms, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace

RANKS = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (2, 0, 0), (1, 1, 1), (2, 1, 0)]


@pytest.fixture(scope="module")
def spaces(cpp):
    out = {}
    for emax, ref, val in [(2, "O16", "O16"), (3, "N14", "p-shell")]:
        ms = make_ms(emax, ref, val)
        out[(emax, ref)] = (ms, cpp_modelspace(ms))
    return out


@pytest.mark.cpp
@pytest.mark.parametrize("space", [(2, "O16"), (3, "N14")], ids=str)
@pytest.mark.parametrize("rank", RANKS, ids=str)
@pytest.mark.parametrize("herm", [1, -1])
def test_norms_vs_cpp(cpp, spaces, space, rank, herm):
    ms, cms = spaces[space]
    cop = cpp.UnitTest(cms).RandomOp(cms, *rank, 2, herm)
    op = py_from_cpp(cop, ms, *rank, herm=herm)
    assert op.reduced == (rank != (0, 0, 0))
    assert op.one_body_norm() == pytest.approx(cop.OneBodyNorm(), rel=1e-12)
    assert op.two_body_norm() == pytest.approx(cop.TwoBodyNorm(), rel=1e-12)
    assert op.norm() == pytest.approx(cop.Norm(), rel=1e-12)


@pytest.mark.cpp
@pytest.mark.parametrize("rank", [(0, 0, 1), (0, 1, 0), (0, 1, 1)], ids=str)
def test_make_not_reduced_vs_cpp(cpp, spaces, rank):
    ms, cms = spaces[(3, "N14")]
    cop = cpp.UnitTest(cms).RandomOp(cms, *rank, 2, 1)
    op = py_from_cpp(cop, ms, *rank, herm=1)
    cop.MakeNotReduced()
    op.make_not_reduced()
    assert not op.reduced and not cop.IsReduced()
    ref = py_from_cpp(cop, ms, *rank, herm=1)
    assert torch.allclose(op.one, ref.one, atol=1e-13, rtol=0)
    assert torch.allclose(op.two.data, ref.two.data, atol=1e-13, rtol=0)
    op.make_reduced()
    cop.MakeReduced()
    ref = py_from_cpp(cop, ms, *rank, herm=1)
    assert torch.allclose(op.two.data, ref.two.data, atol=1e-13, rtol=0)


def test_layout_selection_rules():
    ms = make_ms(3, "O16")
    for rank_J, rank_T, parity in RANKS:
        op = Operator(ms, rank_J, rank_T, parity)
        assert op.layout.size == sum(r * c for r, c in op.layout.shapes)
        for chb, chk in op.layout.blocks:
            tb, tk = ms.channels[chb], ms.channels[chk]
            assert chb <= chk
            assert abs(tb.J - tk.J) <= rank_J <= tb.J + tk.J
            assert abs(tb.Tz - tk.Tz) == rank_T
            assert (tb.parity + tk.parity + parity) % 2 == 0


@pytest.mark.parametrize("herm", [1, -1])
def test_get_tbme_norm_symmetries(herm):
    """<cd|O|ab> = herm <ab|O|cd>, and exchange phases (scalar operator)."""
    ms = make_ms(2, "O16")
    op = Operator(ms, herm=herm)
    torch.manual_seed(0)
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        A = torch.randn(op.layout.shapes[ib], dtype=config.DTYPE, device=config.device)
        op.two.block(ib).copy_(A + herm * A.T)
    tbc = ms.channels[[c.index for c in ms.channels if c.nkets > 3 and c.J == 1][0]]
    J = tbc.J
    for i in range(tbc.nkets):
        for k in range(tbc.nkets):
            a, b, c, d = int(tbc.p[i]), int(tbc.q[i]), int(tbc.p[k]), int(tbc.q[k])
            v = op.get_tbme_norm(J, J, a, b, c, d)
            assert op.get_tbme_norm(J, J, c, d, a, b) == pytest.approx(herm * v)
            if a != b:
                ph = (-1) ** ((ms.j2[a] + ms.j2[b]) // 2 + 1 + J)
                assert op.get_tbme_norm(J, J, b, a, c, d) == pytest.approx(ph * v)
            f = (math.sqrt(2) if a == b else 1) * (math.sqrt(2) if c == d else 1)
            assert op.get_tbme(J, J, a, b, c, d) == pytest.approx(f * v)


def test_arithmetic():
    ms = make_ms(2, "O16")
    torch.manual_seed(1)
    X, Y = Operator(ms), Operator(ms)
    for op in (X, Y):
        op.zero = float(torch.randn(1))
        op.one = torch.randn_like(op.one)
        op.two.data = torch.randn_like(op.two.data)
    Z = (X + Y) - Y
    assert torch.allclose(Z.two.data, X.two.data) and Z.zero == pytest.approx(X.zero)
    W = X.copy().axpy(2.0, Y)
    assert torch.allclose(W.one, X.one + 2 * Y.one)
    assert (2 * X).norm() == pytest.approx(2 * X.norm())
    assert (-X).two.data.neg().equal(X.two.data)
    assert X.copy().erase().norm() == 0.0
    with pytest.raises(ValueError):
        X + Operator(ms, 1, 0, 0)


def test_symmetrize_one_body():
    ms = make_ms(2, "O16")
    for herm in (1, -1):
        op = Operator(ms, herm=herm)
        op.one = torch.triu(torch.randn_like(op.one))
        op.symmetrize_one_body()
        assert torch.allclose(op.one.T, herm * op.one)
    op = Operator(ms, 1, 0, 0, herm=1)
    op.one = torch.triu(torch.randn_like(op.one), diagonal=1)
    op.symmetrize_one_body()
    j2 = ms.j2
    ph = torch.as_tensor(np.where(((j2[:, None] - j2[None, :]) // 2) % 2 == 0, 1.0, -1.0), device=op.one.device)
    assert torch.allclose(op.one.T, ph * op.one)
