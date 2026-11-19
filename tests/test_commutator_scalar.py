"""Scalar-scalar IMSRG(2) commutator terms vs imsrg++ (Commutator::comm*ss) on random operators."""
import pytest

from pyimsrg.commutator import commutator
from pyimsrg.commutator import scalar as S
from pyimsrg.commutator.pandya import comm222_phss
from pyimsrg.operator import Operator

from .helpers import assert_close_to_cpp, make_ms, new_cpp_op, random_pair
from .reference.cpp_bridge import cpp_modelspace

TERMS = {
    "comm110ss": S.comm110ss,
    "comm220ss": S.comm220ss,
    "comm111ss": S.comm111ss,
    "comm121ss": S.comm121ss,
    "comm122ss": S.comm122ss,
    "comm222_pp_hh_221ss": S.comm222_pp_hh_221ss,
    "comm222_phss": comm222_phss,
}
# closed shell, fractional occupations (N14 p1/2, Mg25 d5/2), valence space with core != reference
SPACES = [(2, "O16", "O16"), (3, "Mg25", "Mg25"), (2, "N14", "p-shell"), (3, "O18", "sd-shell")]
HERMS = [(-1, 1), (1, 1), (-1, -1)]


@pytest.fixture(scope="module")
def operators(cpp):
    cache = {}

    def get(space, hx, hy):
        key = (space, hx, hy)
        if key not in cache:
            ms = make_ms(*space)
            cms = cpp_modelspace(ms)
            cache[key] = (ms, cms) + random_pair(cms, ms, hx, hy)
        return cache[key]
    return get


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=lambda s: f"e{s[0]}-{s[1]}-{s[2]}")
@pytest.mark.parametrize("herms", HERMS, ids=lambda h: f"hx{h[0]}hy{h[1]}")
@pytest.mark.parametrize("term", list(TERMS))
def test_scalar_term_vs_cpp(cpp, operators, space, herms, term):
    ms, cms, cX, cY, X, Y = operators(space, *herms)
    hz = -herms[0] * herms[1]
    cZ = new_cpp_op(cms, herm=hz)
    getattr(cpp.Commutator, term)(cX, cY, cZ)
    Z = Operator(ms, herm=hz)
    TERMS[term](X, Y, Z)
    assert_close_to_cpp(Z, cZ, rtol=1e-10, what=term)


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES[:3], ids=lambda s: f"e{s[0]}-{s[1]}-{s[2]}")
@pytest.mark.parametrize("herms", HERMS[:2], ids=lambda h: f"hx{h[0]}hy{h[1]}")
def test_full_commutator_vs_cpp(cpp, operators, space, herms):
    ms, cms, cX, cY, X, Y = operators(space, *herms)
    cZ = cpp.Commutator.Commutator(cX, cY)
    Z = commutator(X, Y)
    assert Z.herm == -herms[0] * herms[1]
    assert_close_to_cpp(Z, cZ, rtol=1e-10, what="Commutator")


@pytest.mark.cpp
def test_commutator_antisymmetry(operators):
    ms, cms, cX, cY, X, Y = operators(SPACES[0], -1, 1)
    d = commutator(X, Y) + commutator(Y, X)
    assert d.norm() < 1e-11 * commutator(X, Y).norm()
    assert abs(d.zero) < 1e-10


@pytest.mark.cpp
def test_non_hermitian_is_bilinear(operators):
    """herm=0 operators go through their (anti)hermitian parts: [A+B, Y] = [A, Y] + [B, Y]."""
    ms, cms, cA, cY, A, Y = operators(SPACES[1], 1, 1)
    Bo = operators(SPACES[1], -1, 1)[4]          # same space, other ModelSpace object
    B = A.same_kind(herm=-1)
    B.one, B.two.data = Bo.one.clone(), Bo.two.data.clone()
    X = A + B
    X.herm = 0
    Z = commutator(X, Y)
    ref = commutator(A, Y) + commutator(B, Y)
    assert Z.herm == 0
    assert (Z - ref).norm() < 1e-12 * ref.norm()
    assert abs(Z.zero - ref.zero) < 1e-10
    Z = commutator(Y, X)
    assert (Z + ref).norm() < 1e-12 * ref.norm()
