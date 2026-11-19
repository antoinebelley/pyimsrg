"""Scalar-tensor and isospin/parity-changing commutators, and reduced normal ordering, vs imsrg++."""
import pytest

from pyimsrg.commutator import commutator
from pyimsrg.commutator import tensor as T
from pyimsrg.commutator.tensor_pandya import comm222_phst
from pyimsrg.normal_ordering import do_normal_ordering, do_normal_ordering_core
from pyimsrg.operator import Operator

from .helpers import assert_close_to_cpp, make_ms, new_cpp_op, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace

TERMS = {
    "comm111st": T.comm111st,
    "comm121st": T.comm121st,
    "comm122st": T.comm122st,
    "comm222_pp_hh_221st": T.comm222_pp_hh_221st,
    "comm222_phst": comm222_phst,
}
# closed shell, fractional occupations + valence space
SPACES = [(2, "O16", "O16"), (3, "N14", "p-shell")]
# (rank_J, rank_T, parity): E2-like, E1/M2-like, GT-like, isovector odd parity
TENSOR_RANKS = [(2, 0, 0), (1, 0, 1), (1, 1, 0), (3, 1, 1)]
# rank_J = 0 operators that change Tz and/or parity (Fermi, M0nu, pseudoscalars)
GENERAL_RANKS = [(0, 1, 0), (0, 2, 0), (0, 0, 1), (0, 1, 1)]
HERMS = [(-1, 1), (1, 1)]
ids_space = (lambda s: f"e{s[0]}-{s[1]}-{s[2]}")
ids_rank = (lambda r: f"J{r[0]}T{r[1]}P{r[2]}")
ids_herm = (lambda h: f"hx{h[0]}hy{h[1]}")


@pytest.fixture(scope="module")
def operators(cpp):
    cache = {}

    def get(space, rank, hx, hy):
        key = (space, rank, hx, hy)
        if key not in cache:
            ms = make_ms(*space)
            cms = cpp_modelspace(ms)
            ut = cpp.UnitTest(cms)
            cX = ut.RandomOp(cms, 0, 0, 0, 2, hx)
            cY = ut.RandomOp(cms, *rank, 2, hy)
            X = py_from_cpp(cX, ms, herm=hx)
            Y = py_from_cpp(cY, ms, *rank, herm=hy)
            cache[key] = (ms, cms, cX, cY, X, Y)
        return cache[key]
    return get


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=ids_space)
@pytest.mark.parametrize("rank", TENSOR_RANKS, ids=ids_rank)
@pytest.mark.parametrize("herms", HERMS, ids=ids_herm)
@pytest.mark.parametrize("term", list(TERMS))
def test_tensor_term_vs_cpp(cpp, operators, space, rank, herms, term):
    ms, cms, cX, cY, X, Y = operators(space, rank, *herms)
    hz = -herms[0] * herms[1]
    cZ = new_cpp_op(cms, *rank, herm=hz)
    getattr(cpp.Commutator, term)(cX, cY, cZ)
    Z = Operator(ms, *rank, 2, herm=hz, reduced=True)
    TERMS[term](X, Y, Z)
    assert_close_to_cpp(Z, cZ, rtol=1e-10, what=term)


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=ids_space)
@pytest.mark.parametrize("rank", TENSOR_RANKS + GENERAL_RANKS, ids=ids_rank)
def test_full_commutator_vs_cpp(cpp, operators, space, rank):
    ms, cms, cX, cY, X, Y = operators(space, rank, -1, 1)
    cZ = cpp.Commutator.Commutator(cX, cY)
    Z = commutator(X, Y)
    assert (Z.rank_J, Z.rank_T, Z.parity, Z.herm) == rank + (1,)
    assert bool(Z.reduced) == bool(cZ.IsReduced())
    assert_close_to_cpp(Z, cZ, rtol=1e-10, what="Commutator")
    # [Y, X] = -[X, Y]
    assert_close_to_cpp(-commutator(Y, X), cZ, rtol=1e-10, what="Commutator (reversed)")


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=ids_space)
@pytest.mark.parametrize("rank", TENSOR_RANKS + GENERAL_RANKS, ids=ids_rank)
@pytest.mark.parametrize("which", ["DoNormalOrdering", "DoNormalOrderingCore"])
def test_reduced_normal_ordering_vs_cpp(operators, space, rank, which):
    ms, cms, cX, cY, X, Y = operators(space, rank, 1, 1)
    f = {"DoNormalOrdering": do_normal_ordering, "DoNormalOrderingCore": do_normal_ordering_core}[which]
    assert_close_to_cpp(f(Y), getattr(cY, which)(), rtol=1e-10, what=which)
