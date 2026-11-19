"""Normal ordering w.r.t. the reference and w.r.t. the core vs Operator::DoNormalOrdering & co."""
import pytest

from pyimsrg.normal_ordering import (do_normal_ordering, do_normal_ordering_core, undo_normal_ordering,
                                     undo_normal_ordering_core)

from .helpers import assert_close_to_cpp, make_ms, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace

SPACES = [(2, "O16", "O16"), (3, "N14", "p-shell"), (3, "Mg25", "Mg25"), (3, "O18", "sd-shell")]
FUNCS = {
    "DoNormalOrdering": do_normal_ordering,
    "UndoNormalOrdering": undo_normal_ordering,
    "DoNormalOrderingCore": do_normal_ordering_core,
    "UndoNormalOrderingCore": undo_normal_ordering_core,
}


@pytest.fixture(scope="module")
def random_scalars(cpp):
    cache = {}

    def get(space, herm):
        if (space, herm) not in cache:
            ms = make_ms(*space)
            cms = cpp_modelspace(ms)
            cop = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, herm)
            cache[(space, herm)] = (ms, cms, cop, py_from_cpp(cop, ms, herm=herm))
        return cache[(space, herm)]
    return get


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=lambda s: f"{s[1]}-{s[2]}")
@pytest.mark.parametrize("herm", [1, -1])
@pytest.mark.parametrize("name", list(FUNCS))
def test_scalar_normal_ordering_vs_cpp(random_scalars, space, herm, name):
    ms, cms, cop, op = random_scalars(space, herm)
    out = FUNCS[name](op)
    cout = getattr(cop, name)()
    assert_close_to_cpp(out, cout, rtol=1e-11, what=name)


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES[:3], ids=lambda s: f"{s[1]}-{s[2]}")
def test_normal_ordering_round_trip(random_scalars, space):
    ms, cms, cop, op = random_scalars(space, 1)
    back = undo_normal_ordering(do_normal_ordering(op))
    assert (back - op).norm() < 1e-11 * op.norm()
    assert abs(back.zero - op.zero) < 1e-10


@pytest.mark.cpp
@pytest.mark.parametrize("rank", [(0, 0, 1), (0, 1, 0)], ids=str)
def test_non_reduced_isospin_parity_changing_vs_cpp(cpp, rank):
    """rank_J = 0 operators that change parity or Tz, normal ordered in their non-reduced form."""
    ms = make_ms(3, "N14", "p-shell")
    cms = cpp_modelspace(ms)
    cop = cpp.UnitTest(cms).RandomOp(cms, *rank, 2, 1)
    cop.MakeNotReduced()
    op = py_from_cpp(cop, ms, *rank, herm=1)
    assert not op.reduced
    assert_close_to_cpp(do_normal_ordering(op), cop.DoNormalOrdering(), rtol=1e-11, what=f"NO {rank}")
