"""IMSRG(3f2) factorized double commutators for tensor operators (commutator/factorized_tensor.py).

* Lambda = 0: every topology equals the scalar one (factorized.py, itself checked against imsrg++), with
  reduced matrix elements.
* Lambda > 0: [Eta, [Eta, Gamma]_3b]_{1b,2b} equals the nested IMSRG(3) tensor commutators of imsrg++,
  comm231st + comm232st of W = comm223st(Eta, Gamma), with E3max = 3 emax (no truncation of W);
  also for isospin-changing Gamma (T = 1, 2; Lambda = 0 included).
"""
import pytest
import torch

from pyimsrg.commutator import factorized as F
from pyimsrg.commutator import factorized_tensor as FT
from pyimsrg.operator import Operator

from .helpers import make_ms, new_cpp_op, new_cpp_op3, py_from_cpp, random_pair
from .reference.cpp_bridge import cpp_modelspace

TOPOLOGIES = ["comm223_231_chi1b", "comm223_231_chi2b", "comm223_232_chi1b", "comm223_232_chi2b"]


def _maxdiff(A, B):
    return max(float((A.one - B.one).abs().max()), float((A.two.data - B.two.data).abs().max()))


def _scale(A):
    return max(float(A.one.abs().max()), float(A.two.data.abs().max()))


@pytest.mark.cpp
@pytest.mark.parametrize("ref", ["O16", "He6"])
@pytest.mark.parametrize("hg", [1, -1])
@pytest.mark.parametrize("term", TOPOLOGIES)
def test_tensor_topologies_reduce_to_scalar(cpp, ref, hg, term):
    ms = make_ms(2, ref, ref)
    cms = cpp_modelspace(ms)
    _, _, Eta, Gamma = random_pair(cms, ms, -1, hg)
    Zs = Operator(ms, herm=hg)
    getattr(F, term)(Eta, Gamma, Zs)
    Zs.make_reduced()
    Zt = Operator(ms, herm=hg)
    Zt.make_reduced()
    getattr(FT, term)(Eta, Gamma.copy().make_reduced(), Zt)
    assert _scale(Zs) > 1.0
    assert _maxdiff(Zs, Zt) <= 1e-12 * _scale(Zs)


@pytest.fixture(scope="module")
def nested_reference(cpp):
    """(ms, Eta, Gamma, Z_ref) with Z_ref = [Eta, comm223st(Eta, Gamma)]_{1b,2b} from imsrg++ (cached)."""
    cache = {}

    def get(ref, rank, hg):
        key = (ref, rank, hg)
        if key not in cache:
            ms = make_ms(2, ref, ref)
            ms.e3max = 6
            cms = cpp_modelspace(ms)
            cms.SetE3max(6)
            cE, cG, Eta, Gamma = random_pair(cms, ms, -1, hg, rank=rank)
            cW = new_cpp_op3(cms, *rank, herm=hg)
            cpp.Commutator.comm223st(cE, cG, cW)
            cZ = new_cpp_op(cms, *rank, herm=hg)
            cpp.Commutator.comm231st(cE, cW, cZ)
            cpp.Commutator.comm232st(cE, cW, cZ)
            cache[key] = (ms, Eta, Gamma, py_from_cpp(cZ, ms, *rank, herm=hg))
        return cache[key]
    return get


CASES = [("He6", (1, 0, 0), 1),
         pytest.param("He6", (2, 0, 0), -1, marks=pytest.mark.slow),
         pytest.param("He6", (1, 0, 1), 1, marks=pytest.mark.slow),
         pytest.param("O16", (2, 0, 0), 1, marks=pytest.mark.slow),
         pytest.param("O16", (3, 0, 1), -1, marks=pytest.mark.slow),
         # isospin-changing: Gamow-Teller-like, Fermi-like (Lambda = 0), double-beta-like (T = 2, no one-body part)
         ("He6", (1, 1, 0), 1),
         ("He6", (0, 2, 0), 1),
         pytest.param("He6", (0, 1, 0), 1, marks=pytest.mark.slow),
         pytest.param("He6", (1, 1, 1), -1, marks=pytest.mark.slow),
         pytest.param("He6", (2, 2, 0), 1, marks=pytest.mark.slow),
         pytest.param("O16", (1, 1, 0), -1, marks=pytest.mark.slow),
         pytest.param("O16", (2, 1, 1), 1, marks=pytest.mark.slow)]


@pytest.mark.cpp
@pytest.mark.parametrize("ref,rank,hg", CASES, ids=lambda x: str(x))
def test_tensor_factorized_equals_nested_imsrg3(nested_reference, ref, rank, hg):
    ms, Eta, Gamma, Zref = nested_reference(ref, rank, hg)
    Z = Operator(ms, *rank, herm=hg)
    F.comm223_231(Eta, Gamma, Z)
    F.comm223_232(Eta, Gamma, Z)
    assert _scale(Zref) > 1.0
    assert float((Z.one - Zref.one).abs().max()) <= 1e-12 * max(float(Zref.one.abs().max()), 1.0)
    assert float((Z.two.data - Zref.two.data).abs().max()) <= 1e-12 * float(Zref.two.data.abs().max())


@pytest.mark.cpp
def test_bch_transform_of_tensor_with_factorized_correction(cpp):
    """BCH_Transform of a tensor with the IMSRG(3f2) correction: the second nested term gets
    [Omega, [Omega, O]_3b]_{1b,2b} (bch.py), now evaluated by the tensor code."""
    from pyimsrg.commutator import commutator
    from pyimsrg.solver import bch
    ms = make_ms(2, "He6", "He6")
    cms = cpp_modelspace(ms)
    _, _, Om, O = random_pair(cms, ms, -1, 1, rank=(2, 0, 0))
    Om *= 0.01 / Om.norm()
    bch.set_use_factorized_correction(True)
    try:
        with_f = bch.bch_transform(O, Om)
    finally:
        bch.set_use_factorized_correction(False)
    without = bch.bch_transform(O, Om)
    # the first correction is 1/2! [Om, [Om, O]_3b]: compare at leading order
    corr = Operator(ms, 2, 0, 0, herm=1)
    F.comm223_231(Om, O, corr)
    F.comm223_232(Om, O, corr)
    d = with_f - without
    rel = max(float((d.one - 0.5 * corr.one).abs().max()), float((d.two.data - 0.5 * corr.two.data).abs().max()))
    assert _scale(corr) > 0
    assert rel <= 0.02 * 0.5 * _scale(corr)          # higher orders of the small Omega
