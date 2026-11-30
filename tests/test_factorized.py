"""Factorized double commutators of IMSRG(3f2) vs imsrg++ (Commutator::FactorizedDoubleCommutator)."""
import pytest

from pyimsrg.commutator import factorized as F
from pyimsrg.operator import Operator

from .helpers import assert_close_to_cpp, make_ms, new_cpp_op, random_pair
from .reference.cpp_bridge import cpp_modelspace

# closed shell, fractional occupations (He6 p3/2), valence spaces with core != reference
SPACES = [(2, "O16", "O16"), (2, "He6", "He6"), (2, "N14", "p-shell"), (3, "O18", "sd-shell")]
HERMS = [(-1, 1), (-1, -1)]      # Eta anti-hermitian; Gamma hermitian (H) or anti-hermitian (nested commutators)
TOPOLOGIES = ["comm223_231_chi1b", "comm223_232_chi1b", "comm223_231_chi2b", "comm223_232_chi2b"]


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
@pytest.mark.parametrize("herms", HERMS, ids=lambda h: f"heta{h[0]}hgamma{h[1]}")
@pytest.mark.parametrize("term", TOPOLOGIES)
def test_factorized_topology_vs_cpp(cpp, operators, space, herms, term):
    ms, cms, cEta, cGamma, Eta, Gamma = operators(space, *herms)
    cZ = new_cpp_op(cms, herm=herms[1])
    getattr(cpp.Commutator.FactorizedDoubleCommutator, term)(cEta, cGamma, cZ)
    Z = Operator(ms, herm=herms[1])
    getattr(F, term)(Eta, Gamma, Z)
    assert_close_to_cpp(Z, cZ, rtol=1e-12, what=term)


@pytest.mark.cpp
@pytest.mark.parametrize("term", ["comm223_231", "comm223_232"])
def test_factorized_drivers_1b_intermediates(cpp, operators, monkeypatch, term):
    """comm223_231/232 with only the one-body intermediates (the setting of the IMSRG(3f2) flow)."""
    ms, cms, cEta, cGamma, Eta, Gamma = operators(SPACES[2], -1, 1)
    FD = cpp.Commutator.FactorizedDoubleCommutator
    FD.SetUse_1b_Intermediates(True)
    FD.SetUse_2b_Intermediates(False)
    try:
        cZ = new_cpp_op(cms, herm=1)
        getattr(FD, term)(cEta, cGamma, cZ)
    finally:
        FD.SetUse_2b_Intermediates(True)
    monkeypatch.setattr(F, "use_2b_intermediates", False)
    Z = Operator(ms, herm=1)
    getattr(F, term)(Eta, Gamma, Z)
    assert_close_to_cpp(Z, cZ, rtol=1e-12, what=term)


@pytest.mark.cpp
@pytest.mark.parametrize("term", ["comm223_231", "comm223_232"])
def test_factorized_drivers_default_switches(cpp, operators, term):
    """comm223_231/232 with the default switches (one- and two-body intermediates)."""
    ms, cms, cEta, cGamma, Eta, Gamma = operators(SPACES[2], -1, 1)
    cZ = new_cpp_op(cms, herm=1)
    getattr(cpp.Commutator.FactorizedDoubleCommutator, term)(cEta, cGamma, cZ)
    Z = Operator(ms, herm=1)
    getattr(F, term)(Eta, Gamma, Z)
    assert_close_to_cpp(Z, cZ, rtol=1e-12, what=term)


def test_factorized_needs_scalar_eta():
    """Tensor (and isospin-changing) Gamma go to factorized_tensor.py (tests/test_factorized_tensor.py); a
    non-scalar Eta is not implemented."""
    ms = make_ms(2, "O16", "O16")
    Eta = Operator(ms, 1, 0, 0, 2, herm=-1)
    GT = Operator(ms, 1, 1, 0, 2)
    with pytest.raises(NotImplementedError):
        F.comm223_232(Eta, GT, Operator(ms, 1, 1, 0, 2))


def imsrg3f2_flow(lib, me2j, ref, valence, factorized, triples=False):
    """The IMSRG(3f2) flow of the imsrg_3f2.py scripts (hunter-gatherer, factorized BCH correction with
    one-body intermediates), then the transformation of HNO with the final Omegas and both intermediates."""
    ms = lib.ModelSpace(2, ref, valence)
    ms.SetHbarOmega(20)
    H = lib.Operator(ms)
    lib.ReadWrite().ReadBareTBME_Darmstadt(me2j, H, 2, 4, 2)
    H += lib.Trel_Op(ms)
    hf = lib.HartreeFock(H)
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2)
    s = lib.IMSRGSolver(HNO)
    s.SetMethod("magnus")
    s.SetHunterGatherer(True)
    s.SetOmegaNormMax(0.1)
    s.SetDsmax(0.5)
    s.SetEtaCriterion(1e-6)
    FD = lib.Commutator.FactorizedDoubleCommutator
    lib.BCH.SetUseFactorizedCorrection(factorized)
    FD.SetUse_1b_Intermediates(True)
    FD.SetUse_2b_Intermediates(False)
    try:
        s.SetGenerator("white")
        s.SetSmax(20)
        s.Solve()
        E = [s.GetH_s().ZeroBody]
        if valence != ref:
            s.SetGenerator("shell-model-atan")
            s.SetSmax(40)
            s.Solve()
            E.append(s.GetH_s().ZeroBody)
        Hs = s.GetH_s()
        FD.SetUse_2b_Intermediates(True)          # as the scripts: both topologies for the final transformation
        HT = s.Transform(HNO)
        extra = [s.CalculatePerturbativeTriples()] if triples else []
    finally:
        lib.BCH.SetUseFactorizedCorrection(False)
        FD.SetUse_2b_Intermediates(True)
    return E, [Hs.OneBodyNorm(), Hs.TwoBodyNorm(), HT.ZeroBody, HT.OneBodyNorm(), HT.TwoBodyNorm()] + extra


@pytest.mark.cpp
@pytest.mark.parametrize("ref,valence,factorized", [
    ("O16", "O16", True),
    pytest.param("O16", "O16", False, marks=pytest.mark.slow),
    pytest.param("O18", "sd-shell", True, marks=pytest.mark.slow)])
def test_imsrg3f2_flow_matches_pyimsrg(cpp, me2j_emax2, ref, valence, factorized):
    import pyimsrg.compat as compat
    E_cpp, n_cpp = imsrg3f2_flow(cpp, me2j_emax2, ref, valence, factorized)
    E_py, n_py = imsrg3f2_flow(compat, me2j_emax2, ref, valence, factorized)
    assert max(abs(a - b) for a, b in zip(E_cpp, E_py)) < 1e-9
    assert all(abs(a - b) < 1e-9 * max(1.0, abs(a)) for a, b in zip(n_cpp, n_py))
