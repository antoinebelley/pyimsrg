"""Hartree-Fock: 2b-only vs imsrg++ (energies and normal-ordered Hamiltonian), NN+3N golden values."""
import numpy as np
import pytest

from pyimsrg import config
from pyimsrg.hartreefock import HartreeFock, _arma_solve
from pyimsrg.io.me2j import read_me2j
from pyimsrg.observables.basic import trel_op
from pyimsrg.operator import Operator

from .helpers import assert_close_to_cpp, make_ms
from .reference.cpp_bridge import cpp_modelspace

# EHF printed by imsrg++ (7 decimals) for the emax=2 test file, hw=20
GOLDEN_EHF_2B = {("O16", "O16", 16): -135.3157045, ("N14", "p-shell", 14): -93.9653750}
# N14, emax=4, hw=16, NN (EM500 srg1.8) + 3N (EM1.8/2.0 NO2B), e3max=24 (imsrg++ log)
GOLDEN_3N = {"EHF": -67.5532817, "e3hf": 26.4665956}
# C12, emax=2, occupations not frozen (golden/c12_hf_e2/imsrg++.log): converges only after the DIIS phase,
# with singular B matrices, and after the random mixing factors of iterations > 600 (std::rand in imsrg++)
GOLDEN_EHF_C12 = -57.1571632


def _python_hf(ms, me2j, freeze_occupations=True):
    H = Operator(ms)
    read_me2j(me2j, H, 2, 4, 2)
    H += trel_op(ms)
    hf = HartreeFock(H)
    hf.freeze_occupations = freeze_occupations
    hf.solve()
    return hf


@pytest.mark.parametrize("key", list(GOLDEN_EHF_2B), ids=lambda k: k[0])
def test_hf_2b_golden(me2j_emax2, key):
    ref, val, A = key
    hf = _python_hf(make_ms(2, ref, val, hw=20.0, A=A), me2j_emax2)
    assert hf.EHF == pytest.approx(GOLDEN_EHF_2B[key], abs=6e-8)
    assert hf.e3hf == 0.0


@pytest.mark.cpp
@pytest.mark.parametrize("ref,val", [("O16", "O16"), ("N14", "p-shell"), ("Mg25", "Mg25")])
def test_hf_2b_vs_cpp(cpp, me2j_emax2, ref, val):
    ms = make_ms(2, ref, val, hw=20.0)
    cms = cpp_modelspace(ms)
    hf = _python_hf(ms, me2j_emax2)
    HNO = hf.get_normal_ordered_H()

    cH = cpp.Operator(cms, 0, 0, 0, 2)
    cH.SetHermitian()
    cpp.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, cH, 2, 4, 2)
    cH += cpp.Trel_Op(cms)
    chf = cpp.HartreeFock(cH)
    chf.Solve()
    cHNO = chf.GetNormalOrderedH(2)
    assert hf.EHF == pytest.approx(chf.EHF, abs=1e-9)
    assert HNO.zero == pytest.approx(cHNO.ZeroBody, abs=1e-9)
    assert_close_to_cpp(HNO, cHNO, rtol=1e-10, what="HNO")


def test_hf_c12_diis_singular(me2j_emax2):
    """Unfrozen occupations (the driver default): DIIS meets singular B matrices, as in imsrg++."""
    hf = _python_hf(make_ms(2, "C12", "C12", hw=20.0, A=12), me2j_emax2, freeze_occupations=False)
    assert hf.iterations > 800
    # the converged EHF is stationary: the different random mixing paths of the two codes agree to ~1e-7
    assert hf.EHF == pytest.approx(GOLDEN_EHF_C12, abs=2e-7)


def test_arma_solve():
    """_arma_solve = arma::solve: LU if well conditioned, minimum-norm gelsd solution otherwise."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6))
    b = rng.normal(size=6)
    assert np.allclose(_arma_solve(A, b), np.linalg.solve(A, b), rtol=1e-13, atol=0)
    B = np.ones((4, 4))
    B[3, 3] = 0
    B[:3, :3] = [[2.0, 2.0, 1.0], [2.0, 2.0, 1.0], [1.0, 1.0, 3.0]]   # two equal error matrices -> singular
    rhs = np.array([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(B, rhs)
    x = _arma_solve(B, rhs)
    assert np.allclose(x, np.linalg.lstsq(B, rhs, rcond=4 * np.finfo(float).eps)[0], rtol=1e-12, atol=1e-14)
    assert np.allclose(B @ x, rhs, atol=1e-12)   # consistent system: exact solution of minimum norm
    assert x[0] == pytest.approx(x[1], abs=1e-14)


def test_hf_oscillator_basis(me2j_emax2):
    """basis=oscillator: E0 of the normal-ordered H is the reference expectation value in the HO basis."""
    ms = make_ms(2, "O16", hw=20.0, A=16)
    H = Operator(ms)
    read_me2j(me2j_emax2, H, 2, 4, 2)
    H += trel_op(ms)
    from pyimsrg.normal_ordering import do_normal_ordering
    HNO = HartreeFock(H).get_normal_ordered_H_oscillator()
    ref = do_normal_ordering(H)
    assert HNO.zero == pytest.approx(ref.zero, abs=1e-9)
    assert (HNO - ref).norm() < 1e-9


@pytest.mark.production
def test_hf_nn3n_golden(production_files):
    from pyimsrg.io.no2b import ThreeBodyNO2B
    ms = make_ms(4, "N14", "p-shell", hw=16.0, A=14, e3max=24)
    H = Operator(ms)
    read_me2j(production_files["2bme"], H, 18, 36, 18)
    V3 = ThreeBodyNO2B(ms, production_files["3bme"], 18, 36, 24)
    H += trel_op(ms)
    hf = HartreeFock(H, V3)
    hf.freeze_occupations = True
    hf.solve()
    assert hf.EHF == pytest.approx(GOLDEN_3N["EHF"], abs=6e-8)
    assert hf.e3hf == pytest.approx(GOLDEN_3N["e3hf"], abs=6e-8)
    HNO = hf.get_normal_ordered_H()
    assert HNO.zero == pytest.approx(hf.EHF, abs=1e-12)
    assert torch_symmetric(HNO.one)


def torch_symmetric(m):
    return bool((m - m.T).abs().max() < 1e-10 * max(1.0, float(m.abs().max())))
