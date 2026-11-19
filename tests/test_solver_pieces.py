"""Generators (Generator::Update), BCH transform / product and MP2 energy vs imsrg++."""
import pytest

from pyimsrg.hartreefock import HartreeFock
from pyimsrg.io.me2j import read_me2j
from pyimsrg.observables.basic import trel_op
from pyimsrg.operator import Operator
from pyimsrg.solver.bch import bch_product, bch_transform
from pyimsrg.solver.generator import Generator
from pyimsrg.solver.magnus import mp2_energy

from .helpers import assert_close_to_cpp, make_ms, new_cpp_op, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace

SINGLE_REF = ["white", "atan", "imaginary-time", "wegner", "qtransfer-atan", "qtransfer-atan_2"]
SHELL_MODEL = ["shell-model", "shell-model-atan", "shell-model-imaginary-time", "shell-model-wegner"]
PARTITIONINGS = ["Epstein_Nesbet", "Moller_Plesset", "MP_isospin"]


@pytest.fixture(scope="module")
def hno(cpp, me2j_emax2):
    """Normal-ordered HF Hamiltonians from imsrg++ (and their Python copies), emax=2."""
    out = {}
    for ref, val in [("O16", "O16"), ("N14", "p-shell")]:
        ms = make_ms(2, ref, val, hw=20.0)
        cms = cpp_modelspace(ms)
        cH = cpp.Operator(cms, 0, 0, 0, 2)
        cH.SetHermitian()
        cpp.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, cH, 2, 4, 2)
        cH += cpp.Trel_Op(cms)
        chf = cpp.HartreeFock(cH)
        chf.Solve()
        cHNO = chf.GetNormalOrderedH(2)
        out[ref] = (ms, cms, cHNO, py_from_cpp(cHNO, ms, herm=1))
    return out


def _check_generator(cpp, hno, ref, gtype, partitioning):
    ms, cms, cH, H = hno[ref]
    g = cpp.Generator()
    g.SetType(gtype)
    g.SetDenominatorPartitioning(partitioning)
    cEta = new_cpp_op(cms, herm=-1)
    g.Update(cH, cEta)
    gen = Generator(gtype)
    gen.set_denominator_partitioning(partitioning)
    Eta = Operator(ms, herm=-1)
    gen.update(H, Eta)
    assert cEta.Norm() > 1e-3
    assert_close_to_cpp(Eta, cEta, rtol=1e-10, what=f"{gtype}/{partitioning}")


@pytest.mark.cpp
@pytest.mark.parametrize("gtype", SINGLE_REF)
@pytest.mark.parametrize("partitioning", PARTITIONINGS)
def test_single_reference_generators_vs_cpp(cpp, hno, gtype, partitioning):
    _check_generator(cpp, hno, "O16", gtype, partitioning)


@pytest.mark.cpp
@pytest.mark.parametrize("gtype", SHELL_MODEL + ["white", "atan"])
@pytest.mark.parametrize("partitioning", PARTITIONINGS)
def test_valence_space_generators_vs_cpp(cpp, hno, gtype, partitioning):
    _check_generator(cpp, hno, "N14", gtype, partitioning)


@pytest.mark.cpp
@pytest.mark.parametrize("ref", ["O16", "N14"])
def test_mp2_vs_cpp(hno, ref):
    ms, cms, cH, H = hno[ref]
    assert mp2_energy(H) == pytest.approx(cH.GetMP2_Energy(), abs=1e-10)


@pytest.fixture(scope="module")
def omega_and_ops(cpp, hno):
    """A physical Omega (one atan-generator step, ds = 0.5) and a random hermitian operator."""
    ms, cms, cH, H = hno["N14"]
    g = cpp.Generator()
    g.SetType("atan")
    cOmega = new_cpp_op(cms, herm=-1)
    g.Update(cH, cOmega)
    cOmega *= 0.5
    cY = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, 1)
    cY *= 0.1
    return ms, cms, cH, H, cOmega, py_from_cpp(cOmega, ms, herm=-1), cY, py_from_cpp(cY, ms, herm=1)


@pytest.mark.cpp
def test_bch_transform_vs_cpp(cpp, omega_and_ops):
    ms, cms, cH, H, cOmega, Omega, cY, Y = omega_and_ops
    assert_close_to_cpp(bch_transform(H, Omega), cpp.BCH.BCH_Transform(cH, cOmega), rtol=1e-10, what="BCH_Transform")
    assert_close_to_cpp(bch_transform(Y, Omega), cpp.BCH.BCH_Transform(cY, cOmega), rtol=1e-10, what="BCH_Transform(Y)")


@pytest.mark.cpp
def test_bch_product_vs_cpp(cpp, omega_and_ops):
    ms, cms, cH, H, cOmega, Omega, cY, Y = omega_and_ops
    cOmega2 = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, -1)
    cOmega2 *= 0.02
    Omega2 = py_from_cpp(cOmega2, ms, herm=-1)
    assert_close_to_cpp(bch_product(Omega2, Omega), cpp.BCH.BCH_Product(cOmega2, cOmega), rtol=1e-10, what="BCH_Product")


def test_python_hf_hno_matches_cpp_input(me2j_emax2, hno):
    """The Python HF pipeline reproduces the operator used as input above."""
    ms_c, cms, cH, Hc = hno["O16"]
    ms = make_ms(2, "O16", hw=20.0)
    Hb = Operator(ms)
    read_me2j(me2j_emax2, Hb, 2, 4, 2)
    Hb += trel_op(ms)
    hf = HartreeFock(Hb)
    hf.solve()
    HNO = hf.get_normal_ordered_H()
    assert_close_to_cpp(HNO, cH, rtol=1e-10, what="HNO")
