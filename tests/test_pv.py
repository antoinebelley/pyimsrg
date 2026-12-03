"""Parity-violating IMSRG (GeneratorPV, BCH PV formulas, IMSRGSolverPV), PV operators and RPA vs imsrg++.

The C++ IMSRGSolverPV crashes when driven from Python (GeneratorPV leaves Generator::H_denom unset), so the
flows are compared with tests/reference/cpp_pv.py, which runs the same algorithm with the C++ GeneratorPV,
commutators and BCH::BCH_ProductPV / BCH_TransformPV.
"""
import numpy as np
import pytest

from pyimsrg import compat
from pyimsrg.commutator import commutator
from pyimsrg.observables import pv
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.operator import Operator
from pyimsrg.rpa import RPA
from pyimsrg.solver.bch import bch_product_pv, bch_transform_pv
from pyimsrg.solver.magnus import IMSRGSolver
from pyimsrg.solver.pv import GeneratorPV, IMSRGSolverPV

from .helpers import assert_close_to_cpp, make_ms, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace

VPT = "VPT_1.0_0.5_0.3"


@pytest.fixture(scope="module")
def systems(cpp, me2j_emax2):
    """HF normal-ordered H (emax 2) and the PV potential VPT, C++ and Python copies."""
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
        cV = cpp.OperatorFromString(cms, VPT)
        out[ref] = (ms, cms, cHNO, py_from_cpp(cHNO, ms, herm=1), cV, operator_from_string(ms, VPT))
    return out


def _random(cpp, cms, ms, rank, herm, scale=None):
    c = cpp.UnitTest(cms).RandomOp(cms, rank[0], rank[1], rank[2], 2, herm)
    if scale is not None:
        c *= scale / c.Norm()
    return c, py_from_cpp(c, ms, *rank, herm=herm)


# ------------------------------------------------------------------------------------------- commutators
@pytest.mark.cpp
@pytest.mark.parametrize("rx,ry", [((0, 0, 1), (0, 0, 1)), ((0, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 1)),
                                   ((0, 0, 1), (1, 0, 0)), ((0, 0, 1), (1, 1, 1))])
@pytest.mark.parametrize("hx,hy", [(1, 1), (-1, 1), (-1, -1)])
def test_pv_commutators_vs_cpp(cpp, rx, ry, hx, hy):
    """[PV, PV] (parity even), [PC, PV] and [PV scalar, tensor] (imsrg++ CommutatorScalarScalar/ScalarTensor)."""
    ms = make_ms(2, "C12", "p-shell")
    cms = cpp_modelspace(ms)
    cX, X = _random(cpp, cms, ms, rx, hx)
    cY, Y = _random(cpp, cms, ms, ry, hy)
    assert_close_to_cpp(commutator(X, Y), cpp.Commutator.Commutator(cX, cY), rtol=1e-12, what=f"[{rx},{ry}]")


# ------------------------------------------------------------------------------------------- PV operators
@pytest.mark.cpp
@pytest.mark.parametrize("name", ["Anapole", "AnapoleAxial", "AnapoleAxial_p", "AnapoleAxial_n", "Schiff_2.7",
                                  "VPT_1.0_0.0_0.0", "VPT_0.0_1.0_0.0", "VPT_0.0_0.0_1.0", "VPT_0.3_-0.7_1.1"])
def test_pv_operators_vs_cpp(cpp, name):
    ms = make_ms(2, "O16", hw=16.0)
    cms = cpp_modelspace(ms)              # the C++ operator keeps a pointer to it
    cop = cpp.OperatorFromString(cms, name)
    op = operator_from_string(ms, name)
    assert (op.reduced, op.herm == 1) == (cop.IsReduced(), cop.IsHermitian())
    assert cop.Norm() > 1e-3
    assert_close_to_cpp(op, cop, rtol=1e-12, what=name)


@pytest.mark.cpp
@pytest.mark.parametrize("fname", ["SchiffOp", "SchiffOp_rr2", "SchiffOp_r3"])
def test_schiff_functions_vs_cpp(cpp, fname):
    ms = make_ms(2, "O16", hw=16.0)
    cms = cpp_modelspace(ms)
    cop = getattr(cpp, fname)(cms, 2.7)
    assert_close_to_cpp(getattr(compat, fname)(ms, 2.7).op, cop, rtol=1e-12, what=fname)
    assert_close_to_cpp(getattr(pv, {"SchiffOp": "schiff_op", "SchiffOp_rr2": "schiff_op_rr2", "SchiffOp_r3": "schiff_op_r3"}[fname])(ms, 2.7), cop, rtol=1e-12, what=fname)


def test_vpt_is_parity_odd_scalar():
    ms = make_ms(2, "O16")
    V = pv.tviolating_potential_op(ms, [1.0, 0.0, 0.0])
    assert (V.rank_J, V.rank_T, V.parity, V.herm, V.reduced) == (0, 0, 1, 1, True)
    assert pv.tviolating_potential_op(ms, [0.0, 0.0, 0.0]).norm() == 0.0
    with pytest.raises(ValueError):
        operator_from_string(ms, "VPT_1.0")


# ------------------------------------------------------------------------------------------- generator
@pytest.mark.cpp
@pytest.mark.parametrize("ref,gtype", [("O16", "white"), ("O16", "atan"), ("O16", "imaginary-time"),
                                       ("O16", "qtransfer-atan_2"), ("N14", "shell-model"),
                                       ("N14", "shell-model-atan"), ("N14", "white")])
@pytest.mark.parametrize("hv", [1, -1])
def test_generator_pv_vs_cpp(cpp, systems, ref, gtype, hv):
    ms, cms, cH, H, _, _ = systems[ref]
    cV, V = _random(cpp, cms, ms, (0, 0, 1), hv, scale=5.0)
    g = cpp.GeneratorPV()
    g.SetType(gtype)
    cEta = cpp.Operator(cH)
    cEta.Erase()
    cEta.SetAntiHermitian()
    cEtapv = cpp.Operator(cV)
    cEtapv.Erase()
    (cEtapv.SetAntiHermitian if hv == 1 else cEtapv.SetHermitian)()
    g.UpdateGeneral(cH, cH, cEta)       # sets Generator::H_denom, which GeneratorPV::Update does not
    g.Update(cH, cV, cEta, cEtapv)
    gen = GeneratorPV()
    gen.set_type(gtype)
    Eta, Etapv = H.same_kind(herm=-1), V.same_kind(herm=-hv)
    gen.update(H, V, Eta, Etapv)
    assert cEtapv.Norm() > 1e-3 and Etapv.reduced
    assert_close_to_cpp(Eta, cEta, rtol=1e-12, what=f"Eta {gtype}")
    assert_close_to_cpp(Etapv, cEtapv, rtol=1e-12, what=f"Etapv {gtype}")


# ------------------------------------------------------------------------------------------- BCH
@pytest.mark.cpp
def test_bch_product_pv_vs_cpp(cpp):
    ms = make_ms(2, "O16")
    cms = cpp_modelspace(ms)
    cX, X = _random(cpp, cms, ms, (0, 0, 0), -1, 0.3)
    cXp, Xp = _random(cpp, cms, ms, (0, 0, 1), -1, 0.05)
    cY, Y = _random(cpp, cms, ms, (0, 0, 0), -1, 0.5)
    cYp, Yp = _random(cpp, cms, ms, (0, 0, 1), -1, 0.08)
    cZ, cZp = cpp.BCH.BCH_ProductPV(cX, cXp, cY, cYp)
    Z, Zp = bch_product_pv(X, Xp, Y, Yp)
    assert_close_to_cpp(Z, cZ, rtol=1e-12, what="Z")
    assert_close_to_cpp(Zp, cZp, rtol=1e-12, what="Z_PV")


@pytest.mark.cpp
@pytest.mark.parametrize("rank", [(0, 0, 0), (1, 0, 1), (2, 0, 0), (1, 1, 1)])
def test_bch_transform_pv_vs_cpp(cpp, rank):
    ms = make_ms(2, "O16")
    cms = cpp_modelspace(ms)
    cOm, Om = _random(cpp, cms, ms, (0, 0, 0), -1, 0.5)
    cOmp, Omp = _random(cpp, cms, ms, (0, 0, 1), -1, 0.08)
    cO, O = _random(cpp, cms, ms, rank, 1, 3.0)
    prank = (rank[0], rank[1], 1 - rank[2])
    cOp, Op = _random(cpp, cms, ms, prank, 1, 0.2)
    cA, cAp = cpp.BCH.BCH_TransformPV(cO, cOp, cOm, cOmp)
    A, Ap = bch_transform_pv(O, Op, Om, Omp)
    assert_close_to_cpp(A, cA, rtol=1e-12, what="O'")
    assert_close_to_cpp(Ap, cAp, rtol=1e-12, what="O'_PV")
    cA, cAp = compat.BCH.BCH_TransformPV(*(compat.Operator.wrap(x) for x in (O, Op, Om, Omp)))
    assert_close_to_cpp(cAp.op, cpp.BCH.BCH_TransformPV(cO, cOp, cOm, cOmp)[1], rtol=1e-12, what="compat")


# ------------------------------------------------------------------------------------------- solver
def _quiet(monkeypatch):
    import pyimsrg.solver.pv as pvmod
    monkeypatch.setattr(pvmod, "log", lambda *a, **k: None)


@pytest.mark.cpp
@pytest.mark.parametrize("ref,gtype", [("O16", "white"), ("N14", "shell-model-atan")])
def test_solver_pv_magnus_vs_cpp(cpp, systems, ref, gtype, monkeypatch):
    """Magnus flow with several Omega pairs (omega_norm_max = 0.25), then the transformation of the
    Schiff moment, whose parity-even part is induced by Omega_PV."""
    from .reference.cpp_pv import CppPVFlow
    _quiet(monkeypatch)
    ms, cms, cH, H, cV, V = systems[ref]
    flow = CppPVFlow(cH, cV, gtype)
    flow.magnus(smax=1.5, omega_norm_max=0.25)
    s = IMSRGSolverPV(H, V)
    s.set_generator(gtype)
    s.smax, s.omega_norm_max = 1.5, 0.25
    s.solve()
    assert len(s.omegas) == len(flow.omegas) > 2 and s.s == pytest.approx(flow.s)
    assert_close_to_cpp(s.H_s, flow.H, rtol=1e-12, what="H(s)")
    assert_close_to_cpp(s.V_s, flow.V, rtol=1e-12, what="V(s)")
    cS = cpp.OperatorFromString(cms, "Schiff_2.7")
    cSp = cpp.Operator(cms, 1, 0, 0, 2)
    cSp.SetHermitian()
    cA, cAp = flow.transform(cS, cSp)
    A, Ap = s.transform(operator_from_string(ms, "Schiff_2.7"))
    assert cAp.Norm() > 1e-4
    assert_close_to_cpp(A, cA, rtol=1e-12, what="Schiff")
    assert_close_to_cpp(Ap, cAp, rtol=1e-12, what="Schiff_PV")


@pytest.mark.cpp
@pytest.mark.parametrize("ref,gtype", [("O16", "white"), ("N14", "shell-model-atan")])
def test_solver_pv_rk4_vs_cpp(cpp, systems, ref, gtype, monkeypatch):
    from .reference.cpp_pv import CppPVFlow
    _quiet(monkeypatch)
    ms, cms, cH, H, cV, V = systems[ref]
    cS = cpp.OperatorFromString(cms, "Schiff_2.7")
    cSp = cpp.Operator(cms, 1, 0, 0, 2)
    cSp.SetHermitian()
    flow = CppPVFlow(cH, cV, gtype)
    (cS_s, cSp_s), = flow.rk4(smax=0.5, ds_max=0.25, extra=[(cS, cSp)])
    S = operator_from_string(ms, "Schiff_2.7")
    s = compat.IMSRGSolverPV(compat.Operator.wrap(H), compat.Operator.wrap(V))
    s.SetGeneratorPV(gtype)
    s.SetSmax(0.5)
    s.SetDsmax(0.25)
    s.AddOperator(compat.Operator.wrap(S))
    s.AddOperatorPV(compat.Operator.wrap(Operator(ms, 1, 0, 0, 2)))
    s.Solve_RK4()
    assert flow.nsteps == 2
    assert_close_to_cpp(s.GetH_s().op, flow.H, rtol=1e-12, what="H(s)")
    assert_close_to_cpp(s.GetVPT_s().op, flow.V, rtol=1e-12, what="V(s)")
    assert_close_to_cpp(s.GetOperator(1).op, cS_s, rtol=1e-12, what="S(s)")
    assert_close_to_cpp(s.GetOperatorPV(1).op, cSp_s, rtol=1e-12, what="S_PV(s)")


@pytest.fixture(scope="module")
def py_system(me2j_emax2):
    """Python HF normal-ordered H for O16 (emax 2) and VPT, without the C++ bindings."""
    from pyimsrg.hartreefock import HartreeFock
    from pyimsrg.io.me2j import read_me2j
    from pyimsrg.observables.basic import trel_op
    ms = make_ms(2, "O16", hw=20.0)
    Hb = Operator(ms)
    read_me2j(me2j_emax2, Hb, 2, 4, 2)
    Hb += trel_op(ms)
    hf = HartreeFock(Hb)
    hf.solve()
    return ms, hf.get_normal_ordered_H(), operator_from_string(ms, VPT)


def test_solver_pv_without_pv_is_the_imsrg(py_system, monkeypatch):
    """With V = 0 the PV flow is the ordinary Magnus flow and V(s), Omega_PV stay zero."""
    import pyimsrg.solver.magnus as mag
    _quiet(monkeypatch)
    monkeypatch.setattr(mag, "log", lambda *a, **k: None)
    ms, H, _ = py_system
    V = Operator(ms, 0, 0, 1, 2)
    pc = IMSRGSolver(H)
    pc.smax, pc.omega_norm_max = 1.0, 0.25
    pc.set_generator("white")
    pc.solve()
    s = IMSRGSolverPV(H, V)
    s.smax, s.omega_norm_max = 1.0, 0.25
    s.set_generator("white")
    s.solve()
    assert len(s.omegas) == len(pc.omegas) > 2
    assert s.V_s.norm() == 0.0 and all(o.norm() == 0.0 for o in s.omegas_pv)
    assert s.H_s.zero == pytest.approx(pc.H_s.zero, abs=1e-12)
    assert (s.H_s - pc.H_s).norm() < 1e-12 * pc.H_s.norm()


def test_solver_pv_scratch_matches_memory(py_system, tmp_path, monkeypatch):
    """Omega pairs written to the scratch directory (OMEGA_/OMEGAPV_ files) give the same transformation."""
    _quiet(monkeypatch)
    ms, H, V = py_system
    S = operator_from_string(ms, "Schiff_2.7")
    out = []
    for scratch in ("", str(tmp_path)):
        s = IMSRGSolverPV(H, V)
        s.scratch = scratch
        s.smax, s.omega_norm_max = 1.0, 0.25
        s.solve()
        out.append((s.n_omega_written, len(s.omegas)) + s.transform(S))
        if scratch:
            assert s.n_omega_written > 0
            assert any(p.name.startswith("OMEGAPV_") for p in tmp_path.iterdir())
            s.cleanup_scratch()
            assert not any(tmp_path.iterdir())
    (n0, l0, A0, B0), (n1, l1, A1, B1) = out
    assert n0 == 0 and n1 + l1 == l0
    assert B0.norm() > 1e-4
    assert (A0 - A1).norm() < 1e-12 * A0.norm() and (B0 - B1).norm() < 1e-12 * B0.norm()


def test_solver_pv_flow_status_file(py_system, tmp_path, monkeypatch):
    _quiet(monkeypatch)
    ms, H, V = py_system
    s = IMSRGSolverPV(H, V)
    s.set_flowfile(str(tmp_path / "flow.dat"))
    s.smax = 0.2
    s.solve()
    lines = (tmp_path / "flow.dat").read_text().splitlines()
    assert "||Eta_pv||" in lines[1] and len(lines) >= 5
    assert float(lines[-1].split()[2]) == pytest.approx(s.H_s.zero)


# ------------------------------------------------------------------------------------------- RPA
@pytest.mark.cpp
@pytest.mark.parametrize("J,parity,Tz,iso", [(0, 1, 0, False), (1, 1, 0, True), (2, 0, 0, False), (1, 0, 1, False)])
@pytest.mark.parametrize("method", ["SolveCP", "SolveTDA", "SolveRPA"])
def test_rpa_vs_cpp(cpp, systems, J, parity, Tz, iso, method):
    ms, cms, cH, H, _, _ = systems["O16"]
    crpa, prpa = cpp.RPA(cH), compat.RPA(compat.Operator.wrap(H))
    for r in (crpa, prpa):
        r.ConstructAMatrix(J, parity, Tz, iso)
        r.ConstructBMatrix(J, parity, Tz, iso)
        getattr(r, method)()
    ce, pe = np.array(crpa.GetEnergies()), np.array(prpa.GetEnergies())
    assert len(ce) == len(pe) > 0
    np.testing.assert_allclose(pe, ce, atol=1e-10)
    if Tz == 0 and parity == 1:
        cO, O = _random(cpp, cms, ms, (J, Tz, parity), 1)
        pairs = [(0, l) for l in range(ms.norbits) if ms.l[l] % 2 != ms.l[0] % 2 and ms.tz2[l] == ms.tz2[0]][:2]
        for k, l in pairs:
            assert prpa.PVCouplingEffectiveCharge(compat.Operator.wrap(O), k, l) == pytest.approx(
                crpa.PVCouplingEffectiveCharge(cO, k, l), rel=1e-10, abs=1e-12)
        for mu in range(2):
            assert abs(prpa.TransitionToGroundState(compat.Operator.wrap(O), mu)) == pytest.approx(
                abs(crpa.TransitionToGroundState(cO, mu)), rel=1e-10, abs=1e-12)


def test_rpa_energy_and_cp_charge_run(py_system):
    """GetEgs and StraightforwardCPEffectiveCharge (not bound in pyIMSRG)."""
    ms, H, _ = py_system
    r = RPA(H)
    assert np.isfinite(r.get_egs())
    E1 = operator_from_string(ms, "E1")
    assert np.isfinite(r.straightforward_cp_effective_charge(E1, 0, 2))
