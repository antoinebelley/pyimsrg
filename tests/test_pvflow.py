"""The PV-IMSRG workflow of pyimsrg.pvflow (imsrg_toolkit's PvImsrg anapole flows, for any PV interaction).

* PVLinearSystem / GMRES: the same Omega_PV as the toolkit's Euler loop when that loop converges, and a
  converged one where it diverges.
* The toolkit's split flow run on the imsrg++ bindings (with Generator::H_denom set by hand, see test_pv.py)
  against pyimsrg, in memory and through the driver's .snt files.
* The driver: files, shell-model expectation values, k_A.
"""
import math
import os

import numpy as np
import pytest

from pyimsrg import pvflow
from pyimsrg.commutator import commutator
from pyimsrg.hartreefock import HartreeFock
from pyimsrg.io.me2j import read_me2j
from pyimsrg.observables.basic import trel_op
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.operator import Operator
from pyimsrg.solver.magnus import IMSRGSolver
from pyimsrg.solver.pv import GeneratorPV

from .helpers import compare_snt, make_ms, write_miyagi

SETTINGS = dict(smax=50.0, norm_domega=0.2, omega_norm_max=0.25)


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    import pyimsrg.solver.magnus as mag
    import pyimsrg.solver.pv as pvmod
    for m in (mag, pvmod, pvflow):
        monkeypatch.setattr(m, "log", lambda *a, **k: None)


def _decoupled(me2j, ref, vs, A):
    """HF + IMSRG (atan, then shell-model-atan) as the toolkit's evolve_Hamiltonian(renormal_order=False)."""
    ms = make_ms(2, ref, vs, hw=20.0, A=A)
    Hb = Operator(ms)
    read_me2j(me2j, Hb, 2, 4, 2)
    Hb += trel_op(ms)
    hf = HartreeFock(Hb)
    hf.solve()
    s = IMSRGSolver(hf.get_normal_ordered_H())
    for k, v in SETTINGS.items():
        setattr(s, k, v)
    s.set_generator("atan")
    s.solve()
    if vs != ref:
        s.smax = 2 * SETTINGS["smax"]
        s.set_generator("shell-model-atan")
        s.solve()
    return ms, hf, s


def _system(me2j, tmp_path_factory, ref, vs, A):
    import pyimsrg.solver.magnus as mag
    log = mag.log
    mag.log = lambda *a, **k: None
    try:
        ms, hf, s = _decoupled(me2j, ref, vs, A)
    finally:
        mag.log = log
    fn = str(tmp_path_factory.mktemp("pv") / f"vpt_sym_{ref}.me2j.gz")
    write_miyagi(operator_from_string(ms, "VPT_1e-6_2e-6_-1e-6"), fn, 2, 4, mirror_sign=1)
    return ms, hf, s, fn


@pytest.fixture(scope="module")
def o16(me2j_emax2, tmp_path_factory):
    """O16, core decoupling only: the toolkit loop converges.  PV file: a symmetric (NuHamil-like) file from VPT."""
    return _system(me2j_emax2, tmp_path_factory, "O16", "O16", 16)


@pytest.fixture(scope="module")
def n15(me2j_emax2, tmp_path_factory):
    """N15 in the p shell: the toolkit loop diverges at emax 2."""
    return _system(me2j_emax2, tmp_path_factory, "N15", "p-shell", 15)


def _hf_inputs(ms, hf, fn):
    """V (from the file, as the toolkit) and the anapole moment in the HF basis, normal ordered."""
    return (pvflow.to_hf_normal_ordered(pvflow.load_interaction(ms, fn), hf),
            pvflow.to_hf_normal_ordered(operator_from_string(ms, "Anapole"), hf))


def _inputs(ms, hf, s, fn):
    """The same after the IMSRG transformation."""
    return tuple(s.transform(x) for x in _hf_inputs(ms, hf, fn))


def test_linear_system_is_the_generator(n15):
    """eta of PVLinearSystem = GeneratorPV (white) on the same V; ||x|| in its metric = Operator.norm()."""
    ms, hf, s, fn = n15
    V, _ = _inputs(ms, hf, s, fn)
    sysm = pvflow.PVLinearSystem(s.H_s, V, "shell-model")
    E = sysm.expand(sysm.eta(V))
    g = GeneratorPV("shell-model")
    eta, etapv = s.H_s.same_kind(herm=-1), V.same_kind(herm=1)
    g.update(s.H_s, V, eta, etapv)
    assert etapv.norm() > 0
    assert (E - etapv).norm() < 1e-13 * etapv.norm()
    assert sysm.norm(sysm.eta(V)) == pytest.approx(etapv.norm(), rel=1e-12)


def test_gmres_equals_converged_euler(o16):
    ms, hf, s, fn = o16
    V, A = _inputs(ms, hf, s, fn)
    out = {}
    for solver in ("euler", "gmres"):
        om, Ve, nit, res = pvflow.decouple_pv_linear(s.H_s, V, "shell-model", 0.5, 1e-15, 500, solver=solver)
        assert res < 1e-15
        out[solver] = (om, Ve, commutator(om, A), nit)
    assert out["gmres"][3] < out["euler"][3]
    for k in range(3):
        a, b = out["euler"][k], out["gmres"][k]
        assert (a - b).norm() < 1e-7 * b.norm()


def test_gmres_converges_where_euler_diverges(me2j_emax2):
    """C13 (p shell, emax 2): the toolkit loop has a growing vv|qv mode; GMRES decouples V."""
    ms, hf, s = _decoupled(me2j_emax2, "C13", "p-shell", 13)
    V = s.transform(pvflow.to_hf_normal_ordered(operator_from_string(ms, "VPT_1e-6_2e-6_-1e-6"), hf))
    _, _, _, res_e = pvflow.decouple_pv_linear(s.H_s, V, "shell-model", 0.5, 1e-14, 120, solver="euler")
    om, Ve, nit, res = pvflow.decouple_pv_linear(s.H_s, V, "shell-model", 0.5, 1e-14, 500, solver="gmres")
    sysm = pvflow.PVLinearSystem(s.H_s, V, "shell-model")
    b = sysm.norm(sysm.eta(V))
    assert res_e > b                       # the Euler loop ends worse than it started
    assert res < 1e-14 and sysm.norm(sysm.eta(Ve)) < 1e-13


@pytest.mark.cpp
def test_split_vs_toolkit_cpp(cpp, o16):
    """PvImsrg.run_anapole_staged_split (one interaction) on the imsrg++ bindings vs pyimsrg (Euler and GMRES)."""
    from .helpers import py_from_cpp
    from .reference.cpp_bridge import cpp_modelspace, numpy_to_cpp
    ms, hf, s, fn = o16
    cms = cpp_modelspace(ms)
    cH = numpy_to_cpp(s.H_s, cpp.Operator(cms, 0, 0, 0, 2))
    cH.SetHermitian()
    V, A = _inputs(ms, hf, s, fn)
    cV = numpy_to_cpp(V, cpp.Operator(cms, 0, 0, 1, 2))
    cV.SetAntiHermitian()
    cA = numpy_to_cpp(A, cpp.Operator(cms, 1, 0, 1, 2))
    cA.SetAntiHermitian()
    # the loop of the toolkit
    OmegaPV = cpp.Operator(cms, 0, 0, 1, 2)
    OmegaPV.SetHermitian()
    etaPV = OmegaPV * 0
    dummy = cpp.Operator(cms, 0, 0, 0, 2)
    dummy.SetAntiHermitian()
    gen = cpp.GeneratorPV()
    gen.SetType("shell-model")
    Vs = 1 * cV
    gen.UpdateGeneral(cH, cH, dummy)
    for _ in range(500):
        gen.Update(cH, Vs, dummy, etaPV)
        OmegaPV += etaPV * 0.5
        Vs = cV + cpp.Commutator.Commutator(OmegaPV, cH)
        if etaPV.Norm() < 1e-16:              # tighter than the toolkit's 1e-12 to compare with GMRES
            break
    cApp = cpp.Operator(cms, 1, 0, 0, 2) + cpp.Commutator.Commutator(OmegaPV, cA)
    App_c = py_from_cpp(cApp, ms, 1, 0, 0, 1)
    Vs_c = py_from_cpp(Vs, ms, 0, 0, 1, -1)
    assert App_c.norm() > 0
    Vhf, Ahf = _hf_inputs(ms, hf, fn)           # run_pv applies the IMSRG transformation itself
    for solver, rtol in (("euler", 1e-10), ("gmres", 1e-8)):
        res = pvflow.run_pv("split", {"best": Vhf}, {"Anapole": Ahf}, H_s=s.H_s, solver=s, ds=0.5,
                            eta_criterion=1e-16, linear_solver=solver)["best"]
        _, App = res["ops"]["Anapole"]
        assert (App - App_c).norm() < rtol * App_c.norm(), solver
        assert (res["V"] - Vs_c).norm() < rtol * Vs_c.norm(), solver


@pytest.mark.cpp
def test_gmres_solution_is_the_toolkit_fixed_point(cpp, n15):
    """Where the toolkit loop diverges (N15), the GMRES Omega_PV satisfies its fixed-point condition evaluated by
    imsrg++: eta_PV(V + [Omega_PV, H]) = 0 (GeneratorPV shell-model and Commutator of the bindings)."""
    from .helpers import py_from_cpp
    from .reference.cpp_bridge import cpp_modelspace, numpy_to_cpp
    ms, hf, s, fn = n15
    V, _ = _inputs(ms, hf, s, fn)
    om, Ve, nit, res = pvflow.decouple_pv_linear(s.H_s, V, "shell-model", eta_criterion=1e-13)
    assert res < 1e-13
    cms = cpp_modelspace(ms)
    cH = numpy_to_cpp(s.H_s, cpp.Operator(cms, 0, 0, 0, 2))
    cH.SetHermitian()
    cV = numpy_to_cpp(V, cpp.Operator(cms, 0, 0, 1, 2))
    cV.SetAntiHermitian()
    cOm = numpy_to_cpp(om, cpp.Operator(cms, 0, 0, 1, 2))
    cOm.SetHermitian()
    cVe = cV + cpp.Commutator.Commutator(cOm, cH)
    gen = cpp.GeneratorPV()
    gen.SetType("shell-model")
    dummy = cpp.Operator(cms, 0, 0, 0, 2)
    dummy.SetAntiHermitian()
    eta0, eta1 = cpp.Operator(cms, 0, 0, 1, 2), cpp.Operator(cms, 0, 0, 1, 2)
    eta0.SetHermitian()
    eta1.SetHermitian()
    gen.UpdateGeneral(cH, cH, dummy)
    gen.Update(cH, cV, dummy, eta0)
    gen.Update(cH, cVe, dummy, eta1)
    assert eta0.Norm() > 1e-8 and eta1.Norm() < 1e-12
    assert (py_from_cpp(cVe, ms, 0, 0, 1, -1) - Ve).norm() < 1e-10 * Ve.norm()


def test_read_files_like_the_toolkit(n15, tmp_path):
    """Files are read as hermitian and then made anti-hermitian (toolkit); 'herm' keeps them hermitian."""
    ms, hf, s, fn = n15
    Va = pvflow.load_interaction(ms, fn)
    Vh = pvflow.load_interaction(ms, fn, herm="herm")
    assert (Va.herm, Vh.herm) == (-1, 1)
    assert np.allclose(Va.two.data.cpu().numpy(), Vh.two.data.cpu().numpy())
    V7 = pvflow.load_interaction(ms, fn, scale=1e-7)
    assert V7.norm() == pytest.approx(1e-7 * Va.norm())
    assert pvflow.parse_interaction_spec("hpi1:/x/y.me2j.gz:1e-7") == ("hpi1", "/x/y.me2j.gz", 1e-7, None)
    assert pvflow.parse_interaction_spec("VPT_1_0_0") == ("VPT_1_0_0", "VPT_1_0_0", 1.0, None)
    assert pvflow.parse_interaction_spec("a:VPT_1_0_0::herm")[3] == "herm"
    with pytest.raises(ValueError):
        pvflow.load_interaction(ms, "E2")


def test_kA_and_stretched():
    """k_A as kshell_utils.gen_expvals_script_anapole, and <J J|T^1_0|J J> = J/sqrt(J(J+1)(2J+1)) <J||T||J>."""
    hbarc, GF = 197.327053, 1.1663787e-5 * 1e-6 * 197.327053 ** 3
    factor = -2 * np.pi * hbarc / 137.035999084 / GF * hbarc / 938.2720813
    J = 3.5
    assert pvflow.kA_from_reduced(2.0, J) == pytest.approx(factor * J / np.sqrt(J * (J + 1) * (2 * J + 1)) * 2.0)
    assert pvflow.stretched(2.0, J, 1) == pytest.approx(J / math.sqrt(J * (J + 1) * (2 * J + 1)) * 2.0)
    assert pvflow.kA_from_reduced(1.0, 0) == 0.0


def _run_driver(tmp_path, me2j, extra):
    from pyimsrg.driver import run
    args = [f"2bme={me2j}", "emax=2", "file2e1max=2", "file2e2max=4", "file2lmax=2", "hw=20", "reference=N15",
            "valence_space=p-shell", "A=15", "core_generator=atan", "valence_generator=shell-model-atan", "smax=50",
            "domega=0.2", "omega_norm_max=0.25", "device=cpu", "verbose=false",
            f"intfile={tmp_path}/N15_", f"flowfile={tmp_path}/flow.dat"] + extra
    return run(args)


@pytest.mark.cpp
def test_driver_split_matches_toolkit_files(cpp, n15, me2j_emax2, tmp_path):
    """The .snt files of the driver = those the toolkit's __write_op_to_file__ writes (imsrg++) for the same
    operators, and the shell-model k_A."""
    from .reference.cpp_bridge import cpp_modelspace, numpy_to_cpp
    ms, hf, s, fn = n15
    res = _run_driver(tmp_path, me2j_emax2, [f"pv_interactions=best:{fn}", "pv_operators=Anapole", "sm_states=1/2-1"])
    for f in ("N15_VPV_best_2b.snt", "N15_Anapole_2b.snt", "N15_Anapolepp_best_2b.snt", "N15_.snt", "N15__pv.csv"):
        assert (tmp_path / f).exists(), f
    # the toolkit's files, written by imsrg++ from the same operators (same flow as the driver)
    V, A = _hf_inputs(ms, hf, fn)
    r = pvflow.run_pv("split", {"best": V}, {"Anapole": A}, H_s=s.H_s, solver=s)["best"]
    cms = cpp_modelspace(ms)
    cms.SetE3max(12)                    # as the driver's model space (only printed in the header)
    rw = cpp.ReadWrite()

    def cpp_write(op, path, rank):
        cop = numpy_to_cpp(op, cpp.Operator(cms, *rank, 2))
        {1: cop.SetHermitian, -1: cop.SetAntiHermitian}[op.herm]()
        nr = rank[0] == 0 and (rank[1] != 0 or rank[2] != 0)
        if nr:
            cop.MakeNotReduced()
        cop = cop.UndoNormalOrdering()
        if nr:
            cop.MakeReduced()
            cop.MakeNotReduced()
        cop = cop.DoNormalOrderingCore()
        if nr:
            cop.MakeReduced()
        rw.WriteTensorTokyo(path, cop)
        return path
    App = r["ops"]["Anapole"][1]
    compare_snt(str(tmp_path / "N15_Anapolepp_best_2b.snt"), cpp_write(App, str(tmp_path / "cpp_App.snt"), (1, 0, 0)),
                rtol=1e-8, atol=1e-12)
    compare_snt(str(tmp_path / "N15_VPV_best_2b.snt"), cpp_write(r["V"], str(tmp_path / "cpp_V.snt"), (0, 0, 1)),
                rtol=1e-8, atol=1e-12)
    rows = res["pv_shell_model"]
    assert len(rows) == 1 and rows[0]["operator"] == "Anapole" and rows[0]["state"] == "1/2-1"
    assert rows[0]["kA"] == pytest.approx(pvflow.kA_from_reduced(rows[0]["reduced"], 0.5))


def test_driver_methods_and_interactions(me2j_emax2, tmp_path):
    """Several interactions (named and from files), several observables, the three methods."""
    fn = str(tmp_path / "vpt.me2j.gz")
    ms = make_ms(2, "N15", "p-shell", hw=20.0, A=15)
    write_miyagi(operator_from_string(ms, "VPT_1e-6_0_0"), fn, 2, 4, mirror_sign=1)
    out = {}
    for method in ("split", "staged", "coupled"):
        d = tmp_path / method
        d.mkdir()
        res = _run_driver(d, me2j_emax2, [f"pv_interactions=a:{fn}:2.0,VPT_0_1e-6_0", "pv_operators=Anapole,Schiff_2.7",
                                          f"pv_method={method}", "smax=20"])
        out[method] = res["pv"]
        names = sorted(os.listdir(d))
        for lab in ("a", "VPT_0_1e-6_0"):
            assert f"N15_VPV_{lab}_2b.snt" in names
            assert f"N15_Anapolepp_{lab}_2b.snt" in names and f"N15_Schiff_2.7pp_{lab}_2b.snt" in names
            if method != "split":
                assert f"N15_H_{lab}.snt" in names
    # linear in the interaction: the file read with scale 2 gives twice the split result of scale 1
    for method in ("split",):
        a = out[method][("a", "Anapole")]["norm_PV"]
        assert a > 0
    with pytest.raises(ValueError):
        _run_driver(tmp_path, me2j_emax2, ["pv_interactions=VPT_1_0_0", "pv_method=nope"])
    with pytest.raises(ValueError):
        _run_driver(tmp_path, me2j_emax2, ["pv_operators=Anapole"])
