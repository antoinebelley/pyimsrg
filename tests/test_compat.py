"""pyimsrg.compat (the pyIMSRG interface used by imsrg_toolkit) and the arithmetic of NO2B storages."""
import numpy as np
import pytest

import pyimsrg.compat as compat
from pyimsrg.io.no2b import ThreeBodyNO2B

from .conftest import INTERACTIONS
from .helpers import make_ms

HALF_3N = INTERACTIONS / "NO2B_half_ThBME_3NFJmax15_c1_0_c3_0_c4_0_cD_1_cE_0_NonLocal4_394_IS_hw10_ms16_32_28.stream.bin"


# ------------------------------------------------------------------------------ NO2B arithmetic
@pytest.mark.parametrize("round_half", [False, True])
def test_no2b_scale_add_rounding(monkeypatch, round_half):
    """w1 V1 + w2 V2 on 16-bit storage: half.hpp rounding (imsrg++) or promotion to 32 bits (default)."""
    monkeypatch.setattr(ThreeBodyNO2B, "round_half_arithmetic", round_half)
    ms = make_ms(2, "O16", e3max=6)
    rng = np.random.default_rng(1)
    a, b = ThreeBodyNO2B(ms, precision="half"), ThreeBodyNO2B(ms, precision="half")
    a.data[:] = rng.normal(size=a.size)
    b.data[:] = rng.normal(size=b.size)
    a16, b16 = a.data.copy(), b.data.copy()
    w1, w2 = 0.731, -1.37
    a *= w1
    b *= w2
    a += b
    exact = w1 * a16.astype(np.float64) + w2 * b16.astype(np.float64)
    if round_half:  # products in float, then every result rounded to 16 bits
        s1 = (a16.astype(np.float32) * np.float32(w1)).astype(np.float16)
        s2 = (b16.astype(np.float32) * np.float32(w2)).astype(np.float16)
        expect = (s1.astype(np.float64) + s2.astype(np.float64)).astype(np.float16)
        assert a.data.dtype == np.float16
    else:           # float *= double, float += float
        s1 = (a16.astype(np.float64) * w1).astype(np.float32)
        s2 = (b16.astype(np.float64) * w2).astype(np.float32)
        expect = s1 + s2
        assert a.data.dtype == np.float32
        assert np.max(np.abs(a.data - exact)) < 1e-6 * np.max(np.abs(exact))
    assert np.array_equal(a.data, expect)
    assert b.dtype == np.float16  # the precision of the files read into it does not change


def test_no2b_arithmetic_resets_contractions():
    """The cached HF contractions follow the matrix elements through *=, += and erase."""
    ms = make_ms(2, "O16", e3max=6)
    V = ThreeBodyNO2B(ms)
    V.data[:] = np.random.default_rng(2).normal(size=V.size)
    rho = np.diag(ms.occ)
    tbc = ms.channels[ms.sorted_channels[0]]
    no2b_of = lambda: V.no2b_channel(tbc, rho).cpu().numpy()
    mono, no2b = V.monopole_contract(rho), no2b_of()
    assert np.abs(mono).max() > 0 and np.abs(no2b).max() > 0
    V *= 2.0
    assert np.allclose(V.monopole_contract(rho), 2 * mono, rtol=1e-6)
    assert np.allclose(no2b_of(), 2 * no2b, rtol=1e-6)
    V += V.copy()
    assert np.allclose(no2b_of(), 4 * no2b, rtol=1e-6)
    V.erase()
    assert not V.monopole_contract(rho).any() and not no2b_of().any()


# ------------------------------------------------------------------------------ compat semantics
def test_compat_threebody_arithmetic():
    ms = compat.ModelSpace(2, "O16", "O16")
    ms.SetE3max(6)
    H, tmp = compat.Operator(ms, 0, 0, 0, 3), compat.Operator(ms, 0, 0, 0, 3)
    tmp.ThreeBody.SetMode("no2bhalf")
    tmp.ThreeBody.storage.data[:] = 1.0
    H += tmp                              # H has no storage yet: it gets a copy (ThreeBodyME::Clone)
    assert H.ThreeBody.GetStorageMode() == "no2bhalf" and H.ThreeBody.storage is not tmp.ThreeBody.storage
    H *= 3.0
    assert np.all(H.ThreeBody.storage.data == 3.0) and np.all(tmp.ThreeBody.storage.data == 1.0)
    H -= tmp
    assert np.all(H.ThreeBody.storage.data == 2.0)
    two_body = compat.Operator(ms, 0, 0, 0, 2)
    two_body.ThreeBody = H.ThreeBody.copy()
    two_body *= 5.0                       # as in imsrg++, the 3N part is scaled only for particle rank > 2
    assert np.all(two_body.ThreeBody.storage.data == 2.0)
    single = compat.Operator(ms, 0, 0, 0, 3)
    single.ThreeBody.SetMode("no2b")
    with pytest.raises(ValueError, match="incompatible storage modes"):
        single += H
    tmp.Erase()
    assert not tmp.ThreeBody.storage.data.any()
    with pytest.raises(NotImplementedError):
        H.DoNormalOrdering()
    with pytest.raises(NotImplementedError):
        H.ThreeBody.SetMode("pn")


def test_compat_unsupported_switches():
    from pyimsrg.commutator import factorized
    from pyimsrg.solver import bch
    FD = compat.Commutator.FactorizedDoubleCommutator
    FD.SetUse_1b_Intermediates(False)
    FD.SetUse_2b_Intermediates(False)
    assert not factorized.use_1b_intermediates and not factorized.use_2b_intermediates
    compat.BCH.SetUseFactorizedCorrection(True)            # IMSRG(3f2) switches are available
    assert bch.use_factorized_correction and bch.use_factorized_correction_bch_product
    compat.BCH.SetUseFactorizedCorrection(False)
    assert not bch.use_factorized_correction and not bch.use_factorized_correction_bch_product
    with pytest.raises(NotImplementedError):
        compat.Generator().SetUseIsospinAveraging(True)


def test_compat_copies(me2j_emax2):
    """Operator(op) and IMSRGSolver.GetH_s return copies, as the C++ value semantics do."""
    ms = compat.ModelSpace(2, "O16", "O16")
    H = compat.Operator(ms)
    compat.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, H, 2, 4, 2)
    H += compat.Trel_Op(ms)
    H2 = compat.Operator(H)
    H2 *= 2.0
    assert H2.TwoBodyNorm() == pytest.approx(2 * H.TwoBodyNorm())
    hf = compat.HartreeFock(H)
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2)
    assert HNO.ZeroBody == pytest.approx(hf.EHF, abs=1e-12)
    solver = compat.IMSRGSolver(HNO)
    Hs = solver.GetH_s()
    Hs.ZeroBody += 1.0
    assert solver.GetH_s().ZeroBody == pytest.approx(HNO.ZeroBody, abs=1e-12)


def test_compat_solver_removes_omega_files(me2j_emax2, tmp_path):
    """Like the IMSRGSolver destructor of imsrg++, the Omega files in the scratch directory go with the solver."""
    import gc
    ms = compat.ModelSpace(2, "O16", "O16")
    H = compat.Operator(ms)
    rw = compat.ReadWrite()
    rw.ReadBareTBME_Darmstadt(me2j_emax2, H, 2, 4, 2)
    H += compat.Trel_Op(ms)
    hf = compat.HartreeFock(H)
    hf.Solve()
    rw.SetScratchDir(str(tmp_path))
    solver = compat.IMSRGSolver(hf.GetNormalOrderedH(2))
    solver.SetReadWrite(rw)
    solver.SetOmegaNormMax(0.05)
    solver.SetSmax(5)
    solver.SetGenerator("atan")
    solver.Solve()
    assert list(tmp_path.glob("OMEGA_*"))
    del solver
    gc.collect()
    assert not list(tmp_path.glob("OMEGA_*"))


# ------------------------------------------------------------------------------ vs pyIMSRG
def toolkit_flow(lib, me2j, ref, valence, A, outdir, mode=None, terms3=(), operators=("Rp2", "E2")):
    """The calls of imsrg_toolkit (read_interaction_combine_delta, run_combine_delta, evolve_operators)."""
    ms = lib.ModelSpace(2, ref, valence)
    ms.SetE3max(6)
    ms.SetLmax(2)
    ms.SetHbarOmega(20)
    ms.SetTargetMass(A)
    rw = lib.ReadWrite()
    H, tmp = lib.Operator(ms, 0, 0, 0, 3), lib.Operator(ms, 0, 0, 0, 3)
    for op in (H, tmp):
        op.SetHermitian()
        if mode:
            op.ThreeBody.SetMode(mode)
    rw.ReadBareTBME_Darmstadt(me2j, H, 2, 4, 2)
    H *= 0.7
    rw.ReadBareTBME_Darmstadt(me2j, tmp, 2, 4, 2)
    tmp.ScaleTwoBody(0.3)
    H += tmp
    tmp.Erase()
    for filename, ints, w in terms3:
        tmp.ThreeBody.ReadFile([filename], ints)
        tmp *= w
        H += tmp
        tmp.Erase()
    H += lib.Trel_Op(ms)
    hf = lib.HFMBPT(H)
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2)
    out = {"EHF": HNO.ZeroBody, "MP2": HNO.GetMP2_Energy(), "MP2_3B": HNO.GetMP2_3BEnergy(),
           "MP3": list(HNO.GetMP3_Energy())}
    if not operators:
        return out
    s = lib.IMSRGSolver(HNO)
    s.SetHin(HNO)
    s.SetReadWrite(rw)
    s.SetMethod("magnus")
    s.SetDenominatorPartitioning("Epstein_Nesbet")
    s.SetEtaCriterion(1e-6)
    s.SetSmax(500)
    s.SetDsmax(0.5)
    s.SetDs(0.5)
    s.SetdOmega(0.2)
    s.SetOmegaNormMax(0.25)
    s.SetGenerator("atan")
    s.Solve()
    if valence != ref:
        s.SetSmax(1000)
        s.SetGenerator("shell-model-atan")
        s.Solve()
    Hs = s.GetH_s()
    out["E0"] = Hs.ZeroBody
    rw.WriteTokyo(Hs.UndoNormalOrdering().DoNormalOrderingCore(), f"{outdir}/H.snt", "")
    for name in operators:
        op = lib.OperatorFromString(ms, name)
        if op.GetJRank() == 0 and (op.GetTRank() != 0 or op.GetParity() != 0):
            op.MakeNotReduced()
        op = s.Transform(hf.TransformToHFBasis(op).DoNormalOrdering())
        op = op.UndoNormalOrdering().DoNormalOrderingCore()
        out[name] = op.ZeroBody
        if op.GetJRank() == 0 and op.GetTRank() == 0 and op.GetParity() == 0:
            rw.WriteTokyo(op, f"{outdir}/{name}.snt", "op")
        else:
            rw.WriteTensorTokyo(f"{outdir}/{name}.snt", op)
    return out


def snt_numbers(path):
    return [float(t) for line in open(path) if not line.startswith("!") for t in line.split()]


def assert_results_close(cpp_res, py_res, tol):
    for k, v in cpp_res.items():
        assert np.allclose(py_res[k], v, rtol=0, atol=tol), f"{k}: pyimsrg {py_res[k]}, imsrg++ {v}"


@pytest.mark.cpp
@pytest.mark.parametrize("ref,valence,A", [("O16", "O16", 16),
                                           pytest.param("N14", "p-shell", 14, marks=pytest.mark.slow)])
def test_toolkit_flow_matches_pyimsrg(cpp, me2j_emax2, tmp_path, ref, valence, A):
    (tmp_path / "cpp").mkdir()
    (tmp_path / "py").mkdir()
    res_cpp = toolkit_flow(cpp, me2j_emax2, ref, valence, A, tmp_path / "cpp")
    res_py = toolkit_flow(compat, me2j_emax2, ref, valence, A, tmp_path / "py")
    assert_results_close(res_cpp, res_py, 1e-9)
    for name in ("H", "Rp2", "E2"):
        a, b = snt_numbers(tmp_path / "cpp" / f"{name}.snt"), snt_numbers(tmp_path / "py" / f"{name}.snt")
        assert len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-9), name


@pytest.mark.cpp
@pytest.mark.production
def test_weighted_half_3n_matches_pyimsrg(cpp, me2j_emax2, tmp_path, monkeypatch):
    """w1 V3 + w2 V3 from a 16-bit NO2B file: identical to imsrg++ with its rounding, close without it."""
    if not HALF_3N.exists():
        pytest.skip(f"missing {HALF_3N}")
    terms3 = [(str(HALF_3N), [16, 32, 28], 0.731), (str(HALF_3N), [16, 32, 28], -1.37)]
    args = (me2j_emax2, "O16", "O16", 16, tmp_path, "no2bhalf", terms3, ())
    res_cpp = toolkit_flow(cpp, *args)
    monkeypatch.setattr(ThreeBodyNO2B, "round_half_arithmetic", True)
    assert_results_close(res_cpp, toolkit_flow(compat, *args), 1e-9)
    monkeypatch.setattr(ThreeBodyNO2B, "round_half_arithmetic", False)
    assert_results_close(res_cpp, toolkit_flow(compat, *args), 1e-3)
