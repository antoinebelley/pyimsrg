"""Split-Omega IMSRG(3f2): the factorized double commutator with distinct outer and inner operators,
[A, [B, Gamma]_3b]_{1b,2b} (factorized.py / factorized_tensor.py with ``inner``), and the cross terms
[Omega_a, [Omega_b, F_b]_3b] of bch_transform and the solver (not in imsrg++).

* the kernels against the explicit three-body evaluation of imsrg++, [A, comm223(B, Gamma)]_{1b,2b} with
  E3max = 3 emax (scalar: comm223ss/comm231ss/comm232ss, tensor: the st versions);
* the equal-split identity: Omega split into k commuting pieces Omega/k, transformed one after the other with the
  cross terms, gives the single-Omega IMSRG(3f2) transformation (to rounding); without them it does not;
* the flow: H(s) of a split-Omega flow equals the transformation of H(0) with all its Omegas (same pairs).
"""
import pytest
import torch

from pyimsrg.commutator import factorized as F
from pyimsrg.operator import Operator
from pyimsrg.solver import bch

from .helpers import make_ms, new_cpp_op, new_cpp_op3, py_from_cpp, random_pair
from .reference.cpp_bridge import cpp_modelspace


def _rel(Z, R):
    d1 = float((Z.one - R.one).abs().max()) / max(float(R.one.abs().max()), 1.0)
    d2 = float((Z.two.data - R.two.data).abs().max()) / float(R.two.data.abs().max())
    return max(d1, d2)


def _diff(a, b):
    return max(float((a.one - b.one).abs().max()), float((a.two.data - b.two.data).abs().max()))


def _three_ops(cms, ms, hc, rank=(0, 0, 0)):
    cA, cC, A, C = random_pair(cms, ms, -1, hc, rank=rank)
    cB, _, B, _ = random_pair(cms, ms, -1, hc, rank=rank)
    assert _diff(A, B) > 1.0
    return cA, cB, cC, A, B, C


@pytest.mark.cpp
@pytest.mark.parametrize("space,hc", [((2, "He6", "He6"), 1), ((2, "He6", "He6"), -1), ((2, "O16", "O16"), 1),
                                      ((2, "N14", "p-shell"), 1)], ids=str)
def test_cross_kernel_scalar_vs_explicit_three_body(cpp, space, hc):
    ms = make_ms(*space)
    ms.e3max = 3 * space[0]
    cms = cpp_modelspace(ms)
    cms.SetE3max(3 * space[0])
    cA, cB, cC, A, B, C = _three_ops(cms, ms, hc)
    cW = new_cpp_op3(cms, herm=hc)
    cpp.Commutator.comm223ss(cB, cC, cW)
    cZ = new_cpp_op(cms, herm=hc)
    cpp.Commutator.comm231ss(cA, cW, cZ)
    cpp.Commutator.comm232ss(cA, cW, cZ)
    Z = Operator(ms, herm=hc)
    F.comm223_231(A, C, Z, inner=B)
    F.comm223_232(A, C, Z, inner=B)
    assert _rel(Z, py_from_cpp(cZ, ms, herm=hc)) < 1e-13


TENSOR_CASES = [("He6", (1, 0, 0), 1), ("He6", (1, 1, 0), 1),
                pytest.param("He6", (2, 0, 0), -1, marks=pytest.mark.slow),
                pytest.param("He6", (0, 2, 0), 1, marks=pytest.mark.slow),
                pytest.param("O16", (0, 0, 1), 1, marks=pytest.mark.slow),
                pytest.param("O16", (1, 1, 0), -1, marks=pytest.mark.slow)]


@pytest.mark.cpp
@pytest.mark.parametrize("ref,rank,hc", TENSOR_CASES, ids=str)
def test_cross_kernel_tensor_vs_explicit_three_body(cpp, ref, rank, hc):
    ms = make_ms(2, ref, ref)
    ms.e3max = 6
    cms = cpp_modelspace(ms)
    cms.SetE3max(6)
    cA, cB, cC, A, B, C = _three_ops(cms, ms, hc, rank)
    cW = new_cpp_op3(cms, *rank, herm=hc)
    cpp.Commutator.comm223st(cB, cC, cW)
    cZ = new_cpp_op(cms, *rank, herm=hc)
    cpp.Commutator.comm231st(cA, cW, cZ)
    cpp.Commutator.comm232st(cA, cW, cZ)
    Z = Operator(ms, *rank, herm=hc)
    F.comm223_231(A, C, Z, inner=B)
    F.comm223_232(A, C, Z, inner=B)
    assert _rel(Z, py_from_cpp(cZ, ms, *rank, herm=hc)) < 1e-13


@pytest.mark.cpp
@pytest.mark.parametrize("rank", [(0, 0, 0), (1, 1, 0)], ids=str)
def test_cross_kernel_with_equal_operators_is_the_imsrg3f2_term(cpp, rank):
    """inner = a copy of Eta runs the general code path (both assignments) and gives the single-Omega term."""
    ms = make_ms(2, "He6", "He6")
    cms = cpp_modelspace(ms)
    _, _, A, C = random_pair(cms, ms, -1, 1, rank=rank)
    Z0, Z1 = Operator(ms, *rank), Operator(ms, *rank)
    for Z, inner in ((Z0, None), (Z1, A.copy())):
        F.comm223_231(A, C, Z, inner=inner)
        F.comm223_232(A, C, Z, inner=inner)
    assert _rel(Z1, Z0) < 1e-13


@pytest.fixture
def factorized_on():
    old = (bch.use_factorized_correction, bch.use_factorized_correction_bch_product, bch.use_cross_terms,
           bch.cross_term_threshold, bch.bch_transform_threshold)
    bch.set_use_factorized_correction(True)
    yield
    (bch.use_factorized_correction, bch.use_factorized_correction_bch_product, bch.use_cross_terms,
     bch.cross_term_threshold, bch.bch_transform_threshold) = old


@pytest.mark.cpp
@pytest.mark.parametrize("ref,rank", [("He6", (0, 0, 0)), ("He6", (1, 1, 0)),
                                      pytest.param("O16", (2, 0, 0), marks=pytest.mark.slow),
                                      pytest.param("He6", (0, 0, 1), marks=pytest.mark.slow)], ids=str)
def test_equal_split_identity(cpp, factorized_on, ref, rank):
    ms = make_ms(2, ref, ref)
    cms = cpp_modelspace(ms)
    _, _, Om, X = random_pair(cms, ms, -1, 1, rank=rank)
    Om *= 0.4 / Om.norm()
    X *= 1.0 / X.norm()
    bch.bch_transform_threshold = 1e-15
    single = bch.bch_transform(X, Om)
    assert _diff(single, bch.bch_transform(X, Om, want_F=True)[0]) == 0.0
    bch.set_use_factorized_correction(False)
    correction = _diff(single, bch.bch_transform(X, Om))
    bch.set_use_factorized_correction(True)
    assert correction > 1e-6
    for k in (2, 3):
        for cross in (True, False):
            out, pairs = X, []
            for _ in range(k):
                piece = Om * (1.0 / k)
                out, Fk = bch.bch_transform(out, piece, carried=pairs if cross else None, want_F=True)
                pairs.append((piece, Fk))
            if cross:
                assert _diff(out, single) < 1e-9 * correction          # rounding (~1e-17 here)
            else:            # the cross terms are (k - 1)/k of the leading 3f2 correction
                assert _diff(out, single) > 0.3 * correction


@pytest.mark.cpp
def test_cross_term_threshold(cpp, factorized_on):
    ms = make_ms(2, "He6", "He6")
    cms = cpp_modelspace(ms)
    _, _, Om, X = random_pair(cms, ms, -1, 1)
    Om *= 0.2 / Om.norm()
    out1, F1 = bch.bch_transform(X, Om, want_F=True)
    plain = bch.bch_transform(out1, Om)
    counts = dict(bch.cross_term_counts)
    with_cross = bch.bch_transform(out1, Om, carried=[(Om, F1)])
    assert bch.cross_term_counts["computed"] == counts["computed"] + 1
    bch.set_use_cross_terms(True, 1e30)
    skipped = bch.bch_transform(out1, Om, carried=[(Om, F1)])
    assert bch.cross_term_counts["skipped"] == counts["skipped"] + 1
    assert _diff(skipped, plain) == 0.0 and _diff(with_cross, plain) > 0.0


def _flow(lib, me2j, ref, valence, cross, scratch=""):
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
    s.SetOmegaNormMax(0.05)
    s.SetDsmax(0.5)
    s.SetEtaCriterion(1e-6)
    s.solver.scratch = scratch
    FD = lib.Commutator.FactorizedDoubleCommutator
    lib.BCH.SetUseFactorizedCorrection(True)
    lib.BCH.SetUseSplitOmegaCrossTerms(cross)
    FD.SetUse_1b_Intermediates(True)
    FD.SetUse_2b_Intermediates(False)
    try:
        s.SetGenerator("white")
        s.SetSmax(4)
        s.Solve()
        if valence != ref:
            s.SetGenerator("shell-model-atan")
            s.SetSmax(8)
            s.Solve()
        return s, HNO
    finally:
        FD.SetUse_2b_Intermediates(True)


@pytest.mark.parametrize("ref,valence,scratch", [("O16", "O16", False),
                                                 pytest.param("O18", "sd-shell", True, marks=pytest.mark.slow)])
def test_split_flow_h_equals_transform_of_h0(me2j_emax2, factorized_on, tmp_path, ref, valence, scratch):
    import pyimsrg.compat as lib
    s, HNO = _flow(lib, me2j_emax2, ref, valence, True, str(tmp_path) if scratch else "")
    try:
        assert len(s.solver.cross_pairs) + 1 == len(s.solver.omegas) + s.solver.n_omega_written >= 4
        FD = lib.Commutator.FactorizedDoubleCommutator
        FD.SetUse_2b_Intermediates(False)           # the intermediates of the flow
        try:
            Hs, HT = s.GetH_s(), s.Transform(HNO)
        finally:
            FD.SetUse_2b_Intermediates(True)
        assert abs(Hs.ZeroBody - HT.ZeroBody) < 1e-10
        assert _diff(Hs.op, HT.op) < 1e-10
        # without the cross terms the flow gives another H(s)
        s2, _ = _flow(lib, me2j_emax2, ref, valence, False, str(tmp_path) if scratch else "")
        assert abs(s2.GetH_s().ZeroBody - Hs.ZeroBody) > 1e-4
        s2.solver.cleanup_scratch()
    finally:
        s.solver.cleanup_scratch()
        lib.BCH.SetUseSplitOmegaCrossTerms(False)


def test_pv_solver_rejects_cross_terms(factorized_on):
    from pyimsrg.solver.pv import IMSRGSolverPV
    ms = make_ms(2, "O16", "O16")
    H = Operator(ms)
    V = Operator(ms, 0, 0, 1, 2)
    bch.set_use_cross_terms(True)
    with pytest.raises(NotImplementedError):
        IMSRGSolverPV(H, V).solve()
