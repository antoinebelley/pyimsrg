"""VS-MBPT: the perturbative Magnus expansion of the VS-MBPT.py script (solver/mbpt.py and pyimsrg.compat)."""
import numpy as np
import pytest
import torch

import pyimsrg.compat as compat
from pyimsrg.commutator import commutator
from pyimsrg.commutator import scalar as scalar_terms
from pyimsrg.normal_ordering import do_normal_ordering, do_normal_ordering_core, renormal_order_core, undo_normal_ordering
from pyimsrg.solver.generator import Generator
from pyimsrg.solver.mbpt import VSMBPT

from .test_compat import snt_numbers


def vs_mbpt_script(lib, me2j, ref, outdir, ops=("Rp2",)):
    """The calls of VS-MBPT.py (approx = imsrg2), term by term, in an emax 2 space with the 0hw-shell valence space."""
    ms = lib.ModelSpace(2, ref, "0hw-shell")
    ms.SetHbarOmega(20)
    ms.SetE3max(6)
    rw = lib.ReadWrite()
    H = lib.Operator(ms, 0, 0, 0, 2)
    rw.ReadBareTBME_Darmstadt(me2j, H, 2, 4, 2)
    H += lib.OperatorFromString(ms, "Trel")
    hf = lib.HartreeFock(H)
    hf.UnFreezeOccupations()
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2)
    gen = lib.Generator()
    gen.SetType("shell-model")
    gen.SetDenominatorPartitioning("Moller-Plesset")
    H0, V1 = lib.Operator(HNO), lib.Operator(HNO)
    H0.EraseTwoBody()
    V1.EraseOneBody()
    V1.ZeroBody = 0
    C = lib.Commutator.Commutator

    def omega(Hn):
        Om = 0 * H0
        Om.SetAntiHermitian()
        gen.UpdateGeneral(Hn, H0, Om)
        return Om

    Om1 = omega(V1)
    O1H0 = C(Om1, H0)
    O1V1 = C(Om1, V1)
    O1O1H0 = C(Om1, O1H0)
    H2 = O1V1 + 1. / 2 * O1O1H0
    Om2 = omega(H2)
    O2H0 = C(Om2, H0)
    H2 += O2H0
    O2V1, O1O1V1, O1O2H0, O2O1H0, O1O1O1H0 = C(Om2, V1), C(Om1, O1V1), C(Om1, O2H0), C(Om2, O1H0), C(Om1, O1O1H0)
    H3 = O2V1 + 1. / 2 * (O1O1V1 + O1O2H0 + O2O1H0) + 1. / 6 * O1O1O1H0
    Om3 = omega(H3)
    O3H0 = C(Om3, H0)
    H3 += O3H0
    O3V1, O1O2V1, O2O1V1, O3O1H0, O1O3H0 = C(Om3, V1), C(Om1, O2V1), C(Om2, O1V1), C(Om3, O1H0), C(Om1, O3H0)
    O2O2H0, O1O1O1V1, O2O1O1H0 = C(Om2, O2H0), C(Om1, O1O1V1), C(Om2, O1O1H0)
    O1O2O1H0, O1O1O2H0, O1O1O1O1H0 = C(Om1, O2O1H0), C(Om1, O1O2H0), C(Om1, O1O1O1H0)
    H4 = (O3V1 + 1. / 2 * (O1O2V1 + O2O1V1 + O3O1H0 + O1O3H0 + O2O2H0)
          + 1. / 6 * (O1O1O1V1 + O2O1O1H0 + O1O2O1H0 + O1O1O2H0) + 1. / 24 * O1O1O1O1H0)
    Om4 = omega(H4)
    H4 += C(Om4, H0)
    out = {"Hs": [HNO, HNO + H2, HNO + H2 + H3, HNO + H2 + H3 + H4], "HNO": HNO, "hf": hf, "ms": ms}
    for n, Hn in enumerate(out["Hs"], start=1):
        Hn.SetParticleRank(2)
        rw.WriteTokyo(Hn.ReNormalOrderCore(), f"{outdir}/PT{n}.snt", "")
    for op in ops:
        X0 = hf.TransformToHFBasis(lib.OperatorFromString(ms, op)).DoNormalOrdering()
        O1X0 = C(Om1, X0)
        O2X0, O1O1X0 = C(Om2, X0), C(Om1, O1X0)
        O3X0, O2O1X0, O1O2X0, O1O1O1X0 = C(Om3, X0), C(Om2, O1X0), C(Om1, O2X0), C(Om1, O1O1X0)
        O4X0, O3O1X0, O1O3X0, O2O2X0 = C(Om4, X0), C(Om3, O1X0), C(Om1, O3X0), C(Om2, O2X0)
        O2O1O1X0, O1O2O1X0, O1O1O2X0, O1O1O1O1X0 = C(Om2, O1O1X0), C(Om1, O2O1X0), C(Om1, O1O2X0), C(Om1, O1O1O1X0)
        Xs = [X0, X0 + O1X0]
        Xs.append(Xs[-1] + O2X0 + 1. / 2 * O1O1X0)
        Xs.append(Xs[-1] + O3X0 + 1. / 2 * (O2O1X0 + O1O2X0) + 1. / 6 * O1O1O1X0)
        Xs.append(Xs[-1] + O4X0 + 1. / 2 * (O3O1X0 + O1O3X0 + O2O2X0)
                  + 1. / 6 * (O2O1O1X0 + O1O2O1X0 + O1O1O2X0) + 1. / 24 * O1O1O1O1X0)
        out[op] = Xs
        if X0.GetJRank() == 0 and X0.GetTRank() == 0 and X0.GetParity() == 0:
            for n, Xn in enumerate(Xs):
                rw.WriteTokyo(Xn.ReNormalOrderCore(), f"{outdir}/PT{n}_{op}.snt", "op")
    return out


def max_diff(A, B):
    """Largest difference of the zero-, one- and two-body parts of two pyimsrg operators."""
    return max(abs(A.zero - B.zero), float(torch.max(torch.abs(A.one - B.one))),
               float(torch.max(torch.abs(A.two.data - B.two.data))))


@pytest.mark.cpp
@pytest.mark.parametrize("ref", ["O22", "C14"])
def test_vs_mbpt_script_matches_pyimsrg(cpp, me2j_emax2, tmp_path, ref):
    """VS-MBPT.py through 4th order (H and Rp2): imsrg++ bindings and pyimsrg.compat give the same .snt files."""
    for d in ("cpp", "py"):
        (tmp_path / d).mkdir()
        vs_mbpt_script(cpp if d == "cpp" else compat, me2j_emax2, ref, tmp_path / d)
    for name in [f"PT{n}" for n in range(1, 5)] + [f"PT{n}_Rp2" for n in range(5)]:
        a, b = snt_numbers(tmp_path / "cpp" / f"{name}.snt"), snt_numbers(tmp_path / "py" / f"{name}.snt")
        assert len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-9), name


@pytest.mark.parametrize("ref", ["O22", "C14"])
def test_native_vs_mbpt_equals_script(me2j_emax2, tmp_path, ref):
    """VSMBPT sums the commutators with the same Omega before evaluating them: same H and operators as the script."""
    lit = vs_mbpt_script(compat, me2j_emax2, ref, tmp_path, ops=("Rp2", "E2", "Fermi"))
    mbpt = VSMBPT(lit["HNO"].op, order=4, generator="shell-model", partitioning="Moller-Plesset")
    mbpt.solve()
    Hs = mbpt.hamiltonians()
    assert len(Hs) == 4
    for a, b in zip(Hs, mbpt.iter_hamiltonians()):
        assert max_diff(a, b) == 0.0
    scale = float(torch.max(torch.abs(lit["HNO"].op.two.data)))
    for Hn, ref_n in zip(Hs, lit["Hs"]):
        assert max_diff(Hn, ref_n.op) < 1e-12 * scale
    assert abs(Hs[3].zero - Hs[0].zero) > 1e-3          # the corrections are not empty
    for op in ("Rp2", "E2", "Fermi"):
        X0 = lit[op][0].op
        Xs = mbpt.transform(X0)
        assert len(Xs) == 5
        for Xn, ref_n in zip(Xs, lit[op]):
            assert Xn.reduced == ref_n.op.reduced and (Xn.rank_J, Xn.rank_T) == (ref_n.op.rank_J, ref_n.op.rank_T)
            assert max_diff(Xn, ref_n.op) < 1e-12 * max(1.0, float(torch.max(torch.abs(X0.two.data)))), op


def test_vs_mbpt_lower_orders(me2j_emax2, tmp_path):
    """Order n gives the first n Hamiltonians of order 4, and n Omegas."""
    lit = vs_mbpt_script(compat, me2j_emax2, "O22", tmp_path, ops=())
    full = VSMBPT(lit["HNO"].op, order=4)
    full.solve()
    H4 = full.hamiltonians()
    X = lit["HNO"].op.copy()
    X4 = full.transform(X)
    for order in (1, 2, 3):
        mbpt = VSMBPT(lit["HNO"].op, order=order)
        mbpt.solve()
        Hs, Xs = mbpt.hamiltonians(), mbpt.transform(X)
        assert len(Hs) == order and len(mbpt.omegas) == order and len(Xs) == order + 1
        for a, b in zip(Hs + Xs, H4[:order] + X4[:order + 1]):
            assert max_diff(a, b) < 1e-12
    released = list(full.iter_hamiltonians(release=True))
    assert not full.corrections and all(max_diff(a, b) == 0.0 for a, b in zip(released, H4))
    with pytest.raises(ValueError):
        VSMBPT(lit["HNO"].op, order=5)


def test_renormal_order_core(me2j_emax2):
    """ReNormalOrderCore = DoNormalOrderingCore(UndoNormalOrdering()) when the core orbits are filled."""
    ms = compat.ModelSpace(2, "O22", "0hw-shell")
    assert set(ms.core) < set(ms.holes)
    H = compat.Operator(ms)
    compat.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, H, 2, 4, 2)
    H += compat.Trel_Op(ms)
    hf = compat.HartreeFock(H)
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2).op
    a, b = renormal_order_core(HNO), do_normal_ordering_core(undo_normal_ordering(HNO))
    assert max_diff(a, b) < 1e-12 and abs(a.zero - HNO.zero) > 1.0
    E2 = do_normal_ordering(hf.TransformToHFBasis(compat.OperatorFromString(ms, "E2")).op)
    assert max_diff(renormal_order_core(E2), do_normal_ordering_core(undo_normal_ordering(E2))) < 1e-12


def test_update_general_denominators(me2j_emax2):
    """UpdateGeneral(H, H_denom): numerators of H, denominators of H_denom (update(H, eta, H) is update(H, eta))."""
    ms = compat.ModelSpace(2, "O22", "0hw-shell")
    H = compat.Operator(ms)
    compat.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, H, 2, 4, 2)
    H += compat.Trel_Op(ms)
    hf = compat.HartreeFock(H)
    hf.Solve()
    HNO = hf.GetNormalOrderedH(2).op
    for partitioning in ("Epstein_Nesbet", "Moller_Plesset"):
        g = Generator("shell-model-atan")
        g.set_denominator_partitioning(partitioning)
        e1, e2 = HNO.same_kind(herm=-1), HNO.same_kind(herm=-1)
        g.update(HNO, e1)
        g.update(HNO, e2, H_denom=HNO)
        assert max_diff(e1, e2) == 0.0
    # White generator with the one-body denominators of 2 H: eta is halved
    g = Generator("shell-model")
    g.set_denominator_partitioning("Moller_Plesset")
    H0 = HNO.copy()
    H0.two.data.zero_()
    e1, e2 = HNO.same_kind(herm=-1), HNO.same_kind(herm=-1)
    g.update(HNO, e1, H_denom=H0)
    g.update(HNO, e2, H_denom=2.0 * H0)
    assert e1.norm() > 0.01 and max_diff(e1, 2.0 * e2) < 1e-12


def test_commutator_with_one_body_operator(me2j_emax2, monkeypatch):
    """The two-body x two-body terms are skipped when one side has no two-body part: same commutator."""
    ms = compat.ModelSpace(2, "O22", "0hw-shell")
    H = compat.Operator(ms)
    compat.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, H, 2, 4, 2)
    H += compat.Trel_Op(ms)
    eta = H.op.same_kind(herm=-1)
    Generator("shell-model").update(H.op, eta)
    H0 = H.op.copy()
    H0.two.data.zero_()
    fast, fast_rev = commutator(eta, H0), commutator(H0, eta)
    monkeypatch.setattr(scalar_terms, "_drop_zero_two_body", lambda op: op)
    full, full_rev = commutator(eta, H0), commutator(H0, eta)
    assert max_diff(fast, full) == 0.0 and max_diff(fast_rev, full_rev) == 0.0
    assert fast.two_body_norm() > 0.01


def test_compat_vs_mbpt_names():
    """The names VS-MBPT.py uses besides those of the IMSRG flow (imsrg3f2 and the IMSRG(3) switches)."""
    from pyimsrg.commutator import imsrg3
    ms = compat.ModelSpace(2, "O22", "0hw-shell")
    ms.SetEmax3Body(2)
    assert ms.GetEmax3Body() == 2
    compat.Commutator.SetUseIMSRG3(True)
    compat.Commutator.SetUseIMSRG3N7(True)
    assert imsrg3.use_imsrg3 and all(imsrg3.term_on[t] == (t in imsrg3.N7_TERMS) for t in imsrg3.TERMS)
    compat.Commutator.SetUseIMSRG3(False)
    assert not imsrg3.use_imsrg3 and not any(imsrg3.term_on.values())
    X = compat.Operator(ms)
    compat.Commutator.SetPerturbativeTriples(False)
    compat.Commutator.comm223ss(X, X, X)              # comm223ss into the three-body part (IMSRG(3)): zero here
    assert X.op.three_body_norm() == 0.0
    W = compat.Operator(ms)
    W.ZeroBody = 1.0
    compat.Commutator.SetPerturbativeTriples(True)
    try:
        compat.Commutator.comm223ss(X, X, W)          # perturbative triples: E_T in the zero-body part
    finally:
        compat.Commutator.SetPerturbativeTriples(False)
    assert W.ZeroBody == 0.0
    Z = compat.Operator(ms)
    for f in (compat.Commutator.FactorizedDoubleCommutator.comm223_231,
              compat.Commutator.FactorizedDoubleCommutator.comm223_232):
        f(X, X, Z)                                    # the factorized commutators of imsrg3f2 are available
    assert Z.Norm() == 0.0
    prof = compat.IMSRGProfiler()
    prof.PrintAll()
    assert prof.GetCounter("N_Commutators") >= 0
    gen = compat.Generator()
    gen.SetType("shell-model")
    assert gen.GetType() == "shell-model"
