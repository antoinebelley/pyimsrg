"""Storage pool of devices.py: the factorized double commutators (IMSRG(3f2)) with their large intermediates on a
second GPU give the same results as on one GPU.  Needs two CUDA devices (run with --device cuda)."""
import pytest
import torch

from pyimsrg import config
from pyimsrg import devices as dv
from pyimsrg.commutator import factorized as F
from pyimsrg.modelspace import ModelSpace
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.operator import Operator

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                                reason="needs two CUDA devices")


def _ops(rank):
    torch.manual_seed(1)
    ms = ModelSpace(4, "Ca48", "fp-shell")
    ms.hbar_omega = 16.0
    Eta = Operator(ms, herm=-1)
    Eta.one = 0.01 * torch.randn_like(Eta.one)
    Eta.one = Eta.one - Eta.one.T
    Eta.two.data = 0.01 * torch.randn_like(Eta.two.data)
    for ib in range(len(Eta.layout.blocks)):          # anti-hermitian diagonal blocks
        b = Eta.two.block(ib)
        b.copy_(b - b.T)
    if rank == "scalar":
        G = Operator(ms)
        G.two.data = 0.01 * torch.randn_like(G.two.data)
        for ib in range(len(G.layout.blocks)):
            b = G.two.block(ib)
            b.copy_(b + b.T)
    else:
        G = operator_from_string(ms, rank)
        G.two.data = 0.01 * torch.randn_like(G.two.data)
    return Eta, G


def _run(Eta, G):
    out = []
    for fn in (F.comm223_231, F.comm223_232):
        Z = G.same_kind()
        fn(Eta, G, Z)
        out.append(Z)
    return out


@pytest.mark.parametrize("rank", ["scalar", "GamowTeller", "E2"])
def test_factorized_on_second_gpu(rank, monkeypatch):
    if config.device.type != "cuda":
        pytest.skip("run with --device cuda")
    F.use_1b_intermediates = F.use_2b_intermediates = True
    Eta, G = _ops(rank)
    prev, prev_force = ",".join(str(d) for d in dv.storage) or "none", dv.force_storage
    dv.set_storage("none")
    monkeypatch.setattr(dv, "force_storage", False)
    ref = _run(Eta, G)
    placed = []
    zeros = dv.zeros

    def recording(n, dtype=None):
        t = zeros(n, dtype)
        placed.append(t.device)
        return t
    monkeypatch.setattr(dv, "zeros", recording)
    other = torch.device("cuda", 1 if (config.device.index or 0) == 0 else 0)
    dv.set_storage(str(other))
    monkeypatch.setattr(dv, "force_storage", True)
    try:
        got = _run(Eta, G)
    finally:
        dv.set_storage(prev)
        dv.force_storage = prev_force
    assert placed and all(d == other for d in placed)
    for a, b in zip(ref, got):
        assert a.norm() > 0
        assert (a - b).norm() <= 1e-13 * a.norm()


def _flow(H, steps=3):
    """A few Magnus steps (white generator) and the transformation of a Gamow-Teller operator."""
    from pyimsrg.solver.magnus import IMSRGSolver
    s = IMSRGSolver(H)
    s.smax = 0.3
    s.set_generator("white")
    s.solve()
    X = operator_from_string(H.ms, "GamowTeller")
    return s, s.transform(X)


def test_flow_with_parked_operators(monkeypatch):
    """IMSRG(2) Magnus flow with H(0), H(s), the Omegas and the BCH results parked on the second GPU, and the
    Pandya work arrays and index lists there too: same H(s) and transformed operator as on one GPU."""
    if config.device.type != "cuda":
        pytest.skip("run with --device cuda")
    import pyimsrg.solver.magnus as mag
    monkeypatch.setattr(mag, "log", lambda *a, **k: None)
    from pyimsrg.normal_ordering import do_normal_ordering
    from pyimsrg.observables.basic import trel_op
    ms = ModelSpace(4, "O16", "O16")
    ms.hbar_omega = 20.0
    torch.manual_seed(2)
    Hb = trel_op(ms)
    Hb.two.data = Hb.two.data + 0.5 * torch.randn_like(Hb.two.data)
    for ib in range(len(Hb.layout.blocks)):
        b = Hb.two.block(ib)
        b.copy_(0.5 * (b + b.T))
    H = do_normal_ordering(Hb)
    prev, prev_force = ",".join(str(d) for d in dv.storage) or "none", dv.force_storage
    dv.set_storage("none")
    monkeypatch.setattr(dv, "force_storage", False)
    s1, X1 = _flow(H.copy())
    other = torch.device("cuda", 1 if (config.device.index or 0) == 0 else 0)
    dv.set_storage(str(other))
    monkeypatch.setattr(dv, "force_storage", True)
    try:
        s2, X2 = _flow(H.copy())
        assert s2.H_s.device == other and s2.omegas[-1].device == other and X2.device == other
        dH = (dv.compute(s2.H_s) - s1.H_s).norm()
        dX = (dv.compute(X2) - dv.compute(X1)).norm()
    finally:
        dv.set_storage(prev)
        dv.force_storage = prev_force
    assert s1.H_s.norm() > 0 and X1.norm() > 0
    assert dH <= 1e-12 * s1.H_s.norm() and dX <= 1e-12 * X1.norm()
    assert abs(s2.H_s.zero - s1.H_s.zero) <= 1e-12 * abs(s1.H_s.zero)


def _split_flow(H):
    """Split-Omega IMSRG(3f2) flow (cross terms, 1b intermediates) and a Gamow-Teller transformation (both)."""
    from pyimsrg.solver import bch
    from pyimsrg.solver.magnus import IMSRGSolver
    s = IMSRGSolver(H)
    s.smax = 0.3
    s.omega_norm_max = 0.05
    s.set_generator("white")
    F.use_1b_intermediates, F.use_2b_intermediates = True, False
    s.solve()
    F.use_1b_intermediates = F.use_2b_intermediates = True
    X = s.transform(operator_from_string(H.ms, "GamowTeller"))
    assert len(s.cross_pairs) >= 2 and bch.cross_term_counts["computed"] > 0
    return s, X


def test_split_omega_cross_terms_off_the_compute_gpu(monkeypatch):
    """Split-Omega IMSRG(3f2): the (Omega, F) pairs, parked operators and pooled buffers on the second GPU, or the
    pairs in host memory (no room on the GPUs): same H(s) and transformed operator as on one GPU."""
    if config.device.type != "cuda":
        pytest.skip("run with --device cuda")
    import pyimsrg.solver.magnus as mag
    from pyimsrg.solver import bch
    monkeypatch.setattr(mag, "log", lambda *a, **k: None)
    from pyimsrg.normal_ordering import do_normal_ordering
    from pyimsrg.observables.basic import trel_op
    ms = ModelSpace(4, "O16", "O16")
    ms.hbar_omega = 20.0
    torch.manual_seed(3)
    Hb = trel_op(ms)
    Hb.two.data = Hb.two.data + 0.5 * torch.randn_like(Hb.two.data)
    for ib in range(len(Hb.layout.blocks)):
        b = Hb.two.block(ib)
        b.copy_(0.5 * (b + b.T))
    H = do_normal_ordering(Hb)
    prev, prev_force = ",".join(str(d) for d in dv.storage) or "none", dv.force_storage
    old = (bch.use_factorized_correction, bch.use_factorized_correction_bch_product, bch.use_cross_terms)
    bch.set_use_factorized_correction(True)
    bch.set_use_cross_terms(True, 0.0)
    try:
        dv.set_storage("none")
        monkeypatch.setattr(dv, "force_storage", False)
        s1, X1 = _split_flow(H.copy())
        other = torch.device("cuda", 1 if (config.device.index or 0) == 0 else 0)
        dv.set_storage(str(other))
        monkeypatch.setattr(dv, "force_storage", True)
        s2, X2 = _split_flow(H.copy())
        assert all(p[1].device == other for p in s2.cross_pairs)
        d2 = ((dv.compute(s2.H_s) - s1.H_s).norm(), (dv.compute(X2) - dv.compute(X1)).norm())
        dv.set_storage("none")
        monkeypatch.setattr(dv, "force_storage", False)
        monkeypatch.setattr(dv, "reserve", 1 << 60)          # no room on the compute GPU: pairs in host memory
        s3, X3 = _split_flow(H.copy())
        assert all(p[1].device.type == "cpu" for p in s3.cross_pairs)
        d3 = ((dv.compute(s3.H_s) - s1.H_s).norm(), (dv.compute(X3) - dv.compute(X1)).norm())
    finally:
        dv.set_storage(prev)
        dv.force_storage = prev_force
        bch.use_factorized_correction, bch.use_factorized_correction_bch_product, bch.use_cross_terms = old
        F.use_1b_intermediates = F.use_2b_intermediates = True
    for dH, dX in (d2, d3):
        assert dH <= 1e-12 * s1.H_s.norm() and dX <= 1e-12 * X1.norm()
