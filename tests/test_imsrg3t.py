"""IMSRG(3) commutator terms of a scalar X and a tensor Y vs imsrg++ (TensorCommutators.cc, pn three-body storage).

imsrg++ binds only six of the tensor terms, so every term is isolated in Commutator::CommutatorScalarTensor with
SetUseIMSRG3_Tensor and all the other terms switched off."""
import pytest
import torch

from pyimsrg.commutator import imsrg3 as I3
from pyimsrg.commutator import imsrg3t as I3T
from pyimsrg.commutator.tensor import commutator_scalar_tensor
from pyimsrg.operator import Operator

from .helpers import make_ms, py_from_cpp, random_pair3, three_from_cpp
from .reference.cpp_bridge import cpp_modelspace

TERMS = I3.TENSOR_TERMS
TWO_BODY_TERMS = ["comm111st", "comm121st", "comm122st", "comm222_pp_hhst", "comm221st", "comm222_phst"]
# (reference, E3max, (rank_J, rank_T, parity)): fractional occupations (He6 p3/2), a closed shell, odd parity
CASES = [("He6", 2, (1, 0, 0)),
         pytest.param(("He6", 3, (2, 0, 1)), marks=pytest.mark.slow),
         pytest.param(("O16", 3, (2, 0, 0)), marks=pytest.mark.slow)]
HERMS = [(-1, 1), (-1, -1)]
ONE_BODY_OUT = ("comm331st", "comm231st")
TWO_BODY_OUT = ("comm132st", "comm232st", "comm332_ppph_hhhpst", "comm332_pphhst")


def _case_id(c):
    return f"{c[0]}-E3max{c[1]}-L{c[2][0]}p{c[2][2]}"


@pytest.fixture(scope="module")
def operators(cpp):
    cache = {}

    def get(case, hx, hy):
        key = (case, hx, hy)
        if key not in cache:
            ref, e3, rank = case
            ms = make_ms(2, ref, ref)
            ms.e3max = e3
            cms = cpp_modelspace(ms)
            cms.SetE3max(e3)
            cache[key] = (ms, cms) + random_pair3(cms, ms, hx, hy, rank=rank)
        return cache[key]
    return get


def _cpp_scalar_tensor(cpp, cX, cY, terms):
    """Commutator::CommutatorScalarTensor with only ``terms`` on (switches restored afterwards)."""
    C = cpp.Commutator
    C.SetUseIMSRG3_Tensor(True)
    for t in TWO_BODY_TERMS + TERMS:
        C.TurnOffTerm(t)
    for t in terms:
        C.TurnOnTerm(t)
    try:
        return C.CommutatorScalarTensor(cX, cY)
    finally:
        for t in TWO_BODY_TERMS:
            C.TurnOnTerm(t)
        C.SetUseIMSRG3_Tensor(False)


def _compare(Z, cZ, ms, rank, hz):
    ref = py_from_cpp(cZ, ms, *rank, herm=hz)
    if cZ.ThreeBodyNorm() > 0:
        three_from_cpp(cZ, ref)
    out = {}
    for name, a, b in (("1b", Z.one, ref.one), ("2b", Z.two.data, ref.two.data)):
        out[name] = (float(torch.max(torch.abs(a - b))), float(torch.max(torch.abs(b))))
    a = Z.three.data if Z.three is not None else None
    b = ref.three.data if ref.three is not None else None
    if a is None and b is None:
        out["3b"] = (0.0, 0.0)
    else:
        a = a if a is not None else torch.zeros_like(b)
        b = b if b is not None else torch.zeros_like(a)
        out["3b"] = (float(torch.max(torch.abs(a - b))), float(torch.max(torch.abs(b))))
    return out


@pytest.mark.cpp
@pytest.mark.parametrize("case", CASES, ids=_case_id)
@pytest.mark.parametrize("herms", HERMS, ids=lambda h: f"hx{h[0]}hy{h[1]}")
@pytest.mark.parametrize("term", TERMS)
def test_imsrg3_tensor_term_vs_cpp(cpp, operators, monkeypatch, case, herms, term):
    monkeypatch.setattr(I3T, "cpp_compat_233pp", True)          # imsrg++'s Triangle(twoj1, 2 Lambda, twoj1)
    ms, cms, cX, cY, X, Y = operators(case, *herms)
    rank = case[2]
    hz = -herms[0] * herms[1]
    cZ = _cpp_scalar_tensor(cpp, cX, cY, [term])
    Z = Operator(ms, *rank, herm=hz, reduced=True)
    getattr(I3T, term)(X, Y, Z)
    I3T.symmetrize_like_cpp(Z)
    d = _compare(Z, cZ, ms, rank, hz)
    # comm333_pph_hhpst with Lambda > 0 and E3max >= 3 differs from imsrg++ by 1e-8 - 2e-6 relative, scattered over
    # many elements (Lambda = 0 agrees to 1e-13 with imsrg++ and with comm333_pph_hhpss); imsrg++ skips products of
    # 6j symbols below 1e-9 in this term, the likely cause
    tol = 1e-5 if (term == "comm333_pph_hhpst" and rank[0] > 0 and case[1] >= 3) else 1e-12
    for name, (diff, big) in d.items():
        assert diff <= tol * max(big, 1.0), (name, diff, big)
    # the term is not trivially zero (comm331st vanishes for an anti-hermitian Z, like comm331ss; for O16 the
    # one-body outputs vanish at E3max 3 and comm332_pphhst for E3max < 6, where no pp-hh pair fits)
    out = "1b" if term in ONE_BODY_OUT else "2b" if term in TWO_BODY_OUT else "3b"
    trivial = ((term == "comm331st" and hz == -1) or (term == "comm332_pphhst" and case[0] == "O16")
               or (out == "1b" and case[0] == "O16"))
    if not trivial:
        assert d[out][1] > 1e-3


@pytest.mark.cpp
@pytest.mark.parametrize("n7", [True, pytest.param(False, marks=pytest.mark.slow)], ids=["n7", "full"])
def test_commutator_scalar_tensor_imsrg3_vs_cpp(cpp, operators, monkeypatch, n7):
    """The whole CommutatorScalarTensor with SetUseIMSRG3N7_Tensor / SetUseIMSRG3_Tensor."""
    monkeypatch.setattr(I3T, "cpp_compat_233pp", True)
    case = ("He6", 2, (1, 0, 0))
    ms, cms, cX, cY, X, Y = operators(case, -1, 1)
    C = cpp.Commutator
    (C.SetUseIMSRG3N7_Tensor if n7 else C.SetUseIMSRG3_Tensor)(True)
    try:
        cZ = C.CommutatorScalarTensor(cX, cY)
    finally:
        C.SetUseIMSRG3_Tensor(False)
    (I3.set_use_imsrg3_n7_tensor if n7 else I3.set_use_imsrg3_tensor)(True)
    Z = commutator_scalar_tensor(X, Y)
    for name, (diff, big) in _compare(Z, cZ, ms, case[2], 1).items():
        assert diff <= 1e-11 * max(big, 1.0), (name, diff, big)


def test_imsrg3_tensor_switches():
    I3.set_use_imsrg3_n7_tensor(True)
    assert I3.use_imsrg3 and all(I3.term_on[t] == (t in I3.N7_TENSOR_TERMS) for t in TERMS)
    I3.set_use_imsrg3_tensor(True)
    assert all(I3.term_on[t] for t in TERMS)
    assert not any(I3.term_on[t] for t in I3.TERMS)          # the scalar terms are untouched
    I3.set_use_imsrg3_tensor(False)
    assert not I3.tensor_terms_on()


def test_ninej_array():
    """The vectorized 9j of the tensor terms against the recursive ninej2 on valid arguments."""
    import numpy as np
    from pyimsrg.angmom.wigner import ninej2
    rng = np.random.default_rng(3)
    args = []
    while len(args) < 2000:
        a, b, d, e = (int(x) for x in rng.integers(0, 9, 4))
        c = int(rng.integers(abs(a - b), a + b + 1))
        f = int(rng.integers(abs(d - e), d + e + 1))
        g = int(rng.integers(abs(a - d), a + d + 1))
        h = int(rng.integers(abs(b - e), b + e + 1))
        i = int(rng.integers(abs(c - f), c + f + 1))
        args.append((a, b, c, d, e, f, g, h, i))
    A = np.array(args).T
    ref = np.array([ninej2(*t) for t in args])
    assert np.count_nonzero(np.abs(ref) > 1e-10) > 50
    assert np.max(np.abs(I3T._ninej_array(*A) - ref)) < 1e-13


@pytest.mark.cpp
@pytest.mark.slow
def test_bch_transform_tensor_imsrg3_vs_cpp(cpp, monkeypatch):
    """BCH_Transform of a tensor with three-body parts (SetUseIMSRG3N7_Tensor): the nested commutators keep their
    three-body parts (BCH gives the output particle rank 3, as imsrg++)."""
    from pyimsrg.solver import bch
    monkeypatch.setattr(I3T, "cpp_compat_233pp", True)
    ms = make_ms(2, "He6", "He6")
    ms.e3max = 2
    cms = cpp_modelspace(ms)
    cms.SetE3max(2)
    cOm, cO, Om, O = random_pair3(cms, ms, -1, 1, rank=(1, 0, 0))
    s = 0.02 / Om.norm()
    cOm *= s
    Om *= s
    C = cpp.Commutator
    C.SetUseIMSRG3N7_Tensor(True)
    try:
        cZ = cpp.BCH.BCH_Transform(cO, cOm)
    finally:
        C.SetUseIMSRG3_Tensor(False)
    I3.set_use_imsrg3_n7_tensor(True)
    Z = bch.bch_transform(O, Om)
    d = _compare(Z, cZ, ms, (1, 0, 0), 1)
    for name, (diff, big) in d.items():
        assert diff <= 1e-10 * max(big, 1.0), (name, diff, big)
    assert d["3b"][1] > 1e-3
