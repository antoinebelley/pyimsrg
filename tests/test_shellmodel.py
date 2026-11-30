"""M-scheme shell model (pyimsrg.shellmodel) against KSHELL.

References (tests/data/shellmodel/kshell_refs.jsonl): KSHELL (tol = 1e-12) for the diagonalization, transit.exe
for the transition densities and kshell_toolkit.calc_op_exp_vals of mylib_python for the matrix elements, on
the p-shell and sd-shell interactions and operators written by pyimsrg (emax 2, the test me2j).  Each row is
(J, P, n, E of the bra, J, P, n, E of the ket, zero, one, two).  The phases of the eigenvectors are arbitrary:
the one- and two-body parts are compared up to a common sign.
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from pyimsrg.shellmodel import ShellModel, Snt, parse_states
from pyimsrg.shellmodel.toolkit import calc_op_exp_vals, main

DATA = os.path.join(os.path.dirname(__file__), "data", "shellmodel")
SNT = {"p": os.path.join(DATA, "magnus_He4_p-shell_hw2e+01_e2_A6"),
       "s": os.path.join(DATA, "magnus_O16_sd-shell_hw2e+01_e2_A20"),
       # psd shell (He4 core), a short flow (smax 1): cross-shell, for the hw truncation
       "psd": os.path.join(DATA, "magnus_He4_psd-shell_hw2e+01_e2_A8")}


def _refs():
    with open(os.path.join(DATA, "kshell_refs.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    cases = {}
    for r in rows:
        cases.setdefault(tuple(r["case"]), []).append(r["row"])
    return cases


REFS = _refs()
SLOW = {("s", "M0nu_F_7.72_none", "Ne24", "Mg24", "0+2", "0+1", 0, 2)}


@pytest.fixture(scope="module")
def models(pytestconfig):
    cache = {}
    dev = pytestconfig.getoption("--device")

    def get(space, hw=None, ph=None):
        key = (space, hw, ph)
        if key not in cache:
            cache[key] = ShellModel(SNT[space] + ".snt", device=dev, hw_truncation=hw, ph_truncation=ph)
        return cache[key]
    return get


def _state_key(J, P, n):
    return f"{J}{P}{n}"


@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c for c in REFS],
                         ids=lambda c: "-".join(str(x) for x in c))
def test_matrix_elements_vs_kshell(models, case):
    """Energies and matrix elements; the psd cases with KSHELL's hw and particle-hole truncations."""
    space, op_name, nucl, dau, bra, ket, rJ, rZ = case[:8]
    rP = case[8] if len(case) > 8 else 1
    hw = int(case[9]) if len(case) > 9 and case[9] != "" else None
    ph = case[10] if len(case) > 10 and case[10] != "" else None
    sm = models(space, hw, ph)
    fn_op = SNT[space] + ".snt" if op_name == "H" else SNT[space] + op_name + "_2b.snt"
    rows = calc_op_exp_vals(None, nucl, [(bra, ket)], fn_op=fn_op, op_rankJ=rJ, op_rankZ=rZ, op_rankP=rP,
                            Nucl_daughter=dau, shell_model=sm)
    mine = {(_state_key(*r[0:3]), _state_key(*r[4:7])): r for r in rows}
    for ref in REFS[case]:
        key = (_state_key(*ref[0:3]), _state_key(*ref[4:7]))
        assert key in mine, key
        r = mine[key]
        assert r[3] == pytest.approx(ref[3], abs=2e-6) and r[7] == pytest.approx(ref[7], abs=2e-6)
        assert r[8] == pytest.approx(ref[8], abs=1e-12)
        s = 1.0 if r[9] * ref[9] + r[10] * ref[10] >= 0 else -1.0       # eigenvector phases
        scale = max(abs(ref[9]), abs(ref[10]))
        assert r[9] == pytest.approx(s * ref[9], abs=2e-5 * scale + 1e-7)
        assert r[10] == pytest.approx(s * ref[10], abs=2e-5 * scale + 1e-7)


def test_hamiltonian_is_the_dense_matrix_and_J2_is_integer(models):
    """H applied to unit vectors gives a symmetric matrix whose spectrum contains the Lanczos energies; <J^2>
    of its eigenvectors is J(J+1)."""
    sm = models("p")
    Zv, Nv = sm.valence("Li6")
    b = sm.basis(Zv, Nv, 0, 0)
    eye = torch.eye(b.dim, dtype=torch.float64, device=sm.device)
    H = torch.stack([sm.apply_H(b, eye[i]) for i in range(b.dim)], 1)
    assert float((H - H.T).abs().max()) < 1e-12
    w, V = torch.linalg.eigh(H)
    w = w.cpu()
    for k in range(b.dim):
        jj = sm.J2_expectation(b, V[:, k].contiguous())
        J = (math.sqrt(1 + 4 * jj) - 1) / 2
        assert abs(J - round(J)) < 1e-8
    st = sm.solve("Li6", "1+2,3+1")
    for s in st:
        assert np.min(np.abs(w.numpy() - s.eigenvalue)) < 1e-8


def test_lanczos_vectors_on_another_device(models):
    """store_device (the host for the largest dimensions on a GPU) gives the same states."""
    sm = ShellModel(SNT["s"] + ".snt", device=models("s").device, store_device="cpu")
    ref = models("s").solve("Ne20", "0+3")
    st = sm.solve("Ne20", "0+3")
    for a, b in zip(st, ref):
        assert a.E == pytest.approx(b.E, abs=1e-8)


def test_states_without_J(models):
    """'+4' (lowest states of a parity at M = Mmin): the J come from <J^2>."""
    sm = models("s")
    st = sm.solve("Ne21", "+4")
    proj = {s.label: s.E for s in sm.solve("Ne21", "3/2+1,5/2+1,1/2+1,7/2+1,9/2+1")}
    for s in st:
        assert s.E == pytest.approx(proj[s.label], abs=1e-6)


def test_truncated_dimensions(models):
    """hw truncation: the windows are relative to the lowest configuration of each nucleus; particle-hole: the
    total occupation of the listed orbits; both together."""
    full = models("psd").basis(*models("psd").valence("Be8"), 0, 0).dim
    d = {}
    for hw, ph in ((0, None), (2, None), (4, None), (None, "3_8_0_2"), (2, "3_8_0_2"), (None, "5_10_0_0"),
                   (2, "5_10_0_0")):
        sm = models("psd", hw, ph)
        Zv, Nv = sm.valence("Be8")
        d[(hw, ph)] = sm.basis(Zv, Nv, 0, 0).dim
    assert d[(0, None)] < d[(2, None)] < d[(4, None)] == full       # 4 hw: everything for 4 particles
    assert d[(None, "3_8_0_2")] < full
    assert d[(2, "3_8_0_2")] == d[(2, None)]          # at most 2 particles in the sd shell with 2 hw
    assert d[(2, "5_10_0_0")] < min(d[(2, None)], d[(None, "5_10_0_0")])     # and no 1s1/2


def test_hw_and_ph_truncation_together_vs_kshell(models):
    """Both truncations (KSHELL's truncation scheme 3, run with kshell_ui.py directly, beta_cm = 0,
    tol = 1e-12): Be8, 2 hw and the 1s1/2 orbits empty, M-scheme dimension 821."""
    sm = models("psd", 2, "5_10_0_0")
    st = sm.solve("Be8", "0+2")
    assert st[0].basis.dim == 821
    assert [s.eigenvalue for s in st] == pytest.approx([-26.34768555, -15.79394184], abs=2e-8)


def test_parse_states():
    assert parse_states("0+3,1/2-2,2.5+1,+5") == [(0, 0, 3), (1, 1, 2), (5, 0, 1), (None, 0, 5)]


def test_snt_hermitian_completion_and_mass_scaling(tmp_path):
    """One-body (b, a) gets (-1)^((jb-ja)/2), two-body pairs are ordered with -(-1)^(ja+jb-J), the hermitian
    partner gets (-1)^(Jk-Jb); KSHELL method 1 scales the TBMEs by (A/A0)^p."""
    text = """! test
 2 0 0 0
 1 0 2 5 -1
 2 0 2 3 -1
 2 0
 1 2 1.5
 2 2 -1.0
 2 1 18 -0.3
 2 1 1 1 1 3 0.25
 1 2 2 2 2 2 0.5
"""
    f = tmp_path / "t.snt"
    f.write_text(text)
    op = Snt(str(f), rank_J=1)
    assert op.one[(1, 2)] == 1.5 and op.one[(2, 1)] == pytest.approx(1.5 * (-1) ** ((3 - 5) // 2))
    # (2 1) J=1 -> (1 2) with -(-1)^(5/2+3/2-1)
    assert op.two[(1, 2, 1, 1, 1, 3)] == pytest.approx(-((-1) ** ((5 + 3) // 2 - 1)) * 0.25)
    assert op.two[(1, 1, 1, 2, 3, 1)] == pytest.approx(op.two[(1, 2, 1, 1, 1, 3)] * (-1) ** (3 - 1))
    assert op.tbme_scale(20) == pytest.approx((20 / 18) ** -0.3)


def test_command_line(tmp_path, capsys, pytestconfig):
    out = tmp_path / "me.csv"
    main([f"snt={SNT['p']}.snt", "nucleus=He6", "states=0+1", "daughter=Be6", "daughter_states=0+1",
          f"ops={SNT['p']}DGT_2b.snt:0:2", f"output={out}", f"device={pytestconfig.getoption('--device')}"])
    text = capsys.readouterr().out
    assert "He6" in text and "Be6" in text
    rows = out.read_text().splitlines()
    assert rows[0].startswith("op_file") and len(rows) == 2
    ref = REFS[("p", "DGT", "He6", "Be6", "0+2", "0+2", 0, 2)][0]
    assert abs(float(rows[1].split(",")[-1])) == pytest.approx(abs(ref[10]), rel=1e-5)
