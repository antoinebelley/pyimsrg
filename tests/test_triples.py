"""Perturbative triples of IMSRG(3f2) vs imsrg++ (comm223ss with perturbative_triples, CalculatePerturbativeTriples)."""
import re
import subprocess

import numpy as np
import pytest

from pyimsrg.solver.triples import perturbative_triples, three_body_states

from .helpers import make_ms, new_cpp_op, random_pair
from .reference.cpp_bridge import cpp_modelspace


def _energies(ms):
    """Well separated one-body energies (holes below particles), as the denominators of the test."""
    return (2 * ms.n + ms.l) * 10.0 - 30.0 * ms.occ + 0.37 * np.arange(ms.norbits)


@pytest.mark.cpp
@pytest.mark.parametrize("space", [(2, "O16", "O16"), (2, "He6", "He6"), (2, "N14", "p-shell"),
                                   pytest.param((3, "O18", "sd-shell"), marks=pytest.mark.slow)],
                         ids=lambda s: f"e{s[0]}-{s[1]}-{s[2]}")
def test_triples_energy_vs_cpp(cpp, space):
    """E_T of comm223ss(X, Y, Z) in perturbative-triples mode, random X, Y (fractional occupations included)."""
    ms = make_ms(*space)
    cms = cpp_modelspace(ms)
    cms.SetE3max(3 * ms.emax)
    cX, cY, X, Y = random_pair(cms, ms, -1, 1)
    e1 = _energies(ms)
    cZ = new_cpp_op(cms, herm=1)
    for i in range(ms.norbits):
        cZ.SetOneBodyME(i, i, float(e1[i]))
    cpp.Commutator.SetPerturbativeTriples(True)
    try:
        cpp.Commutator.comm223ss(cX, cY, cZ)
    finally:
        cpp.Commutator.SetPerturbativeTriples(False)
    E = perturbative_triples(X, Y, e1)
    assert abs(cZ.ZeroBody) > 1.0
    assert E == pytest.approx(cZ.ZeroBody, rel=1e-12)


def test_three_body_states_conventions():
    """p <= q <= r, even Jpq for p == q, no j=1/2 triplets of one orbit, the stretched exclusions of imsrg++."""
    ms = make_ms(2, "O16", "O16")
    states = three_body_states(ms, 6, 2)
    assert states
    for (twoJ, par, tz), (P, Q, R, Jpq) in states.items():
        assert np.all((P <= Q) & (Q <= R))
        assert not np.any((P == Q) & (Jpq % 2 == 1))
        assert not np.any((P == Q) & (Q == R) & (ms.j2[P] == 1))
        assert np.all((ms.l[P] + ms.l[Q] + ms.l[R]) % 2 == par)
        assert np.all(ms.tz2[P] + ms.tz2[Q] + ms.tz2[R] == tz)
        assert np.all(np.abs(2 * Jpq - ms.j2[R]) <= twoJ) and np.all(twoJ <= 2 * Jpq + ms.j2[R])
        stretched = twoJ == ms.j2[P] + ms.j2[Q] + ms.j2[R]
        assert not np.any(stretched & ((P == Q) | (Q == R) | (P == R)))
    e = 2 * ms.n + ms.l
    assert all(np.all(e[P] + e[Q] + e[R] <= 6) for P, Q, R, _ in states.values())
    fewer = three_body_states(ms, 3, 2)
    assert sum(len(v[0]) for v in fewer.values()) < sum(len(v[0]) for v in states.values())


@pytest.mark.cpp
def test_triples_after_imsrg3f2_flow_vs_cpp(cpp, me2j_emax2):
    """IMSRGSolver.CalculatePerturbativeTriples after the IMSRG(3f2) flow (hunter-gatherer, factorized BCH)."""
    import pyimsrg.compat as compat
    from .test_factorized import imsrg3f2_flow
    E_cpp, n_cpp = imsrg3f2_flow(cpp, me2j_emax2, "O16", "O16", True, triples=True)
    E_py, n_py = imsrg3f2_flow(compat, me2j_emax2, "O16", "O16", True, triples=True)
    assert abs(n_cpp[-1]) > 1e-4                       # the triples are not empty
    assert n_py[-1] == pytest.approx(n_cpp[-1], rel=1e-9, abs=1e-12)


@pytest.mark.slow
def test_perturbative_triples_cli_matches_imsrgpp(imsrgpp, me2j_emax2, tmp_path, device):
    """perturbative_triples=true on the command line: the same correction as imsrg++."""
    from pyimsrg.driver import run
    from pyimsrg.parameters import Parameters
    args = [f"2bme={me2j_emax2}", "emax=2", "file2e1max=2", "file2e2max=4", "file2lmax=2", "hw=20", "method=magnus",
            "smax=50", "A=16", "reference=O16", "valence_space=O16", "perturbative_triples=true"]
    for d in ("cpp", "py"):
        (tmp_path / d / "output").mkdir(parents=True)
    r = subprocess.run([imsrgpp] + args, cwd=tmp_path / "cpp", capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"Perturbative triples:\s+(\S+)", r.stdout)
    assert m, r.stdout[-2000:]
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path / "py")
    try:
        res = run(Parameters(args + [f"device={device}", "verbose=false"]))
    finally:
        os.chdir(cwd)
    assert res["E_triples"] == pytest.approx(float(m.group(1)), abs=1e-7)
