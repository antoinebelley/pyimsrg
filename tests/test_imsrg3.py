"""IMSRG(3) commutator terms with three-body operators vs imsrg++ (Commutator::commXYZss, pn three-body storage)."""
import pytest
import torch

from pyimsrg.commutator import imsrg3 as I3
from pyimsrg.operator import Operator

from .helpers import diffs, make_ms, new_cpp_op3, random_pair3, three_from_cpp
from .reference.cpp_bridge import cpp_modelspace

TERMS = ["comm330ss", "comm331ss", "comm231ss", "comm132ss", "comm232ss", "comm332_ppph_hhhpss", "comm332_pphhss",
         "comm223ss", "comm133ss", "comm233_pp_hhss", "comm233_phss", "comm333_ppp_hhhss", "comm333_pph_hhpss"]
# closed shell and fractional occupations (He6 p3/2), two E3max cuts
SPACES = [("O16", 4), ("He6", 4), pytest.param(("O16", 6), marks=pytest.mark.slow)]
HERMS = [(-1, 1), (-1, -1)]      # anti-hermitian Eta with hermitian H, or with an anti-hermitian nested commutator


@pytest.fixture(scope="module")
def operators(cpp):
    cache = {}

    def get(space, hx, hy):
        key = (space, hx, hy)
        if key not in cache:
            ref, e3 = space
            ms = make_ms(2, ref, ref)
            ms.e3max = e3
            cms = cpp_modelspace(ms)
            cms.SetE3max(e3)
            cache[key] = (ms, cms) + random_pair3(cms, ms, hx, hy)
        return cache[key]
    return get


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=lambda s: f"{s[0]}-E3max{s[1]}")
@pytest.mark.parametrize("herms", HERMS, ids=lambda h: f"hx{h[0]}hy{h[1]}")
@pytest.mark.parametrize("term", TERMS)
def test_imsrg3_term_vs_cpp(cpp, operators, space, herms, term):
    ms, cms, cX, cY, X, Y = operators(space, *herms)
    hz = -herms[0] * herms[1]
    cZ = new_cpp_op3(cms, herm=hz)
    getattr(cpp.Commutator, term)(cX, cY, cZ)
    Z = Operator(ms, herm=hz)
    getattr(I3, term)(X, Y, Z)
    scale = max(abs(cZ.ZeroBody), cZ.Norm())
    assert max(diffs(Z, cZ)) <= 1e-12 * max(scale, 1.0)
    ref = Operator(ms, herm=hz)
    three_from_cpp(cZ, ref)
    d3 = torch.abs(Z.allocate_three().data - ref.three.data)
    big = float(torch.max(torch.abs(ref.three.data))) if d3.numel() else 0.0
    assert (float(torch.max(d3)) if d3.numel() else 0.0) <= 1e-12 * max(big, 1.0)
    # the term is not trivially zero (comm330ss, comm331ss vanish for an anti-hermitian Z, and comm330ss for
    # E3max 4 in O16, where no hhh and ppp states share a channel)
    if term in ("comm330ss", "comm331ss"):
        if hz == 1 and space != ("O16", 4):
            assert scale > 1e-3
    elif term in ("comm231ss", "comm132ss", "comm232ss", "comm332_ppph_hhhpss", "comm332_pphhss"):
        assert scale > 1e-3
    else:
        assert big > 1e-3


def test_six_j_tables_symmetry():
    """The particle-hole 6j tables agree with sixj_array on a few random arguments."""
    import numpy as np
    from pyimsrg.angmom.wigner import sixj_array
    from pyimsrg.threebody import get_space
    ms = make_ms(2, "O16", "O16")
    sp = get_space(ms, 4)
    rng = np.random.default_rng(1)
    t6, tb = sp.sixj_ph, sp.sixj_big
    for _ in range(200):
        J1, J2, J3 = (int(x) for x in rng.integers(0, ms.Jmax + 1, 3))
        i1, i2 = (int(x) for x in rng.integers(0, (ms.one_body_jmax + 1) // 2, 2))
        iJ, iK = (int(x) for x in rng.integers(0, (sp.twoJ_pph - 1) // 2 + 1, 2))
        if 2 * iJ + 1 <= sp.twoJ_max:
            assert t6.t_np[t6.index(J1, J2, J3, i1, i2, iJ)] == pytest.approx(
                float(sixj_array(2 * J1, 2 * J2, 2 * J3, 2 * i1 + 1, 2 * i2 + 1, 2 * iJ + 1)), abs=1e-13)
        assert tb.t_np[tb.index(i1, iJ, J1, i2, iK, J2)] == pytest.approx(
            float(sixj_array(2 * i1 + 1, 2 * iJ + 1, 2 * J1, 2 * i2 + 1, 2 * iK + 1, 2 * J2)), abs=1e-13)


def _flow_rows(text):
    rows = []
    for line in text.splitlines():
        t = line.split()
        if len(t) >= 13 and t[0].isdigit():
            try:
                rows.append([float(x) for x in t[1:12]])
            except ValueError:
                pass
    return rows


@pytest.mark.slow
@pytest.mark.parametrize("case", [
    ["A=4", "reference=He4", "valence_space=He4", "smax=3"],                   # three-body generator ppp|ccc
    ["A=6", "reference=He4", "valence_space=p-shell", "smax=2"],               # and the shell-model one
], ids=["He4", "He6-pshell"])
def test_imsrg3_flow_cli_matches_imsrgpp(imsrgpp, me2j_emax2, tmp_path, device, case):
    """IMSRG3=true on the command line: the flow (E0, norms of H, Omega and Eta with their three-body parts)
    is that of imsrg++."""
    import io
    import os
    import subprocess
    from contextlib import redirect_stdout
    from pyimsrg import config
    from pyimsrg.driver import run
    from pyimsrg.parameters import Parameters
    args = [f"2bme={me2j_emax2}", "emax=2", "e3max=4", "file2e1max=2", "file2e2max=4", "file2lmax=2", "hw=20",
            "method=magnus", "IMSRG3=true"] + case
    for d in ("cpp", "py"):
        (tmp_path / d / "output").mkdir(parents=True)
    r = subprocess.run([imsrgpp] + args, cwd=tmp_path / "cpp", capture_output=True, text=True, timeout=3000,
                       env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert r.returncode == 0, r.stderr[-2000:]
    cwd = os.getcwd()
    os.chdir(tmp_path / "py")
    buf = io.StringIO()
    try:
        verbose = config.VERBOSE
        with redirect_stdout(buf):
            run(Parameters(args + [f"device={device}"]))
    finally:
        config.VERBOSE = verbose
        os.chdir(cwd)
    a, b = _flow_rows(buf.getvalue()), _flow_rows(r.stdout)
    assert len(a) == len(b) and len(a) > 3
    assert max(r_[6] for r_ in b) > 1e-6 or max(r_[9] for r_ in b) > 1e-6     # three-body parts in the flow
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            assert x == pytest.approx(y, rel=1e-7, abs=2e-9)
