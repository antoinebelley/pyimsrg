"""observables.registry.operator_from_string vs imsrg_util::OperatorFromString, element by element."""
import contextlib
import io

import numpy as np
import pytest

from pyimsrg.observables.registry import SIMPLE, operator_from_string

from .helpers import make_ms
from .reference.cpp_bridge import cpp_modelspace, cpp_to_numpy

PARAMETRIZED = ["HCM", "HCM_24", "VCM_20", "Rp2Z_7", "Rp2AZ_15_7", "Rn2Z_8", "ISD_3.2", "OneOcc_p0s1",
                "AllOcc_pp3", "OBD_p0p3_p0p1", "rhop_1.25", "rhon_0.5", "rhocentralp_2.0", "FFp_0.4", "FFn_1.3",
                "protonFBC_1", "neutronFBC_3", "VWS_-50_3.2_0.65", "HOtrap_10"]
# the imsrg++ M0nu builds take 10-100 s each (pyimsrg: about 1 s), so they only run with --runslow
ZERO_NU = ["DGT", "DGTR_1.0"] + [pytest.param(f"M0nu_{k}_7.72_none", marks=pytest.mark.slow)
                                 for k in ("GT", "F", "T", "C")]
SPACES = [(2, "O16", "O16", 16), (2, "N14", "p-shell", 14), (3, "O18", "sd-shell", 20)]


@pytest.fixture(scope="module")
def spaces(cpp):
    cache = {}

    def get(space):
        if space not in cache:
            ms = make_ms(*space[:3], A=space[3])
            with contextlib.redirect_stdout(io.StringIO()):
                cache[space] = (ms, cpp_modelspace(ms))
        return cache[space]
    return get


def _flags_py(op):
    return (op.rank_J, op.rank_T, op.parity, bool(op.reduced), op.herm, op.particle_rank)


def _flags_cpp(cop):
    herm = 1 if cop.IsHermitian() else (-1 if cop.IsAntiHermitian() else 0)
    return (cop.GetJRank(), cop.GetTRank(), cop.GetParity(), bool(cop.IsReduced()), herm, cop.GetParticleRank())


@pytest.mark.cpp
@pytest.mark.parametrize("space", SPACES, ids=lambda s: f"e{s[0]}-{s[1]}-{s[2]}-A{s[3]}")
@pytest.mark.parametrize("name", list(SIMPLE) + PARAMETRIZED + ZERO_NU)
def test_operator_from_string_vs_cpp(cpp, spaces, space, name):
    ms, cms = spaces(space)
    op = operator_from_string(ms, name)
    with contextlib.redirect_stdout(io.StringIO()):
        cop = cpp.OperatorFromString(cms, name)
    assert _flags_py(op) == _flags_cpp(cop)
    z, o, t = op.to_numpy()
    N = ms.norbits
    oc = np.array([[cop.GetOneBody(i, j) for j in range(N)] for i in range(N)])
    tc = cpp_to_numpy(cop, op)[2] if cop.GetParticleRank() > 1 else np.zeros_like(t)
    scale = max(abs(cop.ZeroBody), np.abs(oc).max(initial=0), np.abs(tc).max(initial=0), 1e-300)
    d = max(abs(z - cop.ZeroBody), np.abs(o - oc).max(initial=0), np.abs(t - tc).max(initial=0))
    assert d <= 1e-10 * scale, f"{name}: max diff {d:.3e} (scale {scale:.3e})"
