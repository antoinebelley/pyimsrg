"""Kinetic-energy operators (Trel_Op, TCM_Op) vs imsrg++."""
import pytest
import torch

from pyimsrg.observables.basic import kinetic_energy_op, tcm_op, trel_op

from .helpers import assert_close_to_cpp, make_ms
from .reference.cpp_bridge import cpp_modelspace

CASES = [(2, "O16", 20.0, 16), (3, "N14", 16.0, 14), (4, "Ca40", 24.0, 40), (4, "O16", 12.0, 18)]


@pytest.mark.cpp
@pytest.mark.parametrize("emax,ref,hw,A", CASES)
@pytest.mark.parametrize("name", ["Trel_Op", "TCM_Op"])
def test_kinetic_vs_cpp(cpp, emax, ref, hw, A, name):
    ms = make_ms(emax, ref, hw=hw, A=A)
    cms = cpp_modelspace(ms)
    op = {"Trel_Op": trel_op, "TCM_Op": tcm_op}[name](ms)
    cop = getattr(cpp, name)(cms)
    assert_close_to_cpp(op, cop, rtol=1e-12, what=name)


def test_kinetic_energy_is_hermitian_and_diagonal_in_lj():
    ms = make_ms(4, "O16", hw=20.0)
    T = kinetic_energy_op(ms).one
    assert torch.allclose(T, T.T)
    mask = torch.as_tensor(ms.one_body_mask(), device=T.device)
    assert torch.all(T[~mask] == 0)
    assert torch.allclose(torch.diagonal(T), torch.as_tensor(0.5 * 20.0 * (ms.e + 1.5), dtype=T.dtype, device=T.device))


def test_trel_is_t_minus_tcm():
    ms = make_ms(3, "O16", hw=20.0, A=16)
    d = trel_op(ms) - (kinetic_energy_op(ms) - tcm_op(ms))
    assert d.norm() < 1e-12
