"""Shell-model file writers (Tokyo .snt, tensor .snt, NuShellX .int/.sp) vs ReadWrite in imsrg++."""
import pytest

from pyimsrg.io.shellmodel import write_nushellx_int, write_nushellx_sps, write_tensor_tokyo, write_tokyo

from .helpers import compare_snt, make_ms, py_from_cpp
from .reference.cpp_bridge import cpp_modelspace


def _body(path):
    """File text without the first line (it carries the code version)."""
    with open(path) as f:
        return f.read().split("\n", 1)[1]


@pytest.fixture(scope="module")
def space(cpp):
    ms = make_ms(2, "N14", "p-shell", hw=20.0, A=14)
    return ms, cpp_modelspace(ms)


@pytest.mark.cpp
@pytest.mark.parametrize("mode", ["", "op"])
def test_write_tokyo_vs_cpp(cpp, space, tmp_path, mode):
    ms, cms = space
    cop = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, 1)
    op = py_from_cpp(cop, ms, herm=1)
    write_tokyo(op, str(tmp_path / "py.snt"), mode, "none", "none")
    cpp.ReadWrite().WriteTokyo(cop, str(tmp_path / "cpp.snt"), mode)
    compare_snt(tmp_path / "py.snt", tmp_path / "cpp.snt", rtol=1e-12, atol=1e-13)
    assert _body(tmp_path / "py.snt") == _body(tmp_path / "cpp.snt")


@pytest.mark.cpp
@pytest.mark.parametrize("rank", [(2, 0, 0), (1, 1, 0), (0, 0, 1)], ids=str)
def test_write_tensor_tokyo_vs_cpp(cpp, space, tmp_path, rank):
    ms, cms = space
    cop = cpp.UnitTest(cms).RandomOp(cms, *rank, 2, 1)
    op = py_from_cpp(cop, ms, *rank, herm=1)
    write_tensor_tokyo(str(tmp_path / "py.snt"), op, "none", "none")
    cpp.ReadWrite().WriteTensorTokyo(str(tmp_path / "cpp.snt"), cop)
    compare_snt(tmp_path / "py.snt", tmp_path / "cpp.snt", rtol=1e-12, atol=1e-13)
    assert _body(tmp_path / "py.snt") == _body(tmp_path / "cpp.snt")


@pytest.mark.cpp
def test_write_nushellx_vs_cpp(cpp, space, tmp_path):
    ms, cms = space
    cop = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, 1)
    op = py_from_cpp(cop, ms, herm=1)
    write_nushellx_int(op, str(tmp_path / "py.int"), "int", "none", "none")
    write_nushellx_sps(op, str(tmp_path / "py.sp"))
    rw = cpp.ReadWrite()
    rw.WriteNuShellX_int(cop, str(tmp_path / "cpp.int"))
    rw.WriteNuShellX_sps(cop, str(tmp_path / "cpp.sp"))
    # Aref/Zref in the .int header are ReadWrite members in imsrg++, set only when an interaction
    # file is read (0 here); pyimsrg writes the model-space reference, which is what imsrg++ prints
    # in a real run.  Compare everything else.
    py, cp = (open(tmp_path / f).read().splitlines() for f in ("py.int", "cpp.int"))
    assert len(py) == len(cp)
    assert py[1:3] == cp[1:3] and py[4:] == cp[4:]
    assert py[3].split("Aref")[0] == cp[3].split("Aref")[0]
    assert open(tmp_path / "py.sp").read().rstrip("\n") == open(tmp_path / "cpp.sp").read().rstrip("\n")


@pytest.mark.cpp
def test_write_nushellx_sps_byte_identical(cpp, space, tmp_path):
    ms, cms = space
    cop = cpp.UnitTest(cms).RandomOp(cms, 0, 0, 0, 2, 1)
    write_nushellx_sps(py_from_cpp(cop, ms, herm=1), str(tmp_path / "py.sp"))
    cpp.ReadWrite().WriteNuShellX_sps(cop, str(tmp_path / "cpp.sp"))
    assert open(tmp_path / "py.sp").read() == open(tmp_path / "cpp.sp").read()


def _snt_two_body(path):
    """{(a, b, c, d, J): value} and {file index: tz} of a scalar Tokyo .snt file (pyimsrg.shellmodel reader)."""
    from pyimsrg.shellmodel import Snt
    s = Snt(str(path))
    tz = {o.index: o.tz for o in s.orbits}
    return {(a, b, c, d, J1): v for (a, b, c, d, J1, J2), v in s.two.items()}, tz, s


def test_write_tokyo_keeps_proton_neutron_elements(tmp_path):
    """Default mode "": every two-body element of a charge-asymmetric scalar operator (as an evolved Rp2) is written
    as computed; mode "op" (imsrg++'s operator files) replaces each pn element by its average with the
    charge-exchanged partner.  (A random hermitian operator: the bare Rp2 has no pn elements within one shell.)"""
    import torch
    from pyimsrg.operator import Operator
    ms = make_ms(2, "N14", "p-shell", hw=20.0, A=14)
    op = Operator(ms)
    g = torch.Generator().manual_seed(7)
    op.two.data = torch.randn(op.two.data.shape, generator=g, dtype=op.two.data.dtype).to(op.two.data.device)
    for ib in range(len(op.layout.blocks)):
        b = op.two.block(ib)
        b.copy_(0.5 * (b + b.T))
    write_tokyo(op, str(tmp_path / "plain.snt"), "", "none", "none")
    write_tokyo(op, str(tmp_path / "avg.snt"), "op", "none", "none")
    plain, tz, s = _snt_two_body(tmp_path / "plain.snt")
    avg, _, _ = _snt_two_body(tmp_path / "avg.snt")
    idx = {o.index: ms.get_orbit_index(o.n, o.l, o.j2, o.tz) for o in s.orbits}
    n_pn = 0
    for (a, b, c, d, J), v in plain.items():
        assert v == pytest.approx(op.get_tbme_norm(J, J, idx[a], idx[b], idx[c], idx[d]), rel=1e-12, abs=1e-14)
        if tz[a] == tz[b]:
            assert avg[(a, b, c, d, J)] == pytest.approx(v, rel=1e-12, abs=1e-14)
        else:
            n_pn += 1
    assert n_pn > 0
    pn_diff = max(abs(plain[k] - avg.get(k, 0.0)) for k in plain if tz[k[0]] != tz[k[1]])
    assert pn_diff > 1e-3          # not charge symmetric: the averaging changes the pn elements
