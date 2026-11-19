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
