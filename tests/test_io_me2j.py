"""Darmstadt .me2j reader vs ReadWrite::ReadBareTBME_Darmstadt."""
import gzip
import shutil

import pytest
import torch

from pyimsrg.io.me2j import read_me2j
from pyimsrg.operator import Operator

from .helpers import assert_close_to_cpp, make_ms
from .reference.cpp_bridge import cpp_modelspace


@pytest.mark.cpp
@pytest.mark.parametrize("ref,val", [("O16", "O16"), ("N14", "p-shell"), ("Mg25", "Mg25")])
def test_read_me2j_vs_cpp(cpp, me2j_emax2, ref, val):
    ms = make_ms(2, ref, val)
    H = Operator(ms)
    read_me2j(me2j_emax2, H, 2, 4, 2)
    cms = cpp_modelspace(ms)
    cH = cpp.Operator(cms, 0, 0, 0, 2)
    cH.SetHermitian()
    cpp.ReadWrite().ReadBareTBME_Darmstadt(me2j_emax2, cH, 2, 4, 2)
    assert H.two_body_norm() > 1.0
    assert_close_to_cpp(H, cH, rtol=0, atol=1e-12, what="me2j")


def test_gzip_same_as_text(me2j_emax2, tmp_path):
    gz = tmp_path / "file.me2j.gz"
    with open(me2j_emax2, "rb") as f, gzip.open(gz, "wb") as g:
        shutil.copyfileobj(f, g)
    ms = make_ms(2, "O16")
    H1, H2 = Operator(ms), Operator(ms)
    read_me2j(me2j_emax2, H1, 2, 4, 2)
    read_me2j(str(gz), H2, 2, 4, 2)
    assert torch.equal(H1.two.data, H2.two.data)


def test_smaller_modelspace_is_a_subset(me2j_emax2):
    """Reading an emax=2 file into an emax=1 space gives the same elements as in the emax=2 space."""
    ms1, ms2 = make_ms(1, "He4"), make_ms(2, "He4")
    H1, H2 = Operator(ms1), Operator(ms2)
    read_me2j(me2j_emax2, H1, 2, 4, 2)
    read_me2j(me2j_emax2, H2, 2, 4, 2)
    n = 0
    for tbc in ms1.channels:
        for i in range(tbc.nkets):
            for k in range(i, tbc.nkets):
                a, b, c, d = int(tbc.p[i]), int(tbc.q[i]), int(tbc.p[k]), int(tbc.q[k])
                assert H1.get_tbme_norm(tbc.J, tbc.J, a, b, c, d) == H2.get_tbme_norm(tbc.J, tbc.J, a, b, c, d)
                n += 1
    assert n > 50


def test_truncated_file_raises(me2j_emax2, tmp_path):
    bad = tmp_path / "short.me2j"
    lines = open(me2j_emax2).read().splitlines()
    bad.write_text("\n".join(lines[: len(lines) // 3]) + "\n")
    with pytest.raises(IOError):
        read_me2j(str(bad), Operator(make_ms(2, "O16")), 2, 4, 2)
