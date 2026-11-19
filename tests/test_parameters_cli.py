"""Parameters parsing (same rules as imsrg++ Parameters.hh), CLI entry point and unsupported options."""
import os
import subprocess
import sys

import pytest

from pyimsrg import cli
from pyimsrg.driver import UNSUPPORTED_FLAGS, _check_supported
from pyimsrg.parameters import Parameters


def test_defaults_match_imsrgpp():
    p = Parameters([])
    assert p.s["method"] == "magnus" and p.s["basis"] == "HF" and p.s["core_generator"] == "atan"
    assert p.d["hw"] == 20.0 and p.d["smax"] == 200.0 and p.d["omega_norm_max"] == 0.25
    assert p.i["emax"] == 6 and p.i["e3max"] == 12 and p.i["A"] == -1
    assert p.s["device"] == os.environ.get("PYIMSRG_DEVICE", "auto")


@pytest.mark.parametrize("hw,tag", [(20, "2e+01"), (16, "2e+01"), (24, "2e+01"), (10, "1e+01"), (5, "5")])
def test_default_file_names_reproduce_setprecision0(hw, tag):
    p = Parameters([f"hw={hw}", "emax=4", "A=14", "reference=N14", "valence_space=p-shell"])
    assert p.s["intfile"] == f"output/magnus_N14_p-shell_hw{tag}_e4_A14"
    assert p.s["flowfile"] == f"output/BCH_magnus_N14_p-shell_hw{tag}_e4_A14"


def test_value_parsing_quirks():
    # goUniversal.py style: several key=value pairs in one shell word
    p = Parameters(["file2e1max=18 file2e2max=36 file2lmax=18", "dsmax=0.5abc", "reference=O16 junk"])
    assert p.i["file2e1max"] == 18
    assert p.d["dsmax"] == 0.5
    assert p.s["reference"] == "O16"
    p = Parameters(["Operators=Rp2,E2", "Operators=Fermi", "emax="])
    assert p.v["Operators"] == ["Rp2", "E2", "Fermi"]
    assert p.i["emax"] == 6


def test_parsing_edge_cases():
    p = Parameters(["reference=O16", "Operators=Rp2,", "reference= ", "hw=1_6", "A=1_6", "smax=.5"])
    assert p.v["Operators"] == ["Rp2"]                      # getline(ss, tmp, ','): no empty last field
    assert p.s["reference"] == "O16"                        # blank value: extraction fails, value kept
    assert p.d["hw"] == 1.0 and p.i["A"] == 1 and p.d["smax"] == 0.5   # no '_' digit separators
    assert Parameters(["Operators=,Rp2,,E2"]).v["Operators"] == ["", "Rp2", "", "E2"]
    p = Parameters(["emax", "flowfile", "dsmax"])           # no '=': C++ uses the whole word as the value
    assert p.i["emax"] == 0 and p.s["flowfile"] == "flowfile" and p.d["dsmax"] == 0.0


# groups of arguments (one imsrg++ run each, no key repeated within a group after its edge case)
EDGE_GROUPS = [
    ["reference=O16", "Operators=Rp2,", "reference= ", "hw=1_6", "A=1_6", "flowfile", "dsmax", "nsteps"],
    ["reference=O16", "Operators=,Rp2", "hw=.5", "A= +14x", "valence_space=O16 junk", "file2e1max=2 file2e2max=4"],
    ["reference=O16", "Operators=Rp2,,E2", "hw= 2e1", "smax=16.5MeV", "dsmax=abc", "domega=-1e-1"],
    ["reference=O16", "Operators=,", "hw=20", "eta_criterion=1e-3x"[:-1], "core_generator=white,atan"],
]


def _fmt(val):
    """A value as imsrg++ echoes it (default ostream precision 6, vectors as 'a,b,')."""
    if isinstance(val, list):
        return "".join(x + "," for x in val)
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


@pytest.mark.cpp
@pytest.mark.parametrize("group", EDGE_GROUPS, ids=lambda g: g[1])
def test_parsing_matches_imsrgpp_echo(imsrgpp, me2j_emax2, tmp_path, group):
    """Parameters vs the 'key => value' echo of imsrg++ ParseCommandLineArgs (a cheap HF run follows)."""
    args = [f"2bme={me2j_emax2}", "emax=2", "file2e1max=2", "file2e2max=4", "file2lmax=2", "method=HF", *group]
    (tmp_path / "output").mkdir()
    r = subprocess.run([imsrgpp] + args, capture_output=True, text=True, timeout=300, cwd=tmp_path)
    p = Parameters(args)
    for arg in group:
        for word in arg.split()[:1]:
            key = word.split("=")[0]
            echo = [line[len(key) + 4:] for line in r.stdout.splitlines() if line.startswith(key + " => ")]
            assert echo, f"{key} not echoed by imsrg++"
            assert _fmt(p[key]) == echo[-1], f"{arg!r}: pyimsrg {_fmt(p[key])!r}, imsrg++ {echo[-1]!r}"


def test_unknown_parameter_is_reported(capsys):
    p = Parameters(["not_a_param=3"])
    assert p.unknown == {"not_a_param": "3"}
    assert "Unkown parameter" in capsys.readouterr().out  # same spelling as imsrg++


def test_keyword_arguments():
    p = Parameters(emax=4, reference="O16", Operators=["Rp2", "E2"], hw=16)
    assert p["emax"] == 4 and p["reference"] == "O16" and p["Operators"] == ["Rp2", "E2"] and p["hw"] == 16.0


@pytest.mark.parametrize("flag", UNSUPPORTED_FLAGS)
def test_unsupported_flags_raise(flag):
    with pytest.raises(NotImplementedError):
        _check_supported(Parameters([f"{flag}=true"]))


@pytest.mark.parametrize("arg", ["method=flow", "method=brueckner", "fmt2=navratil", "basis=NAT",
                                 "emax_imsrg=4", "3bme=x.me3j"])
def test_unsupported_options_raise(arg):
    with pytest.raises(NotImplementedError):
        _check_supported(Parameters([arg]))


@pytest.mark.parametrize("arg", ["OperatorsPT1=Rp2", "OperatorsRPA=Rp2", "OperatorsTDA=Rp2", "SPWF=p0s1",
                                 "write_omega=true", "occ_file=occ.dat", "physical_system=atomic",
                                 "valence_file_format=antoine", "OccNat3Cut=1e-4", "hw_trap=10",
                                 "scratch=/dev/null"])
def test_options_changing_imsrgpp_results_raise(arg):
    """Options that imsrg++ acts on along otherwise supported paths must not be silently ignored."""
    with pytest.raises(NotImplementedError):
        _check_supported(Parameters([arg]))


def test_store_3bme_pn_raises_with_3n():
    _check_supported(Parameters(["store_3bme_pn=true"]))
    with pytest.raises(NotImplementedError):
        _check_supported(Parameters(["store_3bme_pn=true", "3bme=x.stream.bin", "3bme_type=no2b"]))


@pytest.mark.parametrize("args", [[], ["method=NSmagnus"], ["method=HF"], ["basis=oscillator"],
                                  ["3bme=x.stream.bin", "3bme_type=no2b"],
                                  ["OperatorsFromFile=X^0_0_0_2^f.gz", "input_op_fmt=miyagi"],
                                  ["valence_file_format=nushellx"], ["occ_file=none"], ["physical_system=nuclear"],
                                  # no effect in imsrg++ outside IMSRG(3), natural orbitals, full 3N or atoms
                                  ["use_NAT_occupations=true", "NAT_order=energy", "order_NAT_by_energy=true"],
                                  ["lmax3=4", "dE3max=4", "threebody_threshold=1e-3", "imsrg3_no_qqq=true"],
                                  ["only_2b_eta=true", "discard_residual_input3N=true", "fmt3=navratil", "atomicZ=3"]])
def test_supported_options_pass(args):
    _check_supported(Parameters(args))


def test_cli_help(capsys):
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    assert "Usage" in out and "2bme" in out and "device" in out


def test_cli_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "pyimsrg.cli", "--help"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "Usage" in r.stdout
