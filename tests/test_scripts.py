"""Smoke tests of the helper scripts in scripts/ (benchmark at emax 2, shell syntax)."""
import pathlib
import runpy
import shutil
import subprocess

import pytest
import torch

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"


def test_benchmark_runs(capsys, monkeypatch, device):
    from pyimsrg import config
    monkeypatch.setattr(config, "VERBOSE", config.VERBOSE)   # restored after the test
    main = runpy.run_path(str(SCRIPTS / "benchmark.py"))["main"]
    with torch.random.fork_rng():
        main(["--emax", "2", "--device", device, "--repeat", "1"])
    out = capsys.readouterr().out
    assert "per commutator" in out and "Magnus step" in out and "peak memory" in out


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("name", ["make_golden.sh", "slurm_fir.sh"])
def test_shell_scripts_parse(name):
    r = subprocess.run(["bash", "-n", str(SCRIPTS / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("imsrg", [False, True])
def test_vs_mbpt_script_runs(tmp_path, monkeypatch, device, me2j_emax2, imsrg):
    """scripts/vs_mbpt.py at emax 2: .snt files of every order, results.json, and the VS-IMSRG with --imsrg."""
    import json
    from pyimsrg import config
    monkeypatch.setattr(config, "VERBOSE", False)
    main = runpy.run_path(str(SCRIPTS / "vs_mbpt.py"))["main"]
    args = ["--emax", "2", "--ref", "O22", "--valence", "0hw-shell", "--2bme", me2j_emax2, "2", "4", "2",
            "--hw", "20", "--lecs", "EMN500", "--operators", "Rp2,E2", "--outdir", str(tmp_path), "--device", device]
    out = main(args + (["--imsrg"] if imsrg else []))
    tag = "0hw-shell_O22_EMN500_hw20_e2_e3b2"
    for n in range(1, 5):
        assert (tmp_path / f"{tag}_PT{n}_imsrg2.snt").exists()
    for n in range(5):
        assert (tmp_path / f"{tag}_PT{n}_imsrg2_Rp2.snt").exists() and (tmp_path / f"{tag}_PT{n}_imsrg2_E2.snt").exists()
    assert out["mbpt_commutators_H"] == 13
    assert json.load(open(tmp_path / "results.json"))["mbpt_E0_core"] == out["mbpt_E0_core"]
    if imsrg:
        assert (tmp_path / f"IMSRG_{tag}.snt").exists()
        assert abs(out["imsrg_E0_core"] - out["mbpt_E0_core"]["PT4"]) < 1.0
