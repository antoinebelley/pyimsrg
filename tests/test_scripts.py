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
