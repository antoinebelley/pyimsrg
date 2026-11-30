"""pytest configuration and shared fixtures for pyimsrg.

OMP_NUM_THREADS must be 1 *before* torch or the imsrg++ bindings (pyIMSRG) are
imported: both ship an OpenMP runtime and the process segfaults otherwise.

Options
-------
--runslow        also run tests marked ``@pytest.mark.slow`` (long end-to-end runs)
--device NAME    compute device for pyimsrg (default: $PYIMSRG_DEVICE or cpu)

Environment
-----------
PYIMSRG_CPP_PATH       directory containing pyIMSRG*.so (default: ../imsrg)
IMSRG_EXE              imsrg++ binary (default: $PYIMSRG_CPP_PATH/src/imsrg++)
PYIMSRG_INTERACTIONS   directory with the production interaction files
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import pathlib  # noqa: E402

import pytest  # noqa: E402

from .reference import cpp_bridge  # noqa: E402  (imports pyIMSRG if available)

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
GOLDEN = DATA / "golden"
ME2J_EMAX2 = DATA / "N3LO_EMN500_srg2.0_eMax02_hwHO020.me2j"
INTERACTIONS = pathlib.Path(os.environ.get("PYIMSRG_INTERACTIONS", "/Users/antoinebelley/Documents/TRIUMF/Interactions"))
NN_FILE = INTERACTIONS / "TwBME-HO_NN-only_N3LO_EM500_srg1.80_hw16_emax18_e2max36.me2j.gz"
NNN_FILE = INTERACTIONS / "NO2B_ThBME_EM1.8_2.0_3NFJmax15_IS_hw16_ms18_36_24.stream.bin"
IMSRG_EXE = pathlib.Path(os.environ.get("IMSRG_EXE", pathlib.Path(cpp_bridge.CPP_PATH) / "src" / "imsrg++"))


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")
    parser.addoption("--device", default=os.environ.get("PYIMSRG_DEVICE", "cpu"),
                     help="pyimsrg compute device (cpu, cuda, cuda:1, auto)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long end-to-end run, skipped unless --runslow (or -m slow)")
    config.addinivalue_line("markers", "cpp: compares against the imsrg++ Python bindings (pyIMSRG)")
    config.addinivalue_line("markers", "production: needs the production interaction files")


def pytest_collection_modifyitems(config, items):
    run_slow = config.getoption("--runslow") or "slow" in (config.option.markexpr or "")
    skip_slow = pytest.mark.skip(reason="slow test: run with --runslow")
    skip_cpp = pytest.mark.skip(reason="pyIMSRG (imsrg++ Python bindings) not importable")
    for item in items:
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
        if "cpp" in item.keywords and not cpp_bridge.HAVE_CPP:
            item.add_marker(skip_cpp)


@pytest.fixture(scope="session", autouse=True)
def device(pytestconfig):
    """Select the compute device once for the whole session."""
    from pyimsrg import config
    return str(config.set_device(pytestconfig.getoption("--device")))


@pytest.fixture(scope="session")
def cpp():
    """The pyIMSRG module (skips the test if it is not importable)."""
    if not cpp_bridge.HAVE_CPP:
        pytest.skip("pyIMSRG (imsrg++ Python bindings) not importable")
    return cpp_bridge.pyIMSRG


@pytest.fixture(scope="session")
def imsrgpp():
    """Path of the imsrg++ binary (skips the test if it is not there)."""
    if not (IMSRG_EXE.is_file() and os.access(IMSRG_EXE, os.X_OK)):
        pytest.skip(f"imsrg++ binary not found: {IMSRG_EXE} (set IMSRG_EXE)")
    return str(IMSRG_EXE)


@pytest.fixture(scope="session")
def me2j_emax2():
    if not ME2J_EMAX2.exists():
        pytest.skip(f"missing {ME2J_EMAX2}")
    return str(ME2J_EMAX2)


@pytest.fixture(scope="session")
def production_files():
    """Paths of the NN (me2j.gz) and NO2B 3N production files (skips if absent)."""
    missing = [str(f) for f in (NN_FILE, NNN_FILE) if not f.exists()]
    if missing:
        pytest.skip(f"production interaction files not found: {missing}")
    return {"2bme": str(NN_FILE), "3bme": str(NNN_FILE)}


@pytest.fixture
def in_tmpdir(tmp_path, monkeypatch):
    """Run the test inside a fresh temporary directory (the driver writes to ./output)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def _restore_imsrg3f2_switches():
    """The IMSRG(3f2) and IMSRG(3) switches are module globals (as in imsrg++): put them back after every test."""
    from pyimsrg.commutator import factorized
    from pyimsrg.solver import bch
    names = {factorized: ("use_1b_intermediates", "use_2b_intermediates", "use_goose_tank_only_1b"),
             bch: ("use_factorized_correction", "use_factorized_correction_bch_product")}
    from pyimsrg.commutator import imsrg3
    names[imsrg3] = ("use_imsrg3", "threebody_threshold")
    saved = {(m, n): getattr(m, n) for m, ns in names.items() for n in ns}
    terms = dict(imsrg3.term_on)
    yield
    for (m, n), v in saved.items():
        setattr(m, n, v)
    imsrg3.term_on.update(terms)
