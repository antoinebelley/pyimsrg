# Packaging and releasing pyimsrg

pyimsrg is a standard `pyproject.toml` package (setuptools, `src/` layout).  It is **not published** yet; this
page is the checklist for when it is.

## What gets built

* **wheel** (`pyimsrg-<version>-py3-none-any.whl`): the `pyimsrg` package only (pure Python, any platform), the
  license, and two commands: `pyimsrg` (the imsrg++-style driver, `pyimsrg --version`, `pyimsrg help`) and
  `pyimsrg-shell` (the shell-model toolkit).
* **sdist** (`pyimsrg-<version>.tar.gz`): the package plus `tests/` (with their small fixtures), `docs/` and
  `scripts/` (`MANIFEST.in`).  `scratch_golden/` and caches are left out.

Dependencies: `numpy>=1.26`, `scipy>=1.11`, `torch>=2.2`, and `numpy<2` on Intel macOS, where torch stops at
2.2.2, which is built against numpy 1.x (with numpy 2 every torch/numpy conversion fails with "Numpy is not
available"); extras `test` (pytest, sympy) and `dev` (+ build, twine).

The lower bounds are the oldest versions the suite has been run with.  Checked on 2026-12-03 with the 0.1.0
wheel installed in fresh virtual environments and the tests of the unpacked sdist (736 passed, the imsrg++
reference tests skipped): Python 3.9.6 with numpy 1.26.4, scipy 1.11.4, torch 2.2.2, and Python 3.11 with
what pip resolves on Intel macOS (numpy 1.26.4, scipy 1.17.1, torch 2.2.2).  The newest versions in use are
Python 3.12 with numpy 2.5, scipy 1.18, torch 2.14 (Fir GPU runs).  The imsrg++ bindings (pyIMSRG) are only
needed by the reference tests, which are skipped without them.

The version has a single source: `__version__` in `src/pyimsrg/__init__.py` (read by setuptools).

## Release checklist

1. Bump `__version__` in `src/pyimsrg/__init__.py` (semantic versioning; 0.x while the API may change).
2. Run the tests (`pytest`, plus `--runslow` and the GPU tests on a cluster, see the README).
3. Build in a clean environment and check the metadata:

   ```bash
   python -m pip install --upgrade build twine
   rm -rf dist && python -m build          # dist/pyimsrg-<v>.tar.gz and dist/pyimsrg-<v>-py3-none-any.whl
   python -m twine check dist/*
   ```

4. Install the wheel in a fresh virtual environment and run the tests against the installed package (from a
   directory that does not contain `src/`):

   ```bash
   python -m venv /tmp/pyimsrg-check && /tmp/pyimsrg-check/bin/pip install "dist/pyimsrg-<v>-py3-none-any.whl[test]"
   cp -r tests pyproject.toml /tmp/pyimsrg-check/ && cd /tmp/pyimsrg-check && bin/python -m pytest -q tests
   bin/pyimsrg --version
   ```

5. Upload to TestPyPI first and install from there (dependencies from the real index):

   ```bash
   python -m twine upload --repository testpypi dist/*
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ pyimsrg
   ```

6. Upload to PyPI and tag the commit:

   ```bash
   python -m twine upload dist/*
   git tag v<version> && git push origin v<version>
   ```

Uploads need an API token (pypi.org and test.pypi.org accounts, "Account settings -> API tokens"), given to
twine as user `__token__` (or in `~/.pypirc`).  Alternatively, a GitHub Actions workflow with PyPI "trusted
publishing" can upload on each GitHub release; it is not set up.

## Before the first upload

* The name `pyimsrg` was free on PyPI and TestPyPI on 2026-12-03 (`https://pypi.org/pypi/pyimsrg/json` gave 404);
  check again, and register the project with the first upload.
* PyPI shows README.md as the project page: its relative links (`docs/...`, `scripts/...`) do not resolve
  there.  Make them absolute GitHub links (or accept that) before the first upload.
* Optionally add an author e-mail and a maintainer in `[project]` of `pyproject.toml`.
* `torch` comes from PyPI by default (CUDA builds on Linux).  For a specific CUDA or ROCm build, install torch
  first (pytorch.org selector, or `pip install --no-index torch` on the Alliance clusters), then pyimsrg: pip
  keeps the torch that is already there.
