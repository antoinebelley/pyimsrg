"""Helpers to compare against the compiled imsrg++ Python bindings (pyIMSRG), when available.

Tests that use this module are skipped if pyIMSRG cannot be imported.  Set
PYIMSRG_CPP_PATH to the directory containing pyIMSRG*.so (default: ../imsrg).
"""
import os
import sys

import numpy as np

_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "imsrg")
CPP_PATH = os.path.abspath(os.environ.get("PYIMSRG_CPP_PATH", _DEFAULT))
sys.path.insert(0, CPP_PATH)
try:
    import pyIMSRG  # noqa: F401
    HAVE_CPP = True
except Exception:  # pragma: no cover
    pyIMSRG = None
    HAVE_CPP = False


def cpp_modelspace(ms):
    cms = pyIMSRG.ModelSpace(ms.emax, ms.reference_string, ms.valence_string)
    cms.SetHbarOmega(ms.hbar_omega)
    cms.SetTargetMass(ms.target_mass)
    cms.SetE3max(ms.e3max)
    return cms


def cpp_to_numpy(cop, op_template):
    """Read a pyIMSRG Operator into (zero, one, two_flat) matching the layout of op_template."""
    ms = op_template.ms
    N = ms.norbits
    one = np.array([[cop.GetOneBody(i, j) for j in range(N)] for i in range(N)])
    two = np.zeros(op_template.layout.size)
    for ib, (chb, chk) in enumerate(op_template.layout.blocks):
        nr, nc = op_template.layout.shapes[ib]
        off = op_template.layout.offsets[ib]
        M = np.array([[cop.TwoBody.GetTBMEnorm_chij(chb, chk, i, j) for j in range(nc)] for i in range(nr)])
        two[off:off + nr * nc] = M.ravel()
    return cop.ZeroBody, one, two


def numpy_to_cpp(op, cop):
    """Copy a Python Operator into a (pre-constructed, same-rank) pyIMSRG Operator."""
    zero, one, two = op.to_numpy()
    cop.ZeroBody = zero
    N = op.ms.norbits
    for i in range(N):
        for j in range(N):
            cop.SetOneBodyME(i, j, float(one[i, j]))
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        nr, nc = op.layout.shapes[ib]
        off = op.layout.offsets[ib]
        M = two[off:off + nr * nc].reshape(nr, nc)
        for i in range(nr):
            for j in range(nc):
                cop.TwoBody.SetTBME_chij(chb, chk, i, j, float(M[i, j]))
    return cop


def max_diff(op, cop):
    z, o, t = cpp_to_numpy(cop, op)
    pz, po, pt = op.to_numpy()
    return abs(z - pz), float(np.abs(o - po).max(initial=0)), float(np.abs(t - pt).max(initial=0))
