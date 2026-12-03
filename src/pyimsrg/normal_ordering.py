"""Normal ordering of two-body operators (port of Operator::DoNormalOrdering2).

    E0 += sign * sum_k (2j_k+1) n_k O1_kk + sum_{k<=l} sum_J (2J+1) n_k n_l O2^J_klkl     (scalars only)
    O1_ab += sign * sum_h n_h sum_J (2J+1)/(2j_a+1) O2^J_ahbh                          (non-reduced)
    O1_ab += sign * sum_h n_h hatfactor (-1)^(ja+jh+J'+lambda) {J J' lambda; jb ja jh} O2_ahbh   (reduced)

``occupied`` is a list of orbits (holes, core, ...); their occupations are the
orbit occupations stored in the model space.
"""
import numpy as np
import torch

from . import config
from .kernels import diag_ket_entries, get_contraction12


def _occ_vector(ms, occupied):
    n = np.zeros(ms.norbits)
    occupied = list(occupied)
    n[occupied] = ms.occ[occupied]
    return n


def normal_order(op, sign=1, occupied=None):
    """Return a new operator normal ordered (sign=+1) or un-normal ordered (sign=-1) w.r.t. ``occupied``."""
    from . import devices
    op = devices.compute(op)
    ms = op.ms
    if occupied is None:
        occupied = ms.holes
    out = op.copy()
    nvec = _occ_vector(ms, occupied)
    if op.particle_rank < 2:
        if op.is_scalar:
            out.zero += sign * float(np.sum((ms.j2 + 1) * nvec * op.one.diagonal().cpu().numpy()))
        return out
    if op.is_scalar:
        diag = torch.diagonal(op.one)
        out.zero += sign * float(torch.sum(config.to_device((ms.j2 + 1) * nvec) * diag))
        flat, Js, ps, qs = diag_ket_entries(op.layout)
        w = (2 * Js + 1) * nvec[ps] * nvec[qs]
        nz = w != 0
        if nz.any():
            out.zero += float(torch.sum(config.to_device(w[nz]) * op.two.data[config.to_index(flat[nz])]))
    if not op.reduced:
        if op.rank_J != 0:
            raise ValueError("Non-reduced normal ordering requires rank_J == 0")
        K = get_contraction12(op.layout, (op.rank_T, op.parity), "diag")
        M = config.to_device(np.diag(sign * nvec))
        out.one = out.one + K(op.two.data, M, herm_y=op.herm)
    else:
        out.one = out.one + _reduced_one_body(op, sign, nvec)
    out.symmetrize_one_body()
    return out


def _reduced_one_body(op, sign, nvec):
    """One-body contribution for reduced (tensor) operators, DoNormalOrdering2 'else' branch."""
    from .tensor_kernels import reduced_no_contraction
    return reduced_no_contraction(op, sign, nvec)


def do_normal_ordering(op):
    return normal_order(op, +1, op.ms.holes)


def undo_normal_ordering(op):
    return normal_order(op, -1, op.ms.holes)


def do_normal_ordering_core(op):
    return normal_order(op, +1, op.ms.core)


def undo_normal_ordering_core(op):
    return normal_order(op, -1, op.ms.core)


def renormal_order_core(op):
    """Operator::ReNormalOrderCore: from normal ordering w.r.t. the reference to normal ordering w.r.t. the core.

    One step, undoing the normal ordering w.r.t. the holes that are not in the core; the same as
    ``do_normal_ordering_core(undo_normal_ordering(op))`` when the core orbits are filled in the reference.
    """
    core = set(op.ms.core)
    return normal_order(op, -1, [h for h in op.ms.holes if h not in core])
