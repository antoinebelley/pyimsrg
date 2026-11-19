"""Basic one- and two-body operators (port of the corresponding imsrg_util functions)."""
import math

import numpy as np

from .. import config
from ..operator import Operator
from .ho import grad_reduced_matrix
from .twobody import scalar_product_tbme


def kinetic_energy_op(ms):
    """Lab-frame kinetic energy (imsrg_util::KineticEnergy_Op)."""
    T = np.zeros((ms.norbits, ms.norbits))
    hw = ms.hbar_omega
    for a in range(ms.norbits):
        na, la = int(ms.n[a]), int(ms.l[a])
        T[a, a] = 0.5 * hw * (2 * na + la + 1.5)
        for b in ms.one_body_structure()[a]:
            if b <= a:
                continue
            nb = int(ms.n[b])
            if na == nb + 1:
                T[a, b] = 0.5 * hw * math.sqrt(na * (na + la + 0.5))
            elif na == nb - 1:
                T[a, b] = 0.5 * hw * math.sqrt(nb * (nb + int(ms.l[b]) + 0.5))
            T[b, a] = T[a, b]
    op = Operator(ms)
    op.one = config.to_device(T)
    return op


def p1p2_tbme(ms, layout):
    """Normalized antisymmetrized <ab J| p1.p2/m |cd J> = -hw <grad1.grad2> (dimensionless gradient)."""
    D = grad_reduced_matrix(ms)
    return -ms.hbar_omega * scalar_product_tbme(ms, D, D, 1, layout)


def tcm_op(ms):
    """Center-of-mass kinetic energy including 1/A (imsrg_util::TCM_Op)."""
    A = ms.target_mass
    hw = ms.hbar_omega
    op = Operator(ms)
    T = np.zeros((ms.norbits, ms.norbits))
    for i in range(ms.norbits):
        ni, li = int(ms.n[i]), int(ms.l[i])
        for j in ms.one_body_structure()[i]:
            nj = int(ms.n[j])
            if nj < ni:
                continue
            tij = 0.0
            if ni == nj:
                tij = 0.5 * (2 * ni + li + 1.5) * hw / A
            elif ni == nj - 1:
                tij = 0.5 * math.sqrt(nj * (nj + int(ms.l[j]) + 0.5)) * hw / A
            T[i, j] = tij
            T[j, i] = tij
    op.one = config.to_device(T)
    data = p1p2_tbme(ms, op.layout) / A
    data[np.abs(data) <= 1e-7] = 0.0   # same threshold as imsrg++
    op.two.data = config.to_device(data)
    return op


def trel_op(ms):
    """Intrinsic kinetic energy T - T_cm (imsrg_util::Trel_Op)."""
    op = kinetic_energy_op(ms)
    op -= tcm_op(ms)
    return op
