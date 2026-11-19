"""Observables with two-body pieces (ports of the corresponding imsrg_util functions).

Two-body matrix elements are built per channel with numpy (vectorized over kets);
r1.r2 is evaluated as a scalar product of one-body reduced elements of r, which is
exactly what imsrg_util::Calculate_r1r2 computes through Moshinsky brackets.
The radius operators are linear combinations of r^2 (one-body) and r1.r2
(two-body); each r1.r2 block is scaled per channel and written straight into the
operator, so no full-size scratch two-body array is ever allocated (1.2 GB at emax 12).
"""
import numpy as np

from .. import config
from ..operator import Operator
from ..physconst import HBARC, M_NEUTRON, M_NUCLEON, M_PROTON
from .basic import kinetic_energy_op, tcm_op
from .onebody import orbit_list, oscillator_b2, r2_onebody_matrix, rp_spin_orbit_matrix
from .ho import grad_reduced_matrix
from .twobody import r1r2_blocks, scalar_product_blocks

# fraction of r1.r2 kept per channel Tz by R2_2body_Op (pn channels are shared by p and n)
_R2_2BODY_TZ = {"proton": {-1: 1.0, 0: 0.5, 1: 0.0},
                "neutron": {-1: 0.0, 0: 0.5, 1: 1.0},
                "matter": {-1: 1.0, 0: 1.0, 1: 1.0}}


def _add_r1r2(op, coef_by_tz):
    """op.two += coef_by_tz[Tz] * b^2 <r1.r2>, block by block (in place)."""
    ms = op.ms
    b2 = oscillator_b2(ms)
    for ib, r0, r1, M in r1r2_blocks(ms, op.layout):
        M *= b2 * coef_by_tz[ms.channels[op.layout.blocks[ib][0]].Tz]
        op.two.block(ib)[r0:r1].add_(config.to_device(M))
    return op


def _radius_op(ms, one, coef_by_tz):
    """Scalar operator with one-body matrix ``one`` and two-body coef_by_tz[Tz] * <r1.r2> (fm^2)."""
    op = Operator(ms, 0, 0, 0, 2)
    op.one = config.to_device(one)
    return _add_r1r2(op, coef_by_tz)


def _r2cm_parts(ms):
    """(one-body matrix, two-body coefficient) of R2CM_Op = (r^2 + 2 r1.r2) / A^2, A = target mass."""
    A = int(ms.target_mass)
    inv = 1.0 / (A * A)
    return r2_onebody_matrix(ms, range(ms.norbits)) * oscillator_b2(ms) * inv, 2 * inv


def r2_2body_op(ms, option):
    """sum_{i!=j} e_i r_i.r_j / 2 (imsrg_util::R2_2body_Op): pp (nn) channels in full, pn channels times 1/2."""
    if option not in _R2_2BODY_TZ:
        raise ValueError(f"bad option '{option}' (expected proton, neutron or matter)")
    return _radius_op(ms, np.zeros((ms.norbits, ms.norbits)), _R2_2BODY_TZ[option])


def r2cm_op(ms):
    """R_cm^2 = (sum_i r_i^2 + 2 sum_{i<j} r_i.r_j) / A^2 in fm^2 (imsrg_util::R2CM_Op)."""
    one, c = _r2cm_parts(ms)
    return _radius_op(ms, one, {-1: c, 0: c, 1: c})


def _r_intrinsic_op(ms, A, NZ, option, one_extra):
    """R2CM + (A-2)/(A NZ) sum_x r_x^2 - 4/(A NZ) R2_2body(x) + one_extra (Rp2/Rn2_corrected_Op)."""
    one, c = _r2cm_parts(ms)
    one = one + (A - 2.0) / (A * NZ) * (r2_onebody_matrix(ms, orbit_list(ms, option)) * oscillator_b2(ms)) + one_extra
    w = _R2_2BODY_TZ[option]
    return _radius_op(ms, one, {tz: c - 4. / (A * NZ) * w[tz] for tz in (-1, 0, 1)})


def rp2_corrected_op(ms, A, Z):
    """Intrinsic point-proton radius squared incl. spin-orbit correction (imsrg_util::Rp2_corrected_Op).

    R2CM uses the model-space target mass, the other terms the A passed here (as in imsrg++).
    """
    if Z == 0:
        return Operator(ms)
    return _r_intrinsic_op(ms, A, Z, "proton", 1. / Z * rp_spin_orbit_matrix(ms))


def rn2_corrected_op(ms, A, Z):
    """Intrinsic point-neutron radius squared (imsrg_util::Rn2_corrected_Op)."""
    if Z == A:
        return Operator(ms)
    return _r_intrinsic_op(ms, A, A - Z, "neutron", 0.0)


def rm2_corrected_op(ms, A, Z):
    """Intrinsic matter radius squared (1/A) sum r_i^2 - R_cm^2 (imsrg_util::Rm2_corrected_Op)."""
    one, c = _r2cm_parts(ms)
    one = (1. / A) * (r2_onebody_matrix(ms, range(ms.norbits)) * oscillator_b2(ms)) - one
    return _radius_op(ms, one, {-1: -c, 0: -c, 1: -c})


def _vcm_factor(ms, hw):
    return 0.5 * int(ms.target_mass) * M_NUCLEON * hw * hw / HBARC / HBARC


def vcm_op(ms, hw):
    """CM trapping potential (1/2) A m w^2 R_cm^2 at frequency hw (OperatorFromString 'VCM')."""
    op = r2cm_op(ms)
    op *= _vcm_factor(ms, hw)
    return op


def _tcm_one_body(ms):
    """One-body part of imsrg_util::TCM_Op (same loop as basic.tcm_op)."""
    A, hw = ms.target_mass, ms.hbar_omega
    T = np.zeros((ms.norbits, ms.norbits))
    partners = ms.one_body_structure()
    for i in range(ms.norbits):
        ni, li = int(ms.n[i]), int(ms.l[i])
        for j in partners[i]:
            nj = int(ms.n[j])
            if nj < ni:
                continue
            if ni == nj:
                T[i, j] = T[j, i] = 0.5 * (2 * ni + li + 1.5) * hw / A
            elif ni == nj - 1:
                T[i, j] = T[j, i] = 0.5 * np.sqrt(nj * (nj + int(ms.l[j]) + 0.5)) * hw / A
    return T


def hcm_op(ms, hw=None):
    """H_cm = T_cm + (1/2) A m w^2 R_cm^2 at frequency hw (OperatorFromString 'HCM_<hw>' / HCM_Op).

    T_cm (as basic.tcm_op, incl. its 1e-7 cut on p1.p2/A) and R_cm^2 are summed block by block
    directly into the result, so only one full-size two-body array is allocated.
    """
    hw = ms.hbar_omega if hw is None else hw
    f = _vcm_factor(ms, hw)
    one, c = _r2cm_parts(ms)
    op = Operator(ms)
    op.one = config.to_device(_tcm_one_body(ms) + one * f)
    A, hw_ms, cr = ms.target_mass, ms.hbar_omega, oscillator_b2(ms) * c * f
    D = grad_reduced_matrix(ms)
    for (ib, r0, r1, P), (_, _, _, R) in zip(scalar_product_blocks(ms, D, D, 1, op.layout), r1r2_blocks(ms, op.layout)):
        P = -hw_ms * P / A
        P[np.abs(P) <= 1e-7] = 0.0
        op.two.block(ib)[r0:r1] = config.to_device(P + R * cr)
    return op


def trel_masscorrection_op(ms):
    """Correction to Trel from the proton-neutron mass difference (imsrg_util::Trel_Masscorrection_Op)."""
    m_avg = 0.5 * (M_PROTON + M_NEUTRON)
    A = int(ms.target_mass)
    Z = int(ms.target_Z)
    N = A - Z
    m = np.where(ms.tz2 == -1, M_PROTON, M_NEUTRON)
    correction = config.to_device((m_avg - m) / m)
    CM_correction = A * m_avg / (Z * M_PROTON + N * M_NEUTRON) - 1
    op = tcm_op(ms)
    op *= -CM_correction
    op.one += kinetic_energy_op(ms).one * correction[:, None]
    return op


# ---------------------------------------------------------------- angular momentum / isospin
def _diag_blocks(op, fill):
    """Set the diagonal of every (ch, ch) block to fill(tbc) (a vector over kets)."""
    data = np.zeros(op.layout.size)
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        if chb != chk:
            continue
        tbc = op.ms.channels[chb]
        nk = tbc.nkets
        off = op.layout.offsets[ib]
        blk = data[off:off + nk * nk].reshape(nk, nk)
        blk[np.arange(nk), np.arange(nk)] = fill(tbc)
    return data


def j2_op(ms):
    """Total J^2 (imsrg_util::J2Op)."""
    op = Operator(ms, 0, 0, 0, 2)
    j = 0.5 * ms.j2
    op.one = config.to_device(np.diag(j * (j + 1)))
    jj = lambda p: 0.5 * ms.j2[p] * (0.5 * ms.j2[p] + 1)
    op.two.data = config.to_device(_diag_blocks(op, lambda t: t.J * (t.J + 1) - jj(t.p) - jj(t.q)))
    return op


def _tz_flip(ms):
    return np.array([ms.get_orbit_index(int(ms.n[i]), int(ms.l[i]), int(ms.j2[i]), -int(ms.tz2[i])) for i in range(ms.norbits)])


def isospin2_op(ms):
    """Total T^2 (imsrg_util::Isospin2_Op)."""
    op = Operator(ms, 0, 0, 0, 2)
    op.one = config.to_device(np.diag(np.full(ms.norbits, 0.75)))
    data = _diag_blocks(op, lambda t: abs(t.Tz) - 0.5)
    flip = _tz_flip(ms)
    for ib, (chb, chk) in enumerate(op.layout.blocks):
        tbc = ms.channels[chb]
        if chb != chk or tbc.Tz != 0:
            continue
        nk = tbc.nkets
        abar, bbar = flip[tbc.p], flip[tbc.q]
        iket = ms.ket_local[tbc.J, np.minimum(abar, bbar), np.maximum(abar, bbar)]
        ph = ms.pair_phase(tbc.J, abar, bbar)
        blk = data[op.layout.offsets[ib]:op.layout.offsets[ib] + nk * nk].reshape(nk, nk)
        np.add.at(blk, (np.arange(nk), iket), ph)
    op.two.data = config.to_device(data)
    return op


def tz_squared_op(ms):
    """Total Tz^2 (imsrg_util::TzSquared_Op)."""
    op = Operator(ms, 0, 0, 0, 2)
    op.one = config.to_device(np.diag(np.full(ms.norbits, 0.25)))
    op.two.data = config.to_device(_diag_blocks(op, lambda t: abs(t.Tz) - 0.5))
    return op
