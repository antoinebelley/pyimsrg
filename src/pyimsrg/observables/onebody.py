"""One-body observables (ports of the corresponding imsrg_util functions).

Tensor operators hold reduced matrix elements <i||O||j> (Edmonds convention),
exactly as filled by imsrg++.  Everything here is setup-time numpy code.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.special import eval_genlaguerre, roots_laguerre

from .. import config
from ..angmom.wigner import phase, sixj, threej
from ..operator import Operator
from ..physconst import HBARC, M_NUCLEON, NEUTRON_SPIN_G, PI, PROTON_SPIN_G
from .ho import _norm, radial, radial_integral

PI_IMSRG = 3.1415926   # (sic) value hard coded in imsrg_util multipole operators


def oscillator_b2(ms):
    """b^2 = hbar/(m omega) in fm^2."""
    return HBARC * HBARC / M_NUCLEON / ms.hbar_omega


def orbit_list(ms, option):
    if option == "proton":
        return list(ms.proton_orbits)
    if option == "neutron":
        return list(ms.neutron_orbits)
    if option in ("matter", "both"):
        return list(range(ms.norbits))
    raise ValueError(f"bad option '{option}' (expected proton, neutron or matter)")


def _set_one(op, M):
    op.one = config.to_device(M)
    return op


def r2_onebody_matrix(ms, orbits):
    """<a| r^2 |b> / b^2 restricted to rows/cols in ``orbits`` (RSquaredOp / R2_1body_Op / E0Op loop)."""
    M = np.zeros((ms.norbits, ms.norbits))
    partners = ms.one_body_structure()
    n, l = ms.n, ms.l
    for a in orbits:
        na, la = int(n[a]), int(l[a])
        M[a, a] = 2 * na + la + 1.5
        for b in partners[a]:
            if b <= a:
                continue
            nb, lb = int(n[b]), int(l[b])
            if na == nb + 1:
                M[a, b] = -math.sqrt(na * (na + la + 0.5))
            elif na == nb - 1:
                M[a, b] = -math.sqrt(nb * (nb + lb + 0.5))
            M[b, a] = M[a, b]
    return M


def rsquared_op(ms):
    """sum_i r_i^2 in fm^2, one-body only (imsrg_util::RSquaredOp)."""
    return _set_one(Operator(ms), r2_onebody_matrix(ms, range(ms.norbits)) * oscillator_b2(ms))


def r2_1body_op(ms, option):
    """sum_{i in option} r_i^2 (imsrg_util::R2_1body_Op), option = proton / neutron / matter."""
    return _set_one(Operator(ms), r2_onebody_matrix(ms, orbit_list(ms, option)) * oscillator_b2(ms))


def e0_op(ms):
    """Electric monopole sum_p r_p^2 (imsrg_util::E0Op)."""
    return _set_one(Operator(ms), r2_onebody_matrix(ms, ms.proton_orbits) * (HBARC * HBARC / M_NUCLEON / ms.hbar_omega))


def rp_spin_orbit_matrix(ms):
    """One-body matrix of imsrg_util::RpSpinOrbitCorrection (mu_i - Q_i/2 version)."""
    M2 = M_NUCLEON * M_NUCLEON / (HBARC * HBARC)
    mup, mun = 2.793, -1.913
    M = np.zeros((ms.norbits, ms.norbits))
    for i in range(ms.norbits):
        l, j2 = int(ms.l[i]), int(ms.j2[i])
        mu_i = mup - 1. / 2 if ms.tz2[i] < 0 else mun
        kappa = l if j2 < 2 * l else -(l + 1)
        M[i, i] = -mu_i / M2 * (kappa + 1)
    return M


def rp_spin_orbit_correction(ms):
    """Spin-orbit correction to the point-proton radius (imsrg_util::RpSpinOrbitCorrection)."""
    return _set_one(Operator(ms), rp_spin_orbit_matrix(ms))


def ldots_op(ms):
    """sum_i l_i.s_i (imsrg_util::LdotS_Op)."""
    j = ms.j2 * 0.5
    l = ms.l
    return _set_one(Operator(ms), np.diag(0.5 * (j * (j + 1) - l * (l + 1) - 0.75)))


# ---------------------------------------------------------------- multipoles
def _ylm_factor(j2i, j2j, L):
    """(-1)^(jj+L-1/2) sqrt((2ji+1)(2jj+1)(2L+1)/4pi) (ji jj L; 1/2 -1/2 0), with imsrg++'s pi."""
    return (phase((j2j + 2 * L - 1) // 2) * math.sqrt((j2i + 1) * (j2j + 1) * (2 * L + 1) / 4. / PI_IMSRG)
            * float(threej(j2i / 2, j2j / 2, L, 0.5, -0.5, 0)))


def _fill_multipole(op, orbits, value):
    """Loop of the imsrg_util multipole operators: O(i,j) = value(i,j) for j>=i, O(j,i) = (-1)^(ji-jj) O(i,j)."""
    ms = op.ms
    M = np.zeros((ms.norbits, ms.norbits))
    partners = ms.one_body_structure(op.rank_J, 0, op.parity)
    for i in orbits:
        for j in partners[i]:
            if j < i:
                continue
            v = value(i, j)
            M[i, j] = v
            M[j, i] = phase((int(ms.j2[i]) - int(ms.j2[j])) // 2) * v
    return _set_one(op, M)


def electric_multipole_op(ms, L, option="proton"):
    """Reduced E_L in e fm^L, Suhonen (6.23) (imsrg_util::ElectricMultipoleOp / NeutronElectricMultipoleOp)."""
    op = Operator(ms, L, 0, L % 2, 2, reduced=True)
    bL = oscillator_b2(ms) ** (0.5 * L)
    n, l, j2 = ms.n, ms.l, ms.j2

    def val(i, j):
        r = radial_integral(int(n[i]), int(l[i]), int(n[j]), int(l[j]), L) * bL
        return _ylm_factor(int(j2[i]), int(j2[j]), L) * r
    return _fill_multipole(op, orbit_list(ms, option), val)


def magnetic_multipole_op(ms, L, pn="both"):
    """Reduced M_L in mu_N fm^(L-1), Suhonen (6.24) (imsrg_util::MagneticMultipoleOp_pn).

    pn: both / proton / neutron, or a string containing 'spin' or 'orbit' for the g_s / g_l pieces only.
    """
    bL = oscillator_b2(ms) ** (0.5 * (L - 1))
    op = Operator(ms, L, 0, (L + 1) % 2, 2, reduced=True)
    if L < 1:
        return op
    spin = "orbit" not in pn
    orbit = "spin" not in pn
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    orbits = [i for i in range(ms.norbits)
              if not (pn == "proton" and tz2[i] > 0) and not (pn == "neutron" and tz2[i] < 0)]

    def val(i, j):
        gl = (1.0 if tz2[i] < 0 else 0.0) if orbit else 0.0
        gs = (PROTON_SPIN_G if tz2[i] < 0 else NEUTRON_SPIN_G) if spin else 0.0
        ji, jj = 0.5 * j2[i], 0.5 * j2[j]
        r = radial_integral(int(n[i]), int(l[i]), int(n[j]), int(l[j]), L - 1) * bL
        kappa = (phase(int(l[i]) + (int(j2[i]) + 1) // 2) * (ji + 0.5)
                 + phase(int(l[j]) + (int(j2[j]) + 1) // 2) * (jj + 0.5))
        return (_ylm_factor(int(j2[i]), int(j2[j]), L) * (L - kappa) * (gl * (1 + kappa / (L + 1.)) - 0.5 * gs) * r)
    return _fill_multipole(op, orbits, val)


def multipole_response_op(ms, rL, YL, isospin):
    """r^rL Y_YL isoscalar (isospin=0) / isovector (isospin=1) response (imsrg_util::MultipoleResponseOp)."""
    op = Operator(ms, YL, 0, YL % 2, 2, reduced=True)
    bL = oscillator_b2(ms) ** (0.5 * rL)
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2

    def val(i, j):
        v = _ylm_factor(int(j2[i]), int(j2[j]), YL) * radial_integral(int(n[i]), int(l[i]), int(n[j]), int(l[j]), rL) * bL
        if YL == 0:
            v = v * math.sqrt(4. * PI_IMSRG)
        return v * (float(tz2[i]) if isospin else 1.0)
    return _fill_multipole(op, range(ms.norbits), val)


def iv_dipole_op(ms, rL, YL):
    """Isovector dipole with recoil factor (imsrg_util::IVDipoleOp)."""
    op = Operator(ms, YL, 0, YL % 2, 2, reduced=True)
    bL = oscillator_b2(ms) ** (0.5 * rL)
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    ZoverA = int(ms.target_Z) * 1.0 / int(ms.target_mass)

    def val(i, j):
        v = _ylm_factor(int(j2[i]), int(j2[j]), YL) * radial_integral(int(n[i]), int(l[i]), int(n[j]), int(l[j]), rL) * bL
        return v * (0.5 - tz2[i] * 0.5 - ZoverA)
    return _fill_multipole(op, range(ms.norbits), val)


def is_dipole_op(ms, rL, YL, Rms):
    """Isoscalar dipole r^3 Y1 - 5/3 Rms^2 r Y1 (imsrg_util::ISDipoleOp)."""
    op = Operator(ms, YL, 0, YL % 2, 2, reduced=True)
    bL = oscillator_b2(ms) ** (0.5 * rL)
    bLp = oscillator_b2(ms) ** (0.5 * 1)
    n, l, j2 = ms.n, ms.l, ms.j2

    def val(i, j):
        args = (int(n[i]), int(l[i]), int(n[j]), int(l[j]))
        r = radial_integral(*args, rL) * bL - 5.0 / 3.0 * (radial_integral(*args, 1) * bLp) * Rms * Rms
        return _ylm_factor(int(j2[i]), int(j2[j]), YL) * r
    return _fill_multipole(op, range(ms.norbits), val)


# ---------------------------------------------------------------- spin / isospin
def _sigma_reduced(l, j2i, j2j):
    """<l 1/2 ji || sigma || l 1/2 jj> as written in imsrg_util (sigma = 2s)."""
    return (2 * phase(l + (j2i + 3) // 2) * math.sqrt((j2i + 1) * (j2j + 1)) * math.sqrt(1.5)
            * sixj(0.5, 0.5, 1.0, j2j / 2., j2i / 2., l))


def allowed_fermi_op(ms):
    """Reduced <f||tau||i> (imsrg_util::AllowedFermi_Op): Operator(ms,0,1,0,2), reduced."""
    op = Operator(ms, 0, 1, 0, 2, reduced=True)
    M = np.zeros((ms.norbits, ms.norbits))
    for i in ms.proton_orbits:
        j = ms.get_orbit_index(int(ms.n[i]), int(ms.l[i]), int(ms.j2[i]), -int(ms.tz2[i]))
        if j is None:
            continue
        M[i, j] = math.sqrt(ms.j2[i] + 1)
        M[j, i] = M[i, j]
    return _set_one(op, M)


def allowed_gamow_teller_op(ms):
    """Reduced <f||sigma tau||i> without g_A (imsrg_util::AllowedGamowTeller_Op)."""
    op = Operator(ms, 1, 1, 0, 2, reduced=True)
    M = np.zeros((ms.norbits, ms.norbits))
    partners = ms.one_body_structure(1, 1, 0)
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    for i in range(ms.norbits):
        for j in partners[i]:
            if n[i] != n[j] or l[i] != l[j] or tz2[i] == tz2[j]:
                continue
            M[i, j] = _sigma_reduced(int(l[i]), int(j2[i]), int(j2[j]))
    return _set_one(op, M)


def sigma_op(ms, pn="both"):
    """Reduced Pauli spin <f||sigma||i> (imsrg_util::Sigma_Op_pn)."""
    op = Operator(ms, 1, 0, 0, 2, reduced=True)
    M = np.zeros((ms.norbits, ms.norbits))
    partners = ms.one_body_structure(1, 0, 0)
    n, l, j2, tz2 = ms.n, ms.l, ms.j2, ms.tz2
    for i in range(ms.norbits):
        if (pn == "proton" and tz2[i] > 0) or (pn == "neutron" and tz2[i] < 0):
            continue
        for j in partners[i]:
            if n[i] != n[j] or l[i] != l[j] or tz2[i] != tz2[j]:
                continue
            M[i, j] = _sigma_reduced(int(l[i]), int(j2[i]), int(j2[j]))
    return _set_one(op, M)


# ---------------------------------------------------------------- occupations
def number_op(ms, n, l, j2, tz2):
    """a+_i a_i for one orbit (imsrg_util::NumberOp)."""
    M = np.zeros((ms.norbits, ms.norbits))
    i = ms.get_orbit_index(n, l, j2, tz2)
    if i is None:
        raise ValueError(f"orbit (n={n}, l={l}, j2={j2}, tz2={tz2}) is not in the model space")
    M[i, i] = 1.0
    return _set_one(Operator(ms), M)


def number_op_alln(ms, l, j2, tz2):
    """Sum of number operators over n for fixed (l, j, tz) (imsrg_util::NumberOpAlln)."""
    M = np.zeros((ms.norbits, ms.norbits))
    for n in range(0, int((ms.emax - l) / 2) + 1):
        i = ms.get_orbit_index(n, l, j2, tz2)
        if i is not None:
            M[i, i] = 1.0
    return _set_one(Operator(ms), M)


def number_op_ref(ms):
    """1 on the diagonal for every hole orbit (imsrg_util::NumberOpRef)."""
    M = np.zeros((ms.norbits, ms.norbits))
    M[ms.holes, ms.holes] = 1.0
    return _set_one(Operator(ms), M)


def one_body_density(ms, i, j):
    """(a+_i a_j + a+_j a_i)/2 (imsrg_util::OneBodyDensity)."""
    M = np.zeros((ms.norbits, ms.norbits))
    M[i, j] += 0.5
    M[j, i] += 0.5
    return _set_one(Operator(ms), M)


# ---------------------------------------------------------------- radial densities / grids
def ho_radial_psi(ms, r, hw=None):
    """psi[i, :] = imsrg_util::HO_Radial_psi(n_i, l_i, hw, r) in fm^-3/2 (r in fm, array)."""
    hw = ms.hbar_omega if hw is None else hw
    b = math.sqrt(HBARC * HBARC / (hw * M_NUCLEON))
    r = np.atleast_1d(np.asarray(r, dtype=float))
    return np.array([radial(int(ms.n[i]), int(ms.l[i]), r / b) for i in range(ms.norbits)]) / b ** 1.5


def _scalar_partner_mask(ms, orbits):
    """mask[i, j] = True for i in orbits and j in OneBodyChannels[{l_i, j_i, tz_i}]."""
    mask = np.zeros((ms.norbits, ms.norbits), dtype=bool)
    partners = ms.one_body_structure()
    for i in orbits:
        mask[i, partners[i]] = True
    return mask


def _symmetric_from_mask(M, mask):
    """Keep M on mask and its transpose (the loops of imsrg++ set O(i,j) and O(j,i))."""
    return np.where(mask | mask.T, M, 0.0)


def density_at_r(ms, R, pn):
    """Point-nucleon density at radius R (fm^-3), one-body (imsrg_util::DensityAtR)."""
    psi = ho_radial_psi(ms, R)[:, 0]
    orbits = ms.proton_orbits if pn == "proton" else ms.neutron_orbits
    M = np.outer(psi, psi) / (4 * PI)
    return _set_one(Operator(ms, 0, 0, 0, 1), _symmetric_from_mask(M, _scalar_partner_mask(ms, orbits)))


def central_density(ms, rmax, pn):
    """Density averaged over a sphere of radius rmax ('rhocentralp_<rmax>' in OperatorFromString)."""
    npoints = 10
    dr = rmax / npoints
    wts = [(ip + 0.5) ** 2 for ip in range(npoints)]
    op = Operator(ms, 0, 0, 0, 1)
    for ip, w in enumerate(wts):
        op.one += w * density_at_r(ms, dr * (ip + 0.5), pn).one
    op /= sum(wts)
    return op


@lru_cache(maxsize=None)
def gauss_laguerre_200():
    """The 200-point Gauss-Laguerre table of imsrg++ (GaussLaguerre.hh): 11 significant digits, denormal weights zeroed."""
    x, w = roots_laguerre(200)
    x = np.array([float(f"{v:.10e}") for v in x])
    w = np.array([float(f"{v:.10e}") if v >= np.finfo(float).tiny else 0.0 for v in w])
    return x, w


def _bessel_j0(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def formfactor_at_q(ms, q, pn):
    """Point-nucleon form factor F(q) = int d^3r j0(qr) rho(r), q in fm^-1 (imsrg_util::FormfactorAtQ)."""
    bosc = HBARC / math.sqrt(M_NUCLEON * ms.hbar_omega)
    x, w = gauss_laguerre_200()
    wts = w * x * x * _bessel_j0(q * bosc * x)
    phi = np.array([_norm(int(ms.n[i]), int(ms.l[i])) * x ** int(ms.l[i]) * np.exp(-x * x * 0.5)
                    * eval_genlaguerre(int(ms.n[i]), int(ms.l[i]) + 0.5, x * x) for i in range(ms.norbits)])
    phi_w = np.array([_norm(int(ms.n[i]), int(ms.l[i])) * x ** int(ms.l[i]) * np.exp(-x * x * 0.5 + x)
                      * eval_genlaguerre(int(ms.n[i]), int(ms.l[i]) + 0.5, x * x) for i in range(ms.norbits)])
    M = (phi_w * wts) @ phi.T          # M[i, j] uses the e^{+x} factor on i, as imsrg++ does for i >= j
    orbits = ms.proton_orbits if pn == "proton" else ms.neutron_orbits
    mask = np.tril(_scalar_partner_mask(ms, orbits))
    M = np.where(mask, M, 0.0)
    return _set_one(Operator(ms, 0, 0, 0, 1), M + np.tril(M, -1).T)


def fourier_bessel_coeff(ms, nu, R, orbits):
    """Fourier-Bessel coefficient a_nu of the density in a box of radius R (imsrg_util::FourierBesselCoeff).

    Same 99-point quadrature as imsrg++, whose last 3/8-rule panel reads one point past the grid
    (r = R, where j0(nu pi) = 0); that point is taken as zero here.
    """
    npoints = 99
    dr = R / npoints
    Q = nu * PI / R
    r = np.arange(npoints) * dr
    wq = np.zeros(npoints + 1)
    wq[0] += 1.0
    wq[npoints - 1] += 1.0
    for i in range(1, npoints, 3):
        wq[i] += 3.0
        wq[i + 1] += 3.0
        wq[i + 2] += 2.0
    psi = ho_radial_psi(ms, r)
    M = (psi * (wq[:npoints] * r * r * _bessel_j0(Q * r))) @ psi.T * (3. / 8 * dr) * (Q * Q)
    mask = np.tril(_scalar_partner_mask(ms, orbits))
    M = np.where(mask, M, 0.0)
    return _set_one(Operator(ms, 0, 0, 0, 2), M + np.tril(M, -1).T)


def _potential_1b(ms, rgrid, V, dr):
    psi = ho_radial_psi(ms, rgrid)
    M = (psi * (V * rgrid * rgrid * dr)) @ psi.T
    return _set_one(Operator(ms, 0, 0, 0, 2), _symmetric_from_mask(M, _scalar_partner_mask(ms, range(ms.norbits))))


def woods_saxon_1b(ms, V0, R0, a0):
    """One-body Woods-Saxon potential V0 / (1 + exp((r-R0)/a0)) (imsrg_util::WoodsSaxon1b_Op)."""
    ngrid = 500
    dr = 3 * R0 / ngrid
    r = dr * np.arange(ngrid)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _potential_1b(ms, r, V0 / (1.0 + np.exp((r - R0) / np.float64(a0))), dr)


def ho_trap(ms, hw_trap):
    """One-body harmonic trap (1/2) m w_trap^2 r^2 (imsrg_util::HOtrap_Op); hw_trap <= 0 gives NaNs as in imsrg++."""
    ngrid = 500
    with np.errstate(divide="ignore", invalid="ignore"):
        bosc2 = HBARC * HBARC / np.float64(M_NUCLEON * hw_trap)
        dr = 4 * np.sqrt(bosc2) / ngrid
        r = dr * np.arange(ngrid)
        return _potential_1b(ms, r, 0.5 * r * r / bosc2 * hw_trap, dr)
