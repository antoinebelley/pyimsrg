"""Operators by name (port of imsrg_util::OperatorFromString, imsrg_util.cc:56-541).

Names starting with 'M0nu' or 'DGT' (0vbb operators) are delegated to
``observables.m0nu.operator_from_string_0vbb``.
"""
import re
import time

from .. import config
from .basic import kinetic_energy_op, tcm_op, trel_op
from . import onebody as ob
from . import pv
from . import twobody_ops as tb

L_LIST = "spdfghijklmno"


def _target_AZ(ms):
    return int(ms.target_mass), int(ms.target_Z)


_FP_ATOMS = frozenset("0123456789abcdefABCDEFxX+-pP")
_STRTOD = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
                     r"|0[xX](?P<hex>(?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?\d+)?))")


def _istream(s, kind, default=None):
    """``std::istringstream(s) >> x`` for int/double x, with the libc++ num_get rules of the macOS imsrg++ build.

    Stage 2 collects the characters num_get accepts (for double: digits, a-f, x, p, signs only at the start or
    after the exponent letter, one '.' before the exponent) and the whole collected string must convert, else 0
    is stored: '20z' -> 20 but '20abc', '3.2a', '0.5f' -> 0 (libstdc++ builds would read 20, 3.2, 0.5 there).
    A blank string extracts nothing and leaves the C++ variable as it was: ``default``, or ValueError when
    imsrg++ leaves it uninitialized.
    """
    t = s.lstrip(" \t\n\v\f\r")
    if not t:
        if default is None:
            raise ValueError(f"cannot read a number from '{s}'")
        return default
    buf = ""
    if kind is int:
        for c in t:
            if not (c in "0123456789" or (not buf and c in "+-")):
                break
            buf += c
        return max(-2**31, min(2**31 - 1, int(buf))) if buf.lstrip("+-") else 0
    in_units, exp = True, "E"
    for c in t:
        if c == ".":
            if not in_units:
                break
            in_units = False
        elif c not in _FP_ATOMS:
            break
        elif c in "+-":
            if buf and buf[-1].upper() != exp.upper():
                break
        elif c in "xX":
            exp = "P"
        elif c.upper() == exp:
            exp, in_units = exp.lower(), False
        buf += c
    m = _STRTOD.fullmatch(buf)
    if m is None:
        return 0.0
    if m.group("hex") is None:
        return float(buf)
    try:
        return float.fromhex(buf)
    except OverflowError:
        return float("-inf") if buf[0] == "-" else float("inf")


def _string2qnumbers(s):
    """ModelSpace::String2Qnumbers: 'p0p3' -> (n, l, j2, tz2), same parsing (and quirks) as imsrg++."""
    tz2 = -1 if s[:1] == "p" else 1
    try:
        n = _istream(s[1:3], int)
    except ValueError:
        n = 0
    l = L_LIST.index(s[2]) if len(s) > 2 and s[2] in L_LIST else len(L_LIST)
    try:
        j2 = _istream(s[3:], int)
    except ValueError:
        j2 = 0
    return n, l, j2, tz2


def _orbit_index(ms, s):
    i = ms.get_orbit_index(*_string2qnumbers(s))
    if i is None:
        raise ValueError(f"orbit '{s}' is not in the model space")
    return i


def _rp2(ms):
    return tb.rp2_corrected_op(ms, *_target_AZ(ms))


def _rn2(ms):
    return tb.rn2_corrected_op(ms, *_target_AZ(ms))


def _rm2(ms):
    return tb.rm2_corrected_op(ms, *_target_AZ(ms))


# exact names, in the order of the imsrg++ if-chain
SIMPLE = {
    "R2_p1": lambda ms: ob.r2_1body_op(ms, "proton"),
    "R2_p2": lambda ms: tb.r2_2body_op(ms, "proton"),
    "R2_n1": lambda ms: ob.r2_1body_op(ms, "neutron"),
    "R2_n2": lambda ms: tb.r2_2body_op(ms, "neutron"),
    "Rp2": _rp2,
    "Rn2": _rn2,
    "Rm2": _rm2,
    "Rm2lab": ob.rsquared_op,
    "ISM": lambda ms: ob.multipole_response_op(ms, 2, 0, 0),
    "IVM": lambda ms: ob.multipole_response_op(ms, 2, 0, 1),
    "ISQ": lambda ms: ob.multipole_response_op(ms, 2, 2, 0),
    "IVQ": lambda ms: ob.multipole_response_op(ms, 2, 2, 1),
    "ISO": lambda ms: ob.multipole_response_op(ms, 3, 3, 0),
    "IVO": lambda ms: ob.multipole_response_op(ms, 3, 3, 1),
    "IVD": lambda ms: ob.iv_dipole_op(ms, 1, 1),
    "E0": ob.e0_op,
    **{f"E{L}": (lambda L: lambda ms: ob.electric_multipole_op(ms, L))(L) for L in range(1, 7)},
    "nE2": lambda ms: ob.electric_multipole_op(ms, 2, "neutron"),
    **{f"M{L}": (lambda L: lambda ms: ob.magnetic_multipole_op(ms, L))(L) for L in range(1, 6)},
    "M1p": lambda ms: ob.magnetic_multipole_op(ms, 1, "proton"),
    "M1n": lambda ms: ob.magnetic_multipole_op(ms, 1, "neutron"),
    "M1S": lambda ms: ob.magnetic_multipole_op(ms, 1, "spin"),
    "M1L": lambda ms: ob.magnetic_multipole_op(ms, 1, "orbit"),
    "Fermi": ob.allowed_fermi_op,
    "GamowTeller": ob.allowed_gamow_teller_op,
    "J2": tb.j2_op,
    "Iso2": tb.isospin2_op,
    "Tz2": tb.tz_squared_op,
    "R2CM": tb.r2cm_op,
    "Trel": trel_op,
    "TCM": tcm_op,
    "Tlab": kinetic_energy_op,
    "TrelMassCorrection": tb.trel_masscorrection_op,
    "Rso": ob.rp_spin_orbit_correction,
    "Sigma": ob.sigma_op,
    "Sigma_p": lambda ms: ob.sigma_op(ms, "proton"),
    "Sigma_n": lambda ms: ob.sigma_op(ms, "neutron"),
    "OccRef": ob.number_op_ref,
    "LdotS": ob.ldots_op,
    "Anapole": pv.anapole_moment,
    "AnapoleAxial": lambda ms: pv.anapole_moment_axial(ms, "both"),
    "AnapoleAxial_p": lambda ms: pv.anapole_moment_axial(ms, "proton"),
    "AnapoleAxial_n": lambda ms: pv.anapole_moment_axial(ms, "neutron"),
}


def _hcm(ms, args):
    hw = _istream(args[0], float, ms.hbar_omega) if args else ms.hbar_omega
    config.log(f"Calling HCM with hw = {hw:g} target mass = {int(ms.target_mass)}")
    return tb.hcm_op(ms, hw)


def _vcm(ms, args):
    return tb.vcm_op(ms, _istream(args[0], float, ms.hbar_omega) if args else ms.hbar_omega)


def _rp2z(ms, args):
    return tb.rp2_corrected_op(ms, int(ms.target_mass), _istream(args[0], int))


def _rp2az(ms, args):
    return tb.rp2_corrected_op(ms, _istream(args[0], int), _istream(args[1], int))


def _rn2z(ms, args):
    return tb.rn2_corrected_op(ms, int(ms.target_mass), _istream(args[0], int))


def _isd(ms, args):
    return ob.is_dipole_op(ms, 3, 1, _istream(args[0], float))


def _oneocc(ms, args):
    i = _orbit_index(ms, args[0])
    return ob.number_op(ms, int(ms.n[i]), int(ms.l[i]), int(ms.j2[i]), int(ms.tz2[i]))


def _allocc(ms, args):
    # as in imsrg++ the orbit string is "0" + argument (so the argument is e.g. 'pp3' -> tz from '0')
    i = _orbit_index(ms, "0" + args[0])
    return ob.number_op_alln(ms, int(ms.l[i]), int(ms.j2[i]), int(ms.tz2[i]))


def _obd(ms, args):
    return ob.one_body_density(ms, _orbit_index(ms, args[0]), _orbit_index(ms, args[1]))


def _f(args, i=0):
    return _istream(args[i], float)


# names of the form <prefix>_<args...>: prefix -> (number of required arguments, builder(ms, args))
PREFIXED = {
    "ISD": (1, _isd),          # ISD_<Rms>
    "HCM": (0, _hcm),          # HCM or HCM_<hw>
    "VCM": (0, _vcm),          # VCM or VCM_<hw>
    "Rp2Z": (1, _rp2z),        # Rp2Z_<Z>
    "Rp2AZ": (2, _rp2az),      # Rp2AZ_<A>_<Z>
    "Rn2Z": (1, _rn2z),        # Rn2Z_<Z>
    "OneOcc": (1, _oneocc),    # OneOcc_<orbit>, e.g. OneOcc_p0p3
    "AllOcc": (1, _allocc),    # AllOcc_<lj>, e.g. AllOcc_pp3
    "OBD": (2, _obd),          # OBD_<orbit>_<orbit>
    "rhop": (1, lambda ms, a: ob.density_at_r(ms, _f(a), "proton")),          # rhop_<r in fm>
    "rhon": (1, lambda ms, a: ob.density_at_r(ms, _f(a), "neutron")),
    "rhocentralp": (1, lambda ms, a: ob.central_density(ms, _f(a), "proton")),  # rhocentralp_<rmax in fm>
    "rhocentraln": (1, lambda ms, a: ob.central_density(ms, _f(a), "neutron")),
    "FFp": (1, lambda ms, a: ob.formfactor_at_q(ms, _f(a), "proton")),         # FFp_<q in fm^-1>
    "FFn": (1, lambda ms, a: ob.formfactor_at_q(ms, _f(a), "neutron")),
    "protonFBC": (1, lambda ms, a: ob.fourier_bessel_coeff(ms, _istream(a[0], int), 8.0, ms.proton_orbits)),
    "neutronFBC": (1, lambda ms, a: ob.fourier_bessel_coeff(ms, _istream(a[0], int), 8.0, ms.neutron_orbits)),
    "VWS": (3, lambda ms, a: ob.woods_saxon_1b(ms, _f(a, 0), _f(a, 1), _f(a, 2))),  # VWS_<V0>_<R0>_<a0>
    "HOtrap": (1, lambda ms, a: ob.ho_trap(ms, _f(a))),                        # HOtrap_<hw_trap>
    "Schiff": (1, lambda ms, a: pv.schiff_op(ms, _f(a))),                      # Schiff_<Rms in fm>
    # VPT_<alpha0>_<alpha1>_<alpha2>: P- and T-violating pion exchange (extra arguments are ignored)
    "VPT": (3, lambda ms, a: pv.tviolating_potential_op(ms, [_f(a, i) for i in range(3)])),
}


def supported_names():
    return sorted(SIMPLE) + [f"{k}_..." for k in PREFIXED] + ["M0nu*", "DGT*"]


def operator_from_string(ms, name):
    """Build a pre-coded operator by name (imsrg_util::OperatorFromString)."""
    t0 = time.time()
    split = name.split("_")
    if name in SIMPLE:
        op = SIMPLE[name](ms)
    elif split[0] in PREFIXED:
        nargs, build = PREFIXED[split[0]]
        if len(split) - 1 < nargs:
            raise ValueError(f"operator '{name}': '{split[0]}' needs {nargs} '_'-separated argument(s)")
        op = build(ms, split[1:])
    elif name.startswith("M0nu") or name.startswith("DGT"):
        try:
            from .m0nu import operator_from_string_0vbb
        except ModuleNotFoundError as e:
            if e.name != __package__ + ".m0nu":
                raise
            raise ValueError(f"operator '{name}': the 0vbb operators (observables/m0nu.py) are not available") from None
        op = operator_from_string_0vbb(ms, name)
        if op is None:
            raise ValueError(f"Unknown 0vbb operator '{name}'")
    else:
        raise ValueError(f"Unknown operator '{name}'. Supported names: {', '.join(supported_names())}")
    config.profiler.timer[name] += time.time() - t0
    return op
