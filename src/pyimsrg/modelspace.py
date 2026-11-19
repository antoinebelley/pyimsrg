"""Single-particle model space, two-body channels and lookup tables.

Port of imsrg++ ModelSpace.cc / TwoBodyChannel.cc.  Conventions are identical:

* Orbits are created in the order N=0..emax, l=N,N-2,..., j=l+1/2 then l-1/2,
  tz=-1 (proton) then +1 (neutron).  Protons have even indices.
* Two-body channel index ``ch = 6*J + 2*(Tz+1) + parity``.  Kets are pairs
  (p,q) with p<=q, ordered lexicographically, normalized and antisymmetrized.
  |pq J> = phase * |qp J> with phase = (-1)^(jp+jq+1+J) (includes fermion sign).
* Cross-coupled (Pandya) channels use the same index formula with
  Tz = |tz_p - tz_q|/2 and no Pauli restriction.

Hash maps in the C++ code are replaced by dense integer tables:
``ket_local[J, p, q]`` is the local index of the (unordered) pair {p,q} in the
channel it belongs to for that J (or -1).
"""
from dataclasses import dataclass
import re

import numpy as np

OCC_CUT = 1e-6

PERIODIC_TABLE = ["n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
                  "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
                  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
                  "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
                  "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
                  "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
                  "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"]

L_LABELS = "spdfghijklmno"

# Same table as ModelSpace::ValenceSpaces. First entry is the core.
VALENCE_SPACES = {
    "s-shell": ["vacuum", "p0s1", "n0s1"],
    "p-shell": ["He4", "p0p3", "n0p3", "p0p1", "n0p1"],
    "sp-shell": ["vacuum", "p0s1", "n0s1", "p0p3", "n0p3", "p0p1", "n0p1"],
    "spsd-shell": ["vacuum", "p0s1", "n0s1", "p0p3", "n0p3", "p0p1", "n0p1", "p0d5", "n0d5", "p0d3", "n0d3", "p1s1", "n1s1"],
    "spsdpf-shell": ["vacuum", "p0s1", "n0s1", "p0p3", "n0p3", "p0p1", "n0p1", "p0d5", "n0d5", "p0d3", "n0d3", "p1s1", "n1s1",
                     "p0f7", "n0f7", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1"],
    "sd-shell": ["O16", "p0d5", "n0d5", "p0d3", "n0d3", "p1s1", "n1s1"],
    "psd-shell": ["He4", "p0p3", "n0p3", "p0p1", "n0p1", "p0d5", "n0d5", "p0d3", "n0d3", "p1s1", "n1s1"],
    "psdNR-shell": ["He10", "p0p3", "p0p1", "n0d5", "n0d3", "n1s1"],
    "psdPR-shell": ["O10", "n0p3", "n0p1", "p0d5", "p0d3", "p1s1"],
    "fp-shell": ["Ca40", "p0f7", "n0f7", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1"],
    "sdfp-shell": ["O16", "p0d5", "n0d5", "p0d3", "n0d3", "p1s1", "n1s1", "p0f7", "n0f7", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1"],
    "sdfpNR-shell": ["O28", "p0d5", "p0d3", "p1s1", "n0f7", "n0f5", "n1p3", "n1p1"],
    "sdfpPR-shell": ["Ca28", "n0d5", "n0d3", "n1s1", "p0f7", "p0f5", "p1p3", "p1p1"],
    "fpg9-shell": ["Ca40", "p0f7", "n0f7", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1", "p0g9", "n0g9"],
    "fpg9NR-shell": ["Ca40", "p0f7", "n0f7", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1", "n0g9"],
    "fpgdsNR-shell": ["Ca60", "p0f7", "p0f5", "p1p3", "p1p1", "n0g9", "n0g7", "n1d5", "n1d3", "n2s1"],
    "sd3f7p3-shell": ["Si28", "p0d3", "n0d3", "p1s1", "n1s1", "p0f7", "n0f7", "p1p3", "n1p3"],
    "gds-shell": ["Zr80", "p0g9", "n0g9", "p0g7", "n0g7", "p1d5", "n1d5", "p1d3", "n1d3", "p2s1", "n2s1"],
    "jj44": ["Ni56", "p0f5", "n0f5", "p1p3", "n1p3", "p1p1", "n1p1", "p0g9", "n0g9"],
    "jj45": ["Ni78", "p0f5", "p1p3", "p1p1", "p0g9", "n0g7", "n1d5", "n1d3", "n2s1", "n0h11"],
    "jj55": ["Sn100", "p0g7", "p1d5", "p1d3", "p2s1", "p0h11", "n0g7", "n1d5", "n1d3", "n2s1", "n0h11"],
    "jj56": ["Sn132", "p0g7", "p1d5", "p1d3", "p2s1", "p0h11", "n0h9", "n1f7", "n1f5", "n2p3", "n2p1", "n0i13"],
    "Ca28_sdSemiMagic-shell": ["Ca28", "n0d5", "n0d3", "n1s1"],
    "Ca40_fpg9SemiMagic-shell": ["Ca40", "n0f7", "n0f5", "n1p3", "n1p1", "n0g9"],
    "Ca40_fpSemiMagic-shell": ["Ca40", "n0f7", "n0f5", "n1p3", "n1p1"],
    "Ca70_fpProtonSemiMagic-shell": ["Ca70", "p0f7", "p0f5", "p1p3", "p1p1"],
    "pfhi13NR-shell": ["Pb164", "p2p3", "n2p3", "p2p1", "n2p1", "p1f5", "n1f5", "p1f7", "n1f7", "p0h9", "n0h9", "p0i13", "n0i13"],
    "pfhi13sdgij15NR-shell": ["Pb208", "p2p3", "n3s1", "p2p1", "n2d5", "p1f5", "n2d3", "p1f7", "n1g9", "p0h9", "n1g7", "p0i13", "n0i11", "n0j15"],
    "sdgh11pfhi13NR-shell": ["Sn132", "p0h11", "p0g7", "p1d5", "p1d3", "p2s1", "n2p3", "n2p1", "n1f5", "n1f7", "n0h9", "n0i13"],
    "sdgh11pfhi13NRfr-shell": ["Sn140", "p0h11", "p0g7", "p1d5", "p1d3", "p2s1", "n2p3", "n2p1", "n1f5", "n0h9", "n0i13"],
    "sdgh11sdgij15NR-shell": ["Sn176", "p0h11", "p0g7", "p1d5", "p1d3", "p2s1", "n3s1", "n2d5", "n2d3", "n1g9", "n1g7", "n0i11", "n0j15"],
    "Pb208sdgij15NRSemiMagic-shell": ["Pb208", "n3s1", "n2d5", "n2d3", "n1g9", "n1g7", "n0i11", "n0j15"],
    "Pb164pfhi13NRSemiMagic-shell": ["Pb164", "n2p3", "n2p1", "n1f5", "n1f7", "n0h9", "n0i13"],
    "pfhi13_ProtonSemiMagic": ["Pb208", "p2p3", "p2p1", "p1f5", "p1f7", "p0h9", "p0i13"],
    "sdgh11_ProtonSemiMagic": ["Sn176", "p0h11", "p0g7", "p1d5", "p1d3", "p2s1"],
    "pfhi13NR_NeutronSemiMagic": ["Sn132", "n2p3", "n2p1", "n1f5", "n1f7", "n0h9", "n0i13"],
    "sdgh11_NeutronSn100SemiMagic": ["Sn100", "n0h11", "n0g7", "n1d5", "n1d3", "n2s1"],
    "Zr68_pfg9_NeutronSemiMagic": ["Zr68", "n0g9", "n0f5", "n1p3", "n1p1"],
    "Zr90_sdg9_NeutronSemiMagic": ["Zr90", "n0h11", "n0g7", "n1d5", "n1d3", "n2s1"],
}


def get_AZ_from_string(s):
    """'O16' -> (16, 8); 'vacuum' -> (0, 0); 'mix_A4.5_Z2.5' -> (4.5, 2.5)."""
    if s == "vacuum":
        s = "n0"
    if "mix" in s:
        A = float(s[s.find("_A") + 2:s.find("_Z")])
        Z = float(s[s.find("_Z") + 2:])
        return A, Z
    m = re.match(r"([A-Za-z]+)(\d+)", s)
    if m is None or m.group(1) not in PERIODIC_TABLE:
        raise ValueError(f"Trouble parsing nucleus string '{s}'")
    return float(m.group(2)), float(PERIODIC_TABLE.index(m.group(1)))


def string_to_qnumbers(s):
    """'p0f7' -> (n=0, l=3, j2=7, tz2=-1)."""
    tz2 = -1 if s[0] == "p" else 1
    n = int(s[1])
    l = L_LABELS.index(s[2])
    j2 = int(s[3:])
    return (n, l, j2, tz2)


def orbit_label(n, l, j2, tz2):
    return f"{'p' if tz2 < 0 else 'n'}{n}{L_LABELS[l]}{j2}"


@dataclass
class Orbit:
    n: int
    l: int
    j2: int
    tz2: int
    occ: float
    cvq: int  # 0 core, 1 valence, 2 qspace
    index: int
    occ_nat: float = None

    @property
    def e(self):
        return 2 * self.n + self.l


class TwoBodyChannel:
    """Kets (p<=q) of one two-body channel, plus occupation / cvq classes."""

    def __init__(self, ch, J, parity, Tz, kets_p, kets_q, ms, cross_coupled=False):
        self.index = ch
        self.J, self.parity, self.Tz = J, parity, Tz
        self.p = kets_p
        self.q = kets_q
        self.cross_coupled = cross_coupled
        self.nkets = len(kets_p)

    def update_classes(self, ms):
        occ = ms.occ
        cvq = ms.cvq
        op, oq = occ[self.p], occ[self.q]
        hp, hq = op >= OCC_CUT, oq >= OCC_CUT
        self.kets_pp = np.nonzero(~hp & ~hq)[0]
        self.kets_hh = np.nonzero(hp & hq)[0]
        self.kets_ph = np.nonzero(hp ^ hq)[0]
        self.occ_hh = op[self.kets_hh] * oq[self.kets_hh]
        self.unocc_hh = (1 - op[self.kets_hh]) * (1 - oq[self.kets_hh])
        self.occ_ph = op[self.kets_ph] * oq[self.kets_ph]
        self.unocc_ph = (1 - op[self.kets_ph]) * (1 - oq[self.kets_ph])
        cp, cq = cvq[self.p], cvq[self.q]
        self.kets_cc = np.nonzero(cp + cq == 0)[0]
        self.kets_vc = np.nonzero(cp + cq == 1)[0]
        self.kets_qc = np.nonzero(np.abs(cp - cq) == 2)[0]
        self.kets_vv = np.nonzero(cp * cq == 1)[0]
        self.kets_qv = np.nonzero(cp + cq == 3)[0]
        self.kets_qq = np.nonzero(cp + cq == 4)[0]
        # weights used by the pp/hh ladder (same values as Ket_unocc_*/Ket_occ_hh)
        w_pp = np.ones(self.nkets)
        w_pp[self.kets_hh] = self.unocc_hh
        w_pp[self.kets_ph] = self.unocc_ph
        w_hh = np.zeros(self.nkets)
        w_hh[self.kets_hh] = self.occ_hh
        self.w_pp = w_pp
        self.w_hh = w_hh

    def __repr__(self):
        return f"TwoBodyChannel(ch={self.index}, J={self.J}, p={self.parity}, Tz={self.Tz}, nkets={self.nkets})"


def channel_index(J, parity, Tz):
    return 6 * J + 2 * (Tz + 1) + parity


def unpack_channel_index(ch):
    return ch // 6, ch % 2, (ch % 6) // 2 - 1


class ModelSpace:
    """Harmonic-oscillator single-particle space with reference, core and valence orbits.

    Parameters mirror ``ModelSpace(emax, reference, valence)`` in imsrg++.
    ``valence`` may be a named space ('sd-shell'), a comma separated list
    ('O16,p0d5,n0d5,...'), '0hw-shell', 'jj-shell', 'FCI', or a nucleus name for
    single-reference calculations.
    """

    def __init__(self, emax, reference, valence=None, e3max=None, lmax=None, hw=20.0, emax_unocc=None):
        self.emax = emax
        self.e2max = 2 * emax
        self.e3max = e3max if e3max is not None else min(14, 3 * emax)
        self.lmax = emax if lmax is None else min(lmax, emax)
        self.emax_unocc = emax if emax_unocc is None else emax_unocc
        self.hbar_omega = hw
        self.target_mass = None
        self.target_Z = None
        self.cache = {}           # structure-only caches (layouts, index tables)
        self.occ_cache = {}       # caches that depend on occupations
        if valence is None:
            if reference in VALENCE_SPACES:
                valence = reference
                reference = VALENCE_SPACES[reference][0]
            else:
                valence = reference
        self.reference_string = reference
        self.valence_string = valence
        self._init_from_strings(reference, valence)

    # ------------------------------------------------------------------ setup
    def get_orbits_AZ(self, A, Z, valence_list=()):
        """Fill orbits in naive shell-model order (ModelSpace::GetOrbitsAZ)."""
        zz = nn = 0.0
        holes = {}
        for N in range(self.emax + 1):
            for g in range(2 * N + 1, -2 * N - 1, -4):
                j2 = abs(g)
                l = (j2 + 1) // 2 if g < 0 else (j2 - 1) // 2
                n = (N - l) // 2
                if zz < Z and (n, l, j2, -1) not in valence_list:
                    dz = min(Z - zz, j2 + 1.0)
                    holes[(n, l, j2, -1)] = dz / (j2 + 1.0)
                    zz += dz
                if nn < A - Z and (n, l, j2, 1) not in valence_list:
                    dn = min(A - Z - nn, j2 + 1.0)
                    holes[(n, l, j2, 1)] = dn / (j2 + 1.0)
                    nn += dn
                if zz == Z and nn == A - Z:
                    return holes
        print(f"Trouble! Model space not big enough to fill A={A} Z={Z} emax={self.emax}")
        return holes

    def _get_0hw_space(self, Aref, Zref):
        Aref, Zref = int(Aref), int(Zref)
        Nref = Aref - Zref
        op = on = 0
        while (op + 1) * (op + 2) * (op + 3) // 3 <= Zref:
            op += 1
        while (on + 1) * (on + 2) * (on + 3) // 3 <= Nref:
            on += 1
        Zc = op * (op + 1) * (op + 2) // 3
        Nc = on * (on + 1) * (on + 2) // 3
        core = set(self.get_orbits_AZ(Zc + Nc, Zc).keys())
        val = set()
        if Zref > Zc:
            for L in range(op, -1, -2):
                for j2 in range(2 * L + 1, max(2 * L - 2, 0), -2):
                    val.add(((op - L) // 2, L, j2, -1))
        if Nref > Nc:
            for L in range(on, -1, -2):
                for j2 in range(2 * L + 1, max(2 * L - 2, 0), -2):
                    val.add(((on - L) // 2, L, j2, 1))
        return core, val

    def _get_jj_space(self, Aref, Zref):
        Aref, Zref = int(Aref), int(Zref)
        Nref = Aref - Zref
        magic = [2, 6, 14, 28, 50, 82, 126, 184, 258]
        iZ = iN = 0
        while Zref >= magic[iZ]:
            iZ += 1
        while Nref >= magic[iN]:
            iN += 1
        iZ -= 1
        iN -= 1
        Zc, Nc = magic[iZ], magic[iN]
        core = set(self.get_orbits_AZ(Zc + Nc, Zc).keys())
        val = set()
        for (iX, Xref, Xc, tz) in ((iZ, Zref, Zc, -1), (iN, Nref, Nc, 1)):
            if Xref > Xc:
                for L in range(iX, -1, -2):
                    for j2 in range(2 * L + 1, max(2 * L - 2, 0), -2):
                        if j2 == 2 * iX + 1:
                            val.add((0, L + 1, j2 + 2, tz))
                        else:
                            val.add(((iX - L) // 2, L, j2, tz))
        return core, val

    def _init_from_strings(self, reference, valence):
        self.Aref, self.Zref = get_AZ_from_string(reference)
        hole_list = self.get_orbits_AZ(self.Aref, self.Zref)
        core_list, valence_list = set(), set()
        if valence == "0hw-shell":
            core_list, valence_list = self._get_0hw_space(self.Aref, self.Zref)
        elif valence == "jj-shell":
            core_list, valence_list = self._get_jj_space(self.Aref, self.Zref)
        elif "," in valence:
            parts = valence.split(",")
            Ac, Zc = get_AZ_from_string(parts[0])
            valence_list = {string_to_qnumbers(s) for s in parts[1:] if s}
            core_list = set(self.get_orbits_AZ(Ac, Zc, valence_list).keys())
        elif "FCI" in valence:
            for N in range(self.emax + 1):
                for l in range(N, -1, -2):
                    if l > self.lmax:
                        continue
                    n = (N - l) // 2
                    for j2 in (2 * l + 1, 2 * l - 1):
                        if j2 <= 0:
                            continue
                        for tz in (-1, 1):
                            valence_list.add((n, l, j2, tz))
        else:
            if valence in VALENCE_SPACES:
                core_str = VALENCE_SPACES[valence][0]
                valence_list = {string_to_qnumbers(s) for s in VALENCE_SPACES[valence][1:]}
            else:
                core_str = valence
            Ac, Zc = get_AZ_from_string(core_str)
            core_list = set(self.get_orbits_AZ(Ac, Zc).keys())
        self.init(hole_list, core_list, valence_list)

    def init(self, hole_list, core_list, valence_list):
        """ModelSpace::Init(map, set, set): build orbits, kets and channels."""
        for c in core_list:
            if c in valence_list:
                print(f"!!! ModelSpace::Init : orbit {c} is in both core and valence spaces.")
        # hole_quantum_numbers of ModelSpace::SetEmaxUnocc: every (l, j=l+-1/2) up to l = max hole l + 2
        max_l = max((qn[1] for qn in hole_list), default=-1)
        hole_qn = {(l, j2) for l in range(min(self.emax, max_l + 2) + 1) for j2 in (2 * l + 1, 2 * l - 1) if j2 > 0}
        orbits = []
        for N in range(self.emax + 1):
            for l in range(N, -1, -2):
                if l > self.lmax:
                    continue
                n = (N - l) // 2
                for j2 in (2 * l + 1, 2 * l - 1):
                    if j2 <= 0:
                        continue
                    for tz in (-1, 1):
                        if (2 * n + l) > self.emax_unocc and (l, j2) not in hole_qn:
                            continue
                        occ = hole_list.get((n, l, j2, tz), 0.0)
                        cvq = 2
                        if (n, l, j2, tz) in core_list:
                            cvq = 0
                        elif (n, l, j2, tz) in valence_list:
                            cvq = 1
                        orbits.append(Orbit(n, l, j2, tz, float(occ), cvq, len(orbits)))
        self.orbits = orbits
        self._build_structure()
        self._set_occupations()

    def _build_structure(self):
        """Everything that depends on the orbit list only (not on occupations)."""
        orbits = self.orbits
        self.norbits = norb = len(orbits)
        self.n = np.array([o.n for o in orbits], dtype=np.int64)
        self.l = np.array([o.l for o in orbits], dtype=np.int64)
        self.j2 = np.array([o.j2 for o in orbits], dtype=np.int64)
        self.tz2 = np.array([o.tz2 for o in orbits], dtype=np.int64)
        self.e = 2 * self.n + self.l
        self.orbit_lookup = {(o.n, o.l, o.j2, o.tz2): o.index for o in orbits}
        self.one_body_jmax = int(self.j2.max())
        self.Jmax = self.one_body_jmax  # largest two-body J allowed in channel indexing
        self.n_channels = 6 * (self.Jmax + 1)
        self.proton_orbits = [o.index for o in orbits if o.tz2 < 0]
        self.neutron_orbits = [o.index for o in orbits if o.tz2 > 0]
        self.all_orbits = list(range(norb))
        # one-body channels (l, j2, tz2) -> orbits, for Hamiltonian-like operators
        self.one_body_channels = {}
        for o in orbits:
            self.one_body_channels.setdefault((o.l, o.j2, o.tz2), []).append(o.index)
        # kappa[i] = index of the one-body channel of orbit i
        keys = sorted(self.one_body_channels)
        self.obc_keys = keys
        self.kappa = np.zeros(norb, dtype=np.int64)
        for ik, k in enumerate(keys):
            for i in self.one_body_channels[k]:
                self.kappa[i] = ik

        # ---- two-body channels
        P, Q = np.triu_indices(norb)  # p<=q, lexicographic = global ket order
        jp, jq = self.j2[P], self.j2[Q]
        par = (self.l[P] + self.l[Q]) % 2
        Tz = (self.tz2[P] + self.tz2[Q]) // 2
        Tz_cc = np.abs(self.tz2[P] - self.tz2[Q]) // 2
        Jmax = self.Jmax
        self.ket_local = -np.ones((Jmax + 1, norb, norb), dtype=np.int64)
        self.cc_local = -np.ones((Jmax + 1, norb, norb), dtype=np.int64)
        self.channels = []
        self.cc_channels = []
        for ch in range(self.n_channels):
            J, parity, tz = unpack_channel_index(ch)
            ok = (par == parity) & (2 * J <= jp + jq) & (np.abs(jp - jq) <= 2 * J)
            sel = ok & (Tz == tz) & ~((P == Q) & (J % 2 == 1))
            idx = np.nonzero(sel)[0]
            tbc = TwoBodyChannel(ch, J, parity, tz, P[idx], Q[idx], self)
            self.channels.append(tbc)
            if len(idx):
                loc = np.arange(len(idx))
                self.ket_local[J, P[idx], Q[idx]] = loc
                self.ket_local[J, Q[idx], P[idx]] = loc
            sel_cc = ok & (Tz_cc == tz)
            idx = np.nonzero(sel_cc)[0]
            tbc_cc = TwoBodyChannel(ch, J, parity, tz, P[idx], Q[idx], self, cross_coupled=True)
            self.cc_channels.append(tbc_cc)
            if len(idx):
                loc = np.arange(len(idx))
                self.cc_local[J, P[idx], Q[idx]] = loc
                offdiag = P[idx] != Q[idx]
                self.cc_local[J, Q[idx][offdiag], P[idx][offdiag]] = loc[offdiag] + len(idx)
        self.sorted_channels = [c.index for c in sorted(self.channels, key=lambda c: -c.nkets) if c.nkets > 0]
        self.sorted_cc_channels = [c.index for c in sorted(self.cc_channels, key=lambda c: -c.nkets) if c.nkets > 0]
        self.cache = {}

    def _set_occupations(self):
        """Everything that depends on occupations and the core/valence partition."""
        orbits = self.orbits
        self.occ = np.array([o.occ for o in orbits], dtype=np.float64)
        self.cvq = np.array([o.cvq for o in orbits], dtype=np.int64)
        self.holes = [o.index for o in orbits if o.occ >= OCC_CUT]
        self.particles = [o.index for o in orbits if o.occ < OCC_CUT]
        self.core = [o.index for o in orbits if o.cvq == 0]
        self.valence = [o.index for o in orbits if o.cvq == 1]
        self.qspace = [o.index for o in orbits if o.cvq == 2]
        for tbc in self.channels:
            tbc.update_classes(self)
        for tbc in self.cc_channels:
            tbc.update_classes(self)
        self.Aref = self.count_in_set(self.holes, True)
        self.Zref = self.count_in_set([h for h in self.holes if self.tz2[h] < 0], True)
        self.Acore = self.count_in_set(self.core, False)
        self.Zcore = self.count_in_set([c for c in self.core if self.tz2[c] < 0], False)
        # As in ModelSpace::Init, (re)initializing resets the target mass/charge to the reference.
        self.target_mass = int(self.Aref)
        self.target_Z = int(self.Zref)
        self.occ_cache = {}

    def count_in_set(self, orbs, occupation_weights):
        return float(sum((self.j2[i] + 1) * (self.occ[i] if occupation_weights else 1.0) for i in orbs))

    # --------------------------------------------------------------- setters
    def set_target_mass(self, A):
        self.target_mass = A

    def set_target_Z(self, Z):
        self.target_Z = Z

    def set_reference_occupations(self, hole_map):
        """ModelSpace::SetReference(map<index,double>): holes become core, valence kept."""
        valence = set(self.valence)
        for o in self.orbits:
            if o.index in hole_map:
                o.occ = float(hole_map[o.index])
                o.cvq = 1 if o.index in valence else 0
            else:
                o.occ = 0.0
                o.cvq = 1 if o.index in valence else 2
        self._set_occupations()

    def set_reference_to_core(self):
        """ModelSpace::SetReference(core): reference = fully occupied core orbits."""
        self.set_reference_occupations({c: 1.0 for c in self.core})

    def copy(self):
        import copy as _copy
        new = _copy.copy(self)
        new.orbits = [Orbit(o.n, o.l, o.j2, o.tz2, o.occ, o.cvq, o.index, o.occ_nat) for o in self.orbits]
        new.channels = [_copy.copy(c) for c in self.channels]
        new.cc_channels = [_copy.copy(c) for c in self.cc_channels]
        new.occ_cache = {}
        new._set_occupations()
        return new

    # --------------------------------------------------------------- queries
    def get_orbit_index(self, n, l, j2, tz2):
        return self.orbit_lookup.get((n, l, j2, tz2), None)

    def get_orbit_index_from_string(self, s):
        return self.orbit_lookup.get(string_to_qnumbers(s), None)

    def orbit_label(self, i):
        o = self.orbits[i]
        return orbit_label(o.n, o.l, o.j2, o.tz2)

    def pair_channel(self, J, p, q):
        """Channel index for orbits p, q coupled to J (arrays allowed)."""
        par = (self.l[p] + self.l[q]) % 2
        Tz = (self.tz2[p] + self.tz2[q]) // 2
        return 6 * J + 2 * (Tz + 1) + par

    def pair_phase(self, J, p, q):
        """Phase to go from |pq J> with p>q to the stored |qp J>: (-1)^(jp+jq+1+J) if p>q else 1."""
        ph = np.where(((self.j2[p] + self.j2[q]) // 2 + 1 + J) % 2 == 0, 1.0, -1.0)
        return np.where(np.asarray(p) > np.asarray(q), ph, 1.0)

    def cc_pair_channel(self, J, p, q):
        par = (self.l[p] + self.l[q]) % 2
        Tz = np.abs(self.tz2[p] - self.tz2[q]) // 2
        return 6 * J + 2 * (Tz + 1) + par

    def one_body_partners(self, i, rank_J=0, rank_T=0, parity=0):
        """Orbits j such that <i|O|j> can be nonzero for an operator of the given rank (Operator::SetUpOneBodyChannels)."""
        return self.one_body_structure(rank_J, rank_T, parity)[i]

    def one_body_structure(self, rank_J=0, rank_T=0, parity=0):
        """List (per orbit i) of orbits b with OneBodyChannels[{l_i,j_i,tz_i}] containing b.

        Port of Operator::SetUpOneBodyChannels: for each orbit i we insert i into
        the channels (l, j2, tz2) reachable from i.  The partners of orbit p are
        then the orbits stored under p's quantum numbers.
        """
        key = ("obstruct", rank_J, rank_T, parity)
        if key in self.cache:
            return self.cache[key]
        chans = {}
        for o in self.orbits:
            lmin = max(o.l - rank_J - 1, 0)
            lmax = min(o.l + rank_J + 1, self.emax)
            for l in range(lmin, lmax + 1):
                if (l + o.l + parity) % 2:
                    continue
                j2min = max(abs(o.j2 - 2 * rank_J), 2 * l - 1)
                j2max = min(o.j2 + 2 * rank_J, 2 * l + 1)
                for j2 in range(j2min, j2max + 1, 2):
                    for tz2 in (-1, 1):
                        if abs(o.tz2 - tz2) == 2 * rank_T:
                            chans.setdefault((l, j2, tz2), set()).add(o.index)
        res = [sorted(chans.get((o.l, o.j2, o.tz2), ())) for o in self.orbits]
        self.cache[key] = res
        return res

    def one_body_mask(self, rank_J=0, rank_T=0, parity=0):
        """Boolean norb x norb mask of structurally allowed one-body elements."""
        key = ("obmask", rank_J, rank_T, parity)
        if key not in self.cache:
            m = np.zeros((self.norbits, self.norbits), dtype=bool)
            for i, partners in enumerate(self.one_body_structure(rank_J, rank_T, parity)):
                m[i, partners] = True
            self.cache[key] = m
        return self.cache[key]

    def __repr__(self):
        return (f"ModelSpace(emax={self.emax}, norbits={self.norbits}, Aref={self.Aref}, Zref={self.Zref}, "
                f"core={len(self.core)}, valence={len(self.valence)})")
