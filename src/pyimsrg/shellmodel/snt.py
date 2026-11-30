"""Reader of KSHELL .snt files: Hamiltonians and (tensor, isospin-changing) operators.

The matrix elements are kept in the conventions of the file (orbit indices from 1, protons first, normalized
antisymmetrized two-body states) and completed by hermiticity exactly as Operator._read_operator_snt of
mylib_python (Miyagi's toolkit, used with KSHELL):

* one-body line (a, b, v):  O_ab = v,  O_ba = (-1)^((j_b - j_a)/2) v  (times -1 for an anti-hermitian operator);
* two-body line (a, b, c, d, J_ab, J_cd, v) (or (a, b, c, d, J, v) for a scalar operator): the pairs are put in
  increasing order with the phase -(-1)^(j_a + j_b - J), and the hermitian partner gets (-1)^(J_cd - J_ab)
  (times -1 if anti-hermitian); a later line overwrites both.

Scalar files (rank_J = 0, parity +, rank_Z = 0) hold plain matrix elements (one-body O_ab, two-body V_J); all
the others hold reduced matrix elements with the Wigner-Eckart convention of imsrg++,
<J M| T^L_mu |J' M'> = <J' M' L mu | J M> / sqrt(2J + 1) <J || T^L || J'>.
"""
import math
import re


class Orbit:
    __slots__ = ("index", "n", "l", "j2", "tz")

    def __init__(self, index, n, l, j2, tz):
        self.index, self.n, self.l, self.j2, self.tz = index, n, l, j2, tz

    def __repr__(self):
        return f"Orbit({self.index}: n={self.n} l={self.l} j={self.j2}/2 tz={self.tz})"


_ZERO_RE = re.compile(r"zero[\s-]*body(?:\s+term)?\s*:?\s*([-+0-9.eEdD]+)", re.IGNORECASE)


class Snt:
    """Contents of a .snt file.

    orbits     list of Orbit (file order, index from 1); Zcore, Ncore the core;
    zero       zero-body term (from the comment line '! Zero body term: x', 0 if absent);
    one        {(a, b): value}, two {(a, b, c, d, J_ab, J_cd): value} with a <= b, c <= d (file indices);
    scalar     True for the 6-column (plain, scalar) two-body format;
    rank_J, parity (+1/-1), rank_Z, reduced, skew as given or deduced.
    """

    def __init__(self, filename, rank_J=0, parity=1, rank_Z=0, skew=False):
        self.filename = filename
        self.rank_J, self.parity, self.rank_Z = int(rank_J), int(parity), int(rank_Z)
        self.skew = bool(skew)
        self.zero = 0.0
        self.one = {}
        self.two = {}
        self.scalar = None
        self._read(filename)
        self.reduced = not (self.rank_J == 0 and self.parity == 1 and self.rank_Z == 0)

    # ------------------------------------------------------------------ reading
    def _read(self, filename):
        lines = []
        with open(filename) as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                if s.startswith("!") or s.startswith("#"):
                    m = _ZERO_RE.search(s)
                    if m:
                        self.zero = float(m.group(1).replace("d", "e").replace("D", "e"))
                    continue
                lines.append(s.split("!")[0].split())
        it = iter(lines)
        npo, nno, Zc, Nc = (int(x) for x in next(it)[:4])
        self.Zcore, self.Ncore = Zc, Nc
        self.orbits = []
        for k in range(npo + nno):
            d = next(it)
            self.orbits.append(Orbit(int(d[0]), int(d[1]), int(d[2]), int(d[3]), int(d[4])))
        if [o.index for o in self.orbits] != list(range(1, npo + nno + 1)):
            raise ValueError(f"{filename}: orbit indices must run from 1 to {npo + nno}")
        self.nproton_orbits, self.nneutron_orbits = npo, nno
        # one-body
        d = next(it)
        n1, method1 = int(d[0]), int(float(d[1]))
        if method1 not in (0,):
            raise NotImplementedError(f"{filename}: one-body method {method1} (only 0)")
        for _ in range(n1):
            d = next(it)
            self._set_one(int(d[0]), int(d[1]), float(d[2]))
        # two-body
        d = next(it)
        n2, method2 = int(d[0]), int(float(d[1]))
        self.tbme_method = method2
        self.tbme_A0, self.tbme_power = None, 0.0
        if method2 == 1:
            self.tbme_A0, self.tbme_power = float(d[2]), float(d[3])
        elif method2 != 0:
            raise NotImplementedError(f"{filename}: two-body method {method2} (only 0 and 1)")
        scale = 1.0
        for _ in range(n2):
            d = next(it)
            if len(d) == 6:
                a, b, c, e, J, v = int(d[0]), int(d[1]), int(d[2]), int(d[3]), int(d[4]), float(d[5])
                Jb = Jk = J
                fmt_scalar = True
            else:
                a, b, c, e, Jb, Jk, v = (int(d[0]), int(d[1]), int(d[2]), int(d[3]), int(d[4]), int(d[5]),
                                         float(d[6]))
                fmt_scalar = False
            if self.scalar is None:
                self.scalar = fmt_scalar
            self._set_two(a, b, c, e, Jb, Jk, v * scale)
        if self.scalar is None:
            self.scalar = (self.rank_J == 0 and self.parity == 1 and self.rank_Z == 0)

    def orbit(self, k):
        return self.orbits[k - 1]

    def _herm(self):
        return -1.0 if self.skew else 1.0

    def _set_one(self, a, b, v):
        oa, ob = self.orbit(a), self.orbit(b)
        self.one[(a, b)] = v
        self.one[(b, a)] = v * (-1) ** ((ob.j2 - oa.j2) // 2) * self._herm()

    def _pair(self, a, b, J):
        """(a', b', phase) with a' <= b' and |a b; J> = phase |a' b'; J>."""
        if a <= b:
            return a, b, 1.0
        oa, ob = self.orbit(a), self.orbit(b)
        return b, a, -((-1) ** ((oa.j2 + ob.j2) // 2 - J))

    def _set_two(self, a, b, c, d, Jb, Jk, v):
        a, b, pb = self._pair(a, b, Jb)
        c, d, pk = self._pair(c, d, Jk)
        v = v * pb * pk
        self.two[(a, b, c, d, Jb, Jk)] = v
        self.two[(c, d, a, b, Jk, Jb)] = v * (-1) ** (Jk - Jb) * self._herm()

    def tbme_scale(self, A):
        """Factor of the two-body matrix elements for mass number A (KSHELL method 1: (A/A0)^power)."""
        if self.tbme_method != 1:
            return 1.0
        if A is None:
            raise ValueError(f"{self.filename}: mass-dependent TBMEs (method 1) need the mass number A")
        return (A / self.tbme_A0) ** self.tbme_power

    # ------------------------------------------------------------------ helpers
    @property
    def proton_orbits(self):
        return [o for o in self.orbits if o.tz < 0]

    @property
    def neutron_orbits(self):
        return [o for o in self.orbits if o.tz > 0]

    def one_body_norm(self):
        return math.sqrt(sum(v * v for v in self.one.values()))

    def two_body_norm(self):
        return math.sqrt(sum(v * v for v in self.two.values()))
