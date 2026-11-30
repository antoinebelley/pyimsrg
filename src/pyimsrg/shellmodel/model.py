"""Shell-model diagonalization (M-scheme, J-projected Lanczos) and operator matrix elements.

    sm = ShellModel("usdb.snt", device="cuda")
    states = sm.solve("Ne20", "0+3,2+2")            # list of State: E (with the zero-body term), J, parity, n
    sm.matrix_element(op_snt, states_f[0], states_i[0])  # (zero, one, two) as kshell_toolkit

States are computed at M = J (J-projected Lanczos, as KSHELL) or, for a request '+n' without J, at the lowest
|M| without projection.
"""
import math
import re

import numpy as np
import torch

from .engine import Plan, _Cache, jplus_terms
from .lanczos import lanczos, random_start
from .mscheme import MSchemeOperator, split_terms
from .snt import Snt
from .space import Basis, MStates, SpeciesSpace

_ELEMENTS = ("n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb "
             "Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
             "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()


def parse_nucleus(name):
    """'Ne20' or '20Ne' -> (Z, A)."""
    m = re.fullmatch(r"([A-Za-z]+)(\d+)", name.strip()) or re.fullmatch(r"(\d+)([A-Za-z]+)", name.strip())
    if not m:
        raise ValueError(f"cannot parse the nucleus '{name}'")
    a, b = m.groups()
    el, A = (a, int(b)) if a.isalpha() else (b, int(a))
    el = el[0].upper() + el[1:].lower()
    return _ELEMENTS.index(el), A


def parse_states(spec):
    """KSHELL-like state list '0+3,2+1,1/2-2,+5' -> [(J2 or None, parity 0/1, n)]."""
    out = []
    for item in spec.replace(" ", "").split(","):
        if not item:
            continue
        m = re.fullmatch(r"(\d+(?:/2|\.5|\.0)?)?([+-])(\d+)", item)
        if not m:
            raise ValueError(f"cannot parse the state '{item}' (examples: 0+3, 1/2-2, 2.5+1, +5)")
        J, p, n = m.groups()
        if J is None:
            J2 = None
        elif J.endswith("/2"):
            J2 = int(J[:-2])
        else:
            J2 = int(round(2 * float(J)))
        out.append((J2, 0 if p == "+" else 1, int(n)))
    return out


def j_string(J2):
    return str(J2 // 2) if J2 % 2 == 0 else f"{J2}/2"


class State:
    """An eigenstate: nucleus (Z, N valence), energy (eigenvalue + zero-body term), J2, parity (0/1),
    n (order within its J^pi), M2 and the vector in its basis."""

    def __init__(self, Z, N, eigenvalue, zero, J2, parity, n, M2, vec, basis):
        self.Z, self.N = Z, N
        self.eigenvalue = float(eigenvalue)
        self.E = float(eigenvalue) + zero
        self.J2, self.parity, self.n, self.M2 = J2, parity, n, M2
        self.vec, self.basis = vec, basis

    @property
    def label(self):
        return f"{j_string(self.J2)}{'+-'[self.parity]}{self.n}"

    def __repr__(self):
        return f"State({self.label}, E={self.E:.6f})"


class ShellModel:
    """M-scheme shell model for the valence space and Hamiltonian of a .snt file."""

    def __init__(self, fn_snt, device="cpu", dtype=torch.float64, verbose=False, store_device=None,
                 hw_truncation=None, ph_truncation=None):
        """store_device: where the Lanczos vectors are kept (default: `device`; 'cpu' for the largest
        dimensions on a GPU).

        Truncations, as KSHELL (gen_partition.py) and kshell_toolkit:
          hw_truncation: max (or (min, max)) excitation in units of hw, sum of 2n+l of the particles above
                         the lowest configuration of the nucleus;
          ph_truncation: 'o1_o2_..._min_max-...': for each restriction, the total occupation of the listed
                         orbits (.snt indices, protons and neutrons together) between min and max."""
        self.device = torch.device(device)
        self.store_device = store_device
        self.hw_truncation, self.ph_truncation = hw_truncation, ph_truncation
        self.dtype = dtype
        self.verbose = verbose
        self.fn_snt = fn_snt
        self.H = Snt(fn_snt)
        self.pms = MStates(self.H.proton_orbits)
        self.nms = MStates(self.H.neutron_orbits)
        self._set_truncations(hw_truncation, ph_truncation)
        self._spaces, self._bases, self._plans = {}, {}, {}
        self._cache = _Cache()
        self._Hterms = {}
        self._jterms = {+1: jplus_terms(self.pms, self.nms, +1), -1: jplus_terms(self.pms, self.nms, -1)}

    # ------------------------------------------------------------------ truncations
    def _set_truncations(self, hw, ph):
        """self.trunc: list of (kind, orbit weights {index: w}, a, b); 'hw' windows are relative to the lowest
        configuration of each nucleus, 'ph' ones absolute."""
        self.trunc = []
        if hw is not None and hw != "":
            vals = [int(x) for x in str(hw).replace(",", " ").replace("_", " ").split()] \
                if isinstance(hw, (str, int, np.integer)) else [int(x) for x in hw]
            lo, hi = (0, vals[0]) if len(vals) == 1 else (vals[0], vals[1])
            self.trunc.append(("hw", {o.index: 2 * o.n + o.l for o in self.H.orbits}, lo, hi))
        if ph:
            for item in str(ph).split("-"):
                tok = [int(x) for x in item.split("_") if x != ""]
                if len(tok) < 3:
                    raise ValueError(f"particle-hole truncation '{item}': expected o1_..._min_max")
                w = {}
                for o in tok[:-2]:
                    if not 1 <= o <= len(self.H.orbits):
                        raise ValueError(f"particle-hole truncation '{item}': no orbit {o} in the .snt file")
                    w[o] = w.get(o, 0) + 1
                self.trunc.append(("ph", w, tok[-2], tok[-1]))
        self._weights = {sp: [np.array([t[1].get(int(o), 0) for o in ms.orbit], dtype=np.int64)
                              for t in self.trunc]
                         for sp, ms in (("p", self.pms), ("n", self.nms))}

    def windows(self, Zv, Nv):
        """[(lo, hi)] of the truncations for Zv protons and Nv neutrons."""
        out = []
        for i, (kind, _, a, b) in enumerate(self.trunc):
            if kind == "hw":
                low = (int(np.sort(self._weights["p"][i])[:Zv].sum()) + int(np.sort(self._weights["n"][i])[:Nv].sum()))
                out.append((low + a, low + b))
            else:
                out.append((a, b))
        return out

    # ------------------------------------------------------------------ spaces and bases
    def space(self, species, n, refined=True):
        """SpeciesSpace of n particles; refined: sectors carry the truncation sums (the intermediate spaces of
        the two-body terms are not refined)."""
        refined = refined and bool(self.trunc)
        key = (species, n, refined)
        if key not in self._spaces:
            w = self._weights[species] if refined else ()
            self._spaces[key] = SpeciesSpace(self.pms if species == "p" else self.nms, n, w)
        return self._spaces[key]

    def basis(self, Zv, Nv, M2, parity):
        key = (Zv, Nv, M2, parity)
        if key not in self._bases:
            self._bases[key] = Basis(self.space("p", Zv), self.space("n", Nv), M2, parity, self.windows(Zv, Nv))
        return self._bases[key]

    def valence(self, nucleus):
        Z, A = parse_nucleus(nucleus) if isinstance(nucleus, str) else nucleus
        Zv, Nv = Z - self.H.Zcore, A - Z - self.H.Ncore
        if Zv < 0 or Nv < 0 or Zv > self.pms.n or Nv > self.nms.n:
            raise ValueError(f"{nucleus}: {Zv} protons and {Nv} neutrons do not fit the valence space")
        return Zv, Nv

    def plan(self, name, terms, bk, bb):
        key = (name, id(bk), id(bb))
        if key not in self._plans:
            self._plans[key] = Plan(terms, bk, bb, self.space, self.device, self.dtype, self._cache)
        return self._plans[key]

    def mass(self, b):
        return self.H.Zcore + self.H.Ncore + b.Z + b.N

    def hamiltonian_terms(self, A):
        s = self.H.tbme_scale(A)
        if s not in self._Hterms:
            self._Hterms[s] = split_terms(MSchemeOperator(self.H, self.pms, self.nms, tbme_scale=s), 0)
        return self._Hterms[s]

    def apply_H(self, b, x):
        A = self.mass(b)
        return self.plan(("H", self.H.tbme_scale(A)), self.hamiltonian_terms(A), b, b).apply(x)

    # ------------------------------------------------------------------ angular momentum
    def raise_M(self, b, x, sign=+1):
        """J_+ x (sign +1) or J_- x (sign -1), in the basis with M2 + 2 sign (None if it is empty)."""
        bt = self.basis(b.Z, b.N, b.M2 + 2 * sign, b.parity)
        if bt.dim == 0:
            return bt, None
        name = "J+" if sign > 0 else "J-"
        return bt, self.plan(name, self._jterms[sign], b, bt).apply(x)

    def apply_J2(self, b, x):
        """J^2 x = J_- J_+ x + Jz (Jz + 1) x."""
        jz = b.M2 / 2
        out = x * (jz * (jz + 1))
        bt, y = self.raise_M(b, x, +1)
        if y is not None:
            _, z = self.raise_M(bt, y, -1)
            out = out + z
        return out

    def max_M2(self, Zv, Nv):
        def top(ms, n):
            return int(np.sort(ms.m2)[::-1][:n].sum()) if n else 0
        return top(self.pms, Zv) + top(self.nms, Nv)

    def max_M2_basis(self, b):
        """Largest 2M with states of the parity of b (with the truncations)."""
        M2 = self.max_M2(b.Z, b.N)
        while M2 > b.M2 and self.basis(b.Z, b.N, M2, b.parity).dim == 0:
            M2 -= 2
        return M2

    def projector(self, b, J2, tol=1e-13, max_iter=None):
        """P_J on the basis b with M = J (2M = b.M2 = J2): the states of J = M are the kernel of J_+, so
            P x = x - J_- y,   (J_+ J_-) y = J_+ x   on the basis with M + 1,
        solved by conjugate gradients (J_+ J_- is positive definite there with at most J_max - M distinct
        eigenvalues).  Stable for any J_max, unlike the product of (J^2 - J'(J'+1)) factors, whose
        intermediate vectors span many orders of magnitude."""
        if J2 != b.M2:
            raise ValueError("the J projection works at M = J")
        bt = self.basis(b.Z, b.N, b.M2 + 2, b.parity)
        if bt.dim == 0:
            return lambda x: x
        nmax = max_iter or (self.max_M2(b.Z, b.N) - b.M2) // 2 + 30

        def A(z):
            _, w = self.raise_M(bt, z, -1)
            return self.raise_M(b, w, +1)[1]

        def P(x):
            _, rhs = self.raise_M(b, x, +1)
            bn = float(torch.linalg.vector_norm(rhs))
            if bn <= 1e-300:
                return x
            y = torch.zeros_like(rhs)
            r = rhs.clone()
            d = r.clone()
            rr = float(torch.dot(r, r))
            for _ in range(nmax):
                Ad = A(d)
                alpha = rr / float(torch.dot(d, Ad))
                y.add_(d, alpha=alpha)
                r.sub_(Ad, alpha=alpha)
                rr_new = float(torch.dot(r, r))
                if rr_new ** 0.5 <= tol * bn:
                    break
                d.mul_(rr_new / rr).add_(r)
                rr = rr_new
            return x - self.raise_M(bt, y, -1)[1]
        return P

    def J2_expectation(self, b, x):
        return float(torch.dot(x, self.apply_J2(b, x)) / torch.dot(x, x))

    # ------------------------------------------------------------------ diagonalization
    def solve(self, nucleus, states, tol=1e-8, max_basis=None, max_iter=3000, seed=1):
        """Lowest states of `nucleus` ('Ne20' or (Z, A)) for a KSHELL-like request '0+3,2+2' or '+5'."""
        Zv, Nv = self.valence(nucleus)
        out = []
        for J2, par, n in parse_states(states) if isinstance(states, str) else states:
            out.extend(self.solve_jp(Zv, Nv, J2, par, n, tol=tol, max_basis=max_basis, max_iter=max_iter,
                                     seed=seed))
        return out

    def solve_jp(self, Zv, Nv, J2, parity, n, tol=1e-8, max_basis=None, max_iter=3000, seed=1):
        if J2 is None:
            M2 = (Zv + Nv) % 2
            project = None
        else:
            if (J2 - Zv - Nv) % 2:
                raise ValueError(f"2J = {J2} impossible for {Zv + Nv} particles")
            M2 = J2
        b = self.basis(Zv, Nv, M2, parity)
        if b.dim == 0:
            return []
        if J2 is not None:
            project = self.projector(b, J2)
        v0 = random_start(b.dim, self.device, self.dtype, seed)
        E, vecs, nmv = lanczos(lambda x: self.apply_H(b, x), v0, n, project=project, max_basis=max_basis,
                               tol=tol, max_iter=max_iter, verbose=self.verbose, store_device=self.store_device)
        states = []
        count = {}
        for e, v in zip(E, vecs):
            jj = self.J2_expectation(b, v)
            Jst2 = int(round(math.sqrt(1 + 4 * jj) - 1)) if J2 is None else J2
            count[Jst2] = count.get(Jst2, 0) + 1
            states.append(State(Zv, Nv, e, self.H.zero, Jst2, parity, count[Jst2], M2, v, b))
        if self.verbose:
            print(f"  {len(states)} states of 2J={J2} parity {'+-'[parity]} (dim {b.dim}, {nmv} matvecs)")
        return states


def _cg2(j1_2, m1_2, j2_2, m2_2, J2, M2):
    from ..angmom.wigner import cg
    if abs(m1_2) > j1_2 or abs(m2_2) > j2_2 or abs(M2) > J2 or m1_2 + m2_2 != M2:
        return 0.0
    return cg(j1_2 / 2, m1_2 / 2, j2_2 / 2, m2_2 / 2, J2 / 2, M2 / 2)


def _operator(op, rank_J=0, parity=1, rank_Z=0):
    return op if isinstance(op, Snt) else Snt(op, rank_J=rank_J, parity=parity, rank_Z=rank_Z)


class _Ops:
    pass


def _remap(op, H):
    """The operator's matrix elements with the orbit indices of the Hamiltonian file (matched by n, l, j, tz)."""
    key = {(o.n, o.l, o.j2, o.tz): o.index for o in H.orbits}
    m = {}
    for o in op.orbits:
        k = (o.n, o.l, o.j2, o.tz)
        if k in key:
            m[o.index] = key[k]
    if all(m.get(o.index) == o.index for o in op.orbits) and len(op.orbits) == len(H.orbits):
        return op
    new = _Ops()
    new.__dict__.update(op.__dict__)
    new.orbits = H.orbits
    new.one = {(m[a], m[b]): v for (a, b), v in op.one.items() if a in m and b in m}
    new.two = {(m[a], m[b], m[c], m[d], J1, J2): v for (a, b, c, d, J1, J2), v in op.two.items()
               if all(x in m for x in (a, b, c, d))}
    return new


def _me_methods():
    def move_M(self, state, M2):
        """The vector of `state` at 2M = M2 (J_+ / J_- from its stored M), and its basis."""
        b, x = state.basis, state.vec
        J2 = state.J2
        while b.M2 != M2:
            sign = 1 if M2 > b.M2 else -1
            m = b.M2 / 2
            j = J2 / 2
            norm = math.sqrt(j * (j + 1) - m * (m + sign))
            b, x = self.raise_M(b, x, sign)
            x = x / norm
        return b, x

    def matrix_element(self, op, bra, ket, rank_J=0, parity=1, rank_Z=0):
        """(zero, one, two) of <bra| op |ket> as kshell_toolkit.calc_op_exp_vals: the plain matrix element for a
        scalar operator (rank_J 0, parity +, rank_Z 0), the reduced one <bra||op||ket> otherwise
        (<J M|T^L_mu|J' M'> = <J' M' L mu|J M> / sqrt(2J+1) <J||T||J'>).  `op` is a .snt file name or a Snt."""
        op = _operator(op, rank_J, parity, rank_Z)
        L2 = 2 * op.rank_J
        dZ = bra.Z - ket.Z
        if abs(dZ) != op.rank_Z or bra.Z + bra.N != ket.Z + ket.N:
            raise ValueError(f"the operator changes Z by +-{op.rank_Z}: bra Z {bra.Z}, ket Z {ket.Z}")
        if (1 if bra.parity == ket.parity else -1) != op.parity:
            return op.zero if not op.reduced else 0.0, 0.0, 0.0
        if not (abs(bra.J2 - ket.J2) <= L2 <= bra.J2 + ket.J2):
            return op.zero if not op.reduced else 0.0, 0.0, 0.0
        Mk2 = ket.M2
        best = None
        for mu2 in range(-L2, L2 + 1, 2):
            Mb2 = Mk2 + mu2
            if abs(Mb2) > bra.J2:
                continue
            c = _cg2(ket.J2, Mk2, L2, mu2, bra.J2, Mb2)
            score = (round(abs(c), 6), -abs(Mb2 - bra.M2))
            if abs(c) > 1e-10 and (best is None or score > best[0]):
                best = (score, mu2, Mb2, c)
        if best is None:
            raise RuntimeError("no M with a nonzero Clebsch-Gordan coefficient for these states")
        _, mu2, Mb2, c = best
        bb, xb = self.move_M(bra, Mb2)
        opr = _remap(op, self.H)
        out = []
        for part in ("1b", "2b"):
            terms = split_terms(MSchemeOperator(opr, self.pms, self.nms, mu2, parts=(part,)), dZ)
            if not terms:
                out.append(0.0)
                continue
            plan = Plan(terms, ket.basis, bb, self.space, self.device, self.dtype, self._cache)
            v = float(torch.dot(xb, plan.apply(ket.vec)))
            out.append(v if not op.reduced else v * math.sqrt(bra.J2 + 1) / c)
        return op.zero, out[0], out[1]

    return move_M, matrix_element


ShellModel.move_M, ShellModel.matrix_element = _me_methods()
