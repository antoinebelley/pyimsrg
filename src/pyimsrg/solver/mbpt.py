"""Valence-space MBPT from the perturbative Magnus expansion (VS-MBPT).

Port of the VS-MBPT.py script written for the imsrg++ Python bindings.  The normal-ordered Hamiltonian is
split as H = H0 + V, with H0 its zero- and one-body parts and V its two-body part.  The Magnus operator
Omega = O1 + O2 + O3 + O4 is built order by order in V: O_n is the generator (shell-model, i.e. White, by
default) of the n-th order H_n, with the energy denominators of H0 (Moller-Plesset by default), and

    H_1 = V + [O1,H0]
    H_2 = [O1,V] + 1/2 [O1,[O1,H0]] + [O2,H0]
    H_3 = [O2,V] + 1/2 ([O1,[O1,V]] + [O1,[O2,H0]] + [O2,[O1,H0]]) + 1/6 [O1,[O1,[O1,H0]]] + [O3,H0]
    H_4 = [O3,V] + 1/2 ([O1,[O2,V]] + [O2,[O1,V]] + [O3,[O1,H0]] + [O1,[O3,H0]] + [O2,[O2,H0]])
          + 1/6 ([O1,[O1,[O1,V]]] + [O2,[O1,[O1,H0]]] + [O1,[O2,[O1,H0]]] + [O1,[O1,[O2,H0]]])
          + 1/24 [O1,[O1,[O1,[O1,H0]]]] + [O4,H0]

where O_n is computed from H_n before its last term [O_n,H0] is added.  The effective interaction to order n
is HNO + H_2 + ... + H_n (H_1 is off diagonal and is not added).  With the IMSRG(2) commutators, the zero-body
part is complete to 4th order and the one- and two-body parts to 2nd order.  An operator X is transformed with
the same Omega: X_1 = [O1,X], X_2 = [O2,X] + 1/2 [O1,[O1,X]], ... (the terms of e^Omega X e^-Omega).

The commutator is bilinear, so the terms with the same Omega on the left are summed before the commutator is
evaluated: H through 4th order needs 9 commutators of two-body operators instead of the 18 of the script,
plus 4 cheap ones with the one-body H0 (commutator/scalar.py skips the two-body x two-body terms when one
side has no two-body part); an operator needs 11 instead of 15.  The sums needed at the next orders are
formed in place as soon as their terms exist and the terms are freed, so that about a dozen two-body
operators are alive at once (3.7 GiB each at emax 14).  The results are those of the script to round-off.

The imsrg3f2 corrections of the script are not included here; through pyimsrg.compat the script's factorized
double commutators run (commutator/factorized.py), the perturbative triples are not available.
"""
import time

import torch

from .. import config
from ..commutator import commutator
from ..config import log, profiler
from .generator import Generator


def _like(Z, X):
    """Z with the reduced/not reduced convention of X (commutators return reduced non-scalar operators)."""
    if Z.reduced != X.reduced:
        Z.make_reduced() if X.reduced else Z.make_not_reduced()
    return Z


def _sum(*terms):
    """sum_i c_i A_i for terms (c_i, A_i), as a new operator with a single two-body-sized allocation."""
    (c0, A0), *rest = terms
    out = A0.copy()
    if c0 != 1.0:
        out *= c0
    for ci, Ai in rest:
        out.axpy(ci, Ai)
    return out


class VSMBPT:
    """Perturbative Magnus expansion of a normal-ordered Hamiltonian to order 1-4.

    >>> mbpt = VSMBPT(HNO, order=4)
    >>> mbpt.solve()
    >>> Hs = mbpt.hamiltonians()    # [HNO, HNO + H_2, HNO + H_2 + H_3, HNO + H_2 + H_3 + H_4]
    >>> Xs = mbpt.transform(X)      # [X, X + X_1, ..., X + X_1 + ... + X_4]

    ``iter_hamiltonians`` and ``iter_transform`` give the same operators one at a time (less memory).
    The operators are normal ordered w.r.t. the reference, as HNO; renormal_order_core (normal_ordering.py)
    gives the valence-space operators normal ordered w.r.t. the core, as written in the .snt files.
    """

    def __init__(self, HNO, order=4, generator="shell-model", partitioning="Moller_Plesset"):
        if order not in (1, 2, 3, 4):
            raise ValueError(f"VS-MBPT order must be 1, 2, 3 or 4 (got {order})")
        if not HNO.is_scalar or HNO.herm != 1:
            raise ValueError("VS-MBPT needs a scalar hermitian Hamiltonian")
        self.HNO = HNO
        self.order = order
        self.generator = Generator(generator)
        self.generator.set_denominator_partitioning(partitioning)
        H0 = HNO.same_kind()                                 # zero- and one-body parts of HNO; its two-body
        H0.zero = HNO.zero                                   # part is a zero-stride view of a single zero
        H0.one = HNO.one.clone()
        H0.two.data = torch.zeros((), dtype=config.DTYPE, device=HNO.one.device).expand(HNO.layout.size)
        H0.particle_rank = 1
        self.H0 = H0
        self.omegas = []
        self.corrections = []     # H_2, ..., H_order
        self.times = {}

    def _omega(self, Hn):
        Om = Hn.same_kind(herm=-1)
        self.generator.update(Hn, Om, H_denom=self.H0)
        self.omegas.append(Om)
        return Om

    def _done(self, n, t0):
        self.times[f"order {n}"] = time.time() - t0
        log(f"VS-MBPT order {n}: {self.times[f'order {n}']:.1f} s, "
            f"{profiler.counter['N_Commutators']} commutators so far")

    def solve(self):
        """Omega and the corrections H_2 ... H_order."""
        c = commutator
        n = self.order
        H0 = self.H0
        V = self.HNO.copy()
        V.zero = 0.0
        V.one.zero_()

        t = time.time()
        O1 = self._omega(V)                                  # O1 = eta(V)
        O1H0 = c(O1, H0)
        self._done(1, t)
        if n == 1:
            return
        t = time.time()
        O1V = c(O1, V)
        O1O1H0 = c(O1, O1H0)
        H2 = _sum((1.0, O1V), (0.5, O1O1H0))
        O2 = self._omega(H2)
        O2H0 = c(O2, H0)
        H2 += O2H0
        self.corrections.append(H2)
        O1V += O2H0                                          # [O1,V] + [O2,H0]
        del O2H0
        if n >= 4:                                           # the arguments of [O2, .] and [O3, .] at 4th order
            G2 = _sum((0.5, O1V), (1.0 / 6, O1O1H0))
            G3 = _sum((1.0, V), (0.5, O1H0))
        self._done(2, t)
        if n == 2:
            return
        t = time.time()
        A = c(O1, O1V)                                       # [O1,[O1,V]] + [O1,[O2,H0]]
        del O1V
        B = c(O1, O1O1H0)                                    # [O1,[O1,[O1,H0]]]
        del O1O1H0
        O2V = c(O2, V)
        del V
        A += c(O2, O1H0)                                     # + [O2,[O1,H0]]
        del O1H0
        H3 = _sum((1.0, O2V), (0.5, A), (1.0 / 6, B))
        if n >= 4:                                           # the argument of [O1, .] at 4th order, in place
            G1 = O2V
            G1 *= 0.5
            G1.axpy(1.0 / 6, A)
            G1.axpy(1.0 / 24, B)
        del A, B, O2V
        O3 = self._omega(H3)
        O3H0 = c(O3, H0)
        H3 += O3H0
        if n >= 4:
            G1.axpy(0.5, O3H0)
        del O3H0
        self.corrections.append(H3)
        self._done(3, t)
        if n == 3:
            return
        t = time.time()
        H4 = c(O1, G1)
        del G1
        H4 += c(O2, G2)
        del G2
        H4 += c(O3, G3)
        del G3
        O4 = self._omega(H4)
        H4 += c(O4, H0)
        self.corrections.append(H4)
        self._done(4, t)

    def iter_hamiltonians(self, release=False):
        """HNO, HNO + H_2, ...: the effective Hamiltonians of orders 1..order, one at a time.

        With ``release`` each correction H_n is dropped once it has been added (they cannot be produced again).
        """
        S = self.HNO
        yield S
        if release:
            while self.corrections:
                S = S + self.corrections.pop(0)
                yield S
        else:
            for Hn in list(self.corrections):
                S = S + Hn
                yield S

    def hamiltonians(self):
        """[HNO, HNO + H_2, ...]: the effective Hamiltonians of orders 1..order."""
        return list(self.iter_hamiltonians())

    def iter_transform(self, X):
        """X, X + X_1, ..., X + X_1 + ... + X_order: X transformed to orders 0..order, one at a time."""
        if not self.omegas:
            raise RuntimeError("Call VSMBPT.solve() before transforming operators")
        O = self.omegas
        n = len(O)

        def c(Om, Y):
            return _like(commutator(Om, Y), X)

        yield X
        O1X = c(O[0], X)
        S = X + O1X
        yield S
        if n == 1:
            return
        O2X = c(O[1], X)
        O1O1X = c(O[0], O1X)
        S = _sum((1.0, S), (1.0, O2X), (0.5, O1O1X))
        yield S
        if n == 2:
            return
        T = c(O[1], O1X)                                     # [O2,[O1,X]]
        if n >= 4:                                           # the argument of [O3, .] at 4th order, in place
            g3 = O1X
            g3 *= 0.5
        del O1X
        T += c(O[0], O2X)                                    # + [O1,[O2,X]]
        Q = c(O[0], O1O1X)                                   # [O1,[O1,[O1,X]]]
        if n >= 4:                                           # the argument of [O2, .], in place
            g2 = O2X
            g2 *= 0.5
            g2.axpy(1.0 / 6, O1O1X)
        del O2X, O1O1X
        R = c(O[2], X)                                       # [O3,X]
        S = _sum((1.0, S), (1.0, R), (0.5, T), (1.0 / 6, Q))
        if n >= 4:                                           # the argument of [O1, .], in place
            g1 = R
            g1 *= 0.5
            g1.axpy(1.0 / 6, T)
            g1.axpy(1.0 / 24, Q)
        del R, T, Q
        yield S
        if n == 3:
            return
        X4 = c(O[3], X)
        X4 += c(O[2], g3)
        del g3
        X4 += c(O[1], g2)
        del g2
        X4 += c(O[0], g1)
        del g1
        S = _sum((1.0, S), (1.0, X4))
        del X4
        yield S

    def transform(self, X):
        """[X, X + X_1, ..., X + X_1 + ... + X_order]: X transformed to orders 0..order."""
        return list(self.iter_transform(X))
