"""Random-phase approximation on top of a normal-ordered Hamiltonian (port of RPA.cc).

For a cross-coupled channel (J, parity, |Tz|) the particle-hole A and B matrices are built from H (Pandya
transformed two-body part), and the core polarization (SolveCP), Tamm-Dancoff (SolveTDA) or full RPA
(SolveRPA) phonons are found.  ``pv_coupling_effective_charge`` gives the RPA-renormalized one-body matrix
element <k|T_eff|l> of an operator T whose quantum numbers are those of the channel (e.g. the parity-violating
coupling of a rank-0, parity-odd operator).

As in imsrg++, a particle-hole ket (p, q) is ordered so that the first orbit is the less occupied one, with
the phase -(-1)^(jp+jq-J) when the two are swapped.
"""
import math

import numpy as np

from .angmom.wigner import phase, sixj
from .modelspace import channel_index


def _int(x):
    return int(round(x))


class RPA:
    """RPA phonons of the Hamiltonian ``H`` (RPA(Operator& H))."""

    def __init__(self, H):
        self.ms = H.ms
        self.H = H
        self.A = np.zeros((0, 0))
        self.B = np.zeros((0, 0))
        self.X = np.zeros((0, 0))
        self.Y = np.zeros((0, 0))
        self.energies = np.zeros(0)
        self.channel = None
        self._h1 = H.one.detach().cpu().numpy()
        self._two = H.two.data.detach().cpu().numpy()

    # ------------------------------------------------------------ matrix elements
    def _tbme(self, J, a, b, c, d):
        """H.TwoBody.GetTBME_J(J, a, b, c, d): unnormalized <ab J|V|cd J>."""
        ms, H = self.ms, self.H
        if J < 0 or J > ms.Jmax:
            return 0.0
        ib, ik = int(ms.ket_local[J, a, b]), int(ms.ket_local[J, c, d])
        if ib < 0 or ik < 0:
            return 0.0
        chb, chk = int(ms.pair_channel(J, a, b)), int(ms.pair_channel(J, c, d))
        ph = float(ms.pair_phase(J, a, b)) * float(ms.pair_phase(J, c, d))
        lay = H.layout
        if chb > chk:
            chb, chk, ib, ik = chk, chb, ik, ib
            ph *= 1 if H.herm == 1 else -1      # J_bra = J_ket for a scalar
        blk = lay.index.get((chb, chk))
        if blk is None:
            return 0.0
        nc = lay.shapes[blk][1]
        v = ph * float(self._two[lay.offsets[blk] + ib * nc + ik])
        return v * (math.sqrt(2.0) if a == b else 1.0) * (math.sqrt(2.0) if c == d else 1.0)

    def _ph_kets(self, ich):
        tbc = self.ms.cc_channels[ich]
        occ = self.ms.occ
        out = []
        for k in tbc.kets_ph:
            p, q = int(tbc.p[k]), int(tbc.q[k])
            out.append((p, q, occ[p] > occ[q]))
        return tbc, out

    def _channel(self, J, parity, Tz):
        return channel_index(J, parity, abs(Tz))

    def _jhalf(self, o):
        return 0.5 * int(self.ms.j2[o])

    # ------------------------------------------------------------ A and B matrices
    def construct_A_matrix(self, J, parity, Tz, isovector=False):
        self.construct_A_matrix_by_index(self._channel(J, parity, Tz), isovector)

    def construct_B_matrix(self, J, parity, Tz, isovector=False):
        self.construct_B_matrix_by_index(self._channel(J, parity, Tz), isovector)

    def _oriented(self, Jph, p, q, swap, isovector):
        """(a, i, ja, ji, phase_ai) with a the less occupied orbit (RPA.cc conventions)."""
        ja, ji = self._jhalf(p), self._jhalf(q)
        ph_ai, ph_ia = 1, -phase(_int(ja + ji - Jph))
        if isovector:
            t = int(self.ms.tz2[p])
            ph_ai *= t
            ph_ia *= t
        if swap:
            return q, p, ji, ja, ph_ia
        return p, q, ja, ji, ph_ai

    def construct_A_matrix_by_index(self, ich, isovector=False):
        self.channel = ich
        tbc, kets = self._ph_kets(ich)
        Jph = tbc.J
        n = len(kets)
        A = np.zeros((n, n))
        ori = [self._oriented(Jph, p, q, s, isovector) for p, q, s in kets]
        ori_b = [self._oriented(Jph, p, q, s, False) for p, q, s in kets]
        for I, (a, i, ja, ji, ph_ai) in enumerate(ori):
            for II, (b, j, jb, jj, ph_bj) in enumerate(ori_b):
                h1 = self._h1[a, a] - self._h1[i, i] if I == II else 0.0
                V = 0.0
                if abs(jj - jb) <= Jph <= jj + jb and abs(ji - ja) <= Jph <= ji + ja:
                    for J1 in range(_int(max(abs(ja - jj), abs(jb - ji))), _int(min(ja + jj, jb + ji)) + 1):
                        V -= sixj(ja, ji, Jph, jb, jj, J1) * (2 * J1 + 1) * self._tbme(J1, a, j, b, i)
                A[I, II] = h1 + V * ph_ai * ph_bj
        self.A = A

    def construct_B_matrix_by_index(self, ich, isovector=False):
        self.channel = ich
        tbc, kets = self._ph_kets(ich)
        Jph = tbc.J
        n = len(kets)
        B = np.zeros((n, n))
        ori = [self._oriented(Jph, p, q, s, isovector) for p, q, s in kets]
        ori_b = [self._oriented(Jph, p, q, s, False) for p, q, s in kets]
        for I, (a, i, ja, ji, ph_ai) in enumerate(ori):
            for II, (b, j, jb, jj, ph_bj) in enumerate(ori_b):
                V = 0.0
                ph_ib = phase(_int(ji + jb + Jph))
                if abs(jj - jb) <= Jph <= jj + jb and abs(ji - ja) <= Jph <= ji + ja:
                    for J1 in range(_int(max(abs(ja - jb), abs(ji - jj))), _int(min(ja + jb, ji + jj)) + 1):
                        V += phase(J1) * (2 * J1 + 1) * sixj(ja, ji, Jph, jj, jb, J1) * self._tbme(J1, a, b, i, j)
                B[I, II] = V * ph_ib * ph_ai * ph_bj
        self.B = B

    # ------------------------------------------------------------ solvers
    def solve_cp(self):
        """Core polarization: first-order approximation of TDA (diagonal of A)."""
        w, v = np.linalg.eigh(np.diag(np.diag(self.A)))
        self.energies, self.X, self.Y = w, v, np.zeros_like(v)

    def solve_tda(self):
        # arma::eig_sym reads the upper triangle (A is not symmetric for isovector phonons)
        w, v = np.linalg.eigh(self.A, UPLO="U")
        self.energies, self.X, self.Y = w, v, np.zeros_like(v)

    def solve_rpa(self):
        A, B = self.A, self.B
        AB = np.block([[A, B], [-B, -A]])
        w, v = np.linalg.eig(AB)
        if np.linalg.norm(w.imag) > 1e-3:
            print("WARNING: non-zero imaginary part of eigenvalues! (RPA.solve_rpa)")
        nr = len(w)
        keep = [k for k in range(nr) if np.linalg.norm(v[:nr // 2, k]) > np.linalg.norm(v[nr // 2:, k])]
        E = w[keep].real
        vecs = v[:, keep].real
        order = np.argsort(E, kind="stable")
        self.energies = E[order]
        vecs = vecs[:, order]
        n = len(keep)
        X, Y = vecs[:n].copy(), vecs[n:].copy()
        for mu in range(X.shape[1]):
            nxy = np.dot(X[:, mu], X[:, mu]) - np.dot(Y[:, mu], Y[:, mu])
            X[:, mu] /= math.sqrt(nxy)
            Y[:, mu] /= math.sqrt(nxy)
        self.X, self.Y = X, Y

    def get_egs(self):
        """RPA correlation energy -sum_mu E_mu |Y_mu|^2 over all cross-coupled channels."""
        E = 0.0
        for ch in range(len(self.ms.cc_channels)):
            self.construct_A_matrix_by_index(ch)
            self.construct_B_matrix_by_index(ch)
            if self.A.size == 0:
                continue
            self.solve_rpa()
            for mu in range(len(self.energies)):
                E -= self.energies[mu] * np.dot(self.Y[:, mu], self.Y[:, mu])
        return E

    def get_x(self, i):
        return self.X[:, i].copy()

    def get_y(self, i):
        return self.Y[:, i].copy()

    def get_energies(self):
        return self.energies.copy()

    # ------------------------------------------------------------ transitions and effective charges
    def _check_channel(self, op):
        ich = channel_index(op.rank_J, op.parity, op.rank_T)
        if ich != self.channel:
            print(f"Uh oh. OpIn has JPT {op.rank_J} {op.parity} {op.rank_T}   but A/B matrices computed for channel {self.channel}")
            return None
        return ich

    def transition_to_ground_state(self, op, mu):
        ich = self._check_channel(op)
        if ich is None:
            return 0.0
        O1 = op.one.detach().cpu().numpy()
        tbc = self.ms.cc_channels[ich]
        lam = op.rank_J
        s = 0.0
        for I, k in enumerate(tbc.kets_ph):
            m, i = int(tbc.p[k]), int(tbc.q[k])
            s += O1[m, i] * (phase(lam) * self.X[I, mu] + self.Y[I, mu])
        return s

    def pv_coupling_effective_charge(self, op, k, l):
        """<k|T_eff|l> = T_kl + sum_mu [gamma^mu_kl T_mu / (e_l - e_k - Omega_mu) + gamma^mu_lk T_mu / (e_k - e_l - Omega_mu)]
        (RPA::PVCouplingEffectiveCharge)."""
        ich = self._check_channel(op)
        if ich is None:
            return 0.0
        O1 = op.one.detach().cpu().numpy()
        h1 = self._h1
        tbc, kets = self._ph_kets(ich)
        Jph = tbc.J
        Teff = float(O1[k, l])
        ek, el = h1[k, k], h1[l, l]
        jk, jl = self._jhalf(k), self._jhalf(l)
        tri_kl = abs(jk - jl) <= Jph <= jk + jl
        nbosons = self.X.shape[0]
        # the mu-independent couplings of each particle-hole pair
        rows = []
        for p, q, swap in kets:
            Omi, Oim = float(O1[p, q]), float(O1[q, p])
            m, i, jm, ji, ph_mi = self._oriented(Jph, p, q, swap, False)
            tri_im = abs(ji - jm) <= Jph <= ji + jm
            VA_milk = VA_mikl = VB_milk = VB_mikl = 0.0
            if tri_kl and tri_im:
                for J1 in range(_int(max(abs(jm - jk), abs(jl - ji))), _int(min(jm + jk, jl + ji)) + 1):
                    VA_milk -= sixj(jm, ji, Jph, jl, jk, J1) * (2 * J1 + 1) * self._tbme(J1, m, k, l, i)
                for J1 in range(_int(max(abs(jm - jl), abs(jk - ji))), _int(min(jm + jl, jk + ji)) + 1):
                    VA_mikl -= sixj(jm, ji, Jph, jk, jl, J1) * (2 * J1 + 1) * self._tbme(J1, m, l, k, i)
                for J1 in range(_int(max(abs(jm - jl), abs(ji - jk))), _int(min(jm + jl, ji + jk)) + 1):
                    VB_milk += phase(J1) * (2 * J1 + 1) * sixj(jm, ji, Jph, jk, jl, J1) * self._tbme(J1, m, l, i, k)
                for J1 in range(_int(max(abs(jm - jk), abs(ji - jl))), _int(min(jm + jk, ji + jl)) + 1):
                    VB_mikl += phase(J1) * (2 * J1 + 1) * sixj(jm, ji, Jph, jl, jk, J1) * self._tbme(J1, m, k, i, l)
            VA_milk *= ph_mi
            VA_mikl *= ph_mi
            VB_milk *= phase(_int(ji + jl + Jph)) * ph_mi
            VB_mikl *= phase(_int(ji + jk + Jph)) * ph_mi
            rows.append((VA_milk, VA_mikl, VB_milk, VB_mikl, Omi, Oim))
        for mu in range(nbosons):
            g_kl = g_lk = T_mu = 0.0
            for I, (VA_milk, VA_mikl, VB_milk, VB_mikl, Omi, Oim) in enumerate(rows):
                x, y = self.X[I, mu], self.Y[I, mu]
                g_kl += x * VA_milk + y * VB_milk
                g_lk += x * VA_mikl + y * VB_mikl
                T_mu += Omi * x + Oim * y
            Om = self.energies[mu]
            Teff += g_kl * T_mu / (el - ek - Om)
            Teff += g_lk * T_mu / (ek - el - Om)
        return Teff

    def straightforward_cp_effective_charge(self, op, i, j):
        """Core-polarization correction to <i|O|j> from particle-hole pairs (RPA::StraightforwardCPEffectiveCharge)."""
        ms, h1 = self.ms, self._h1
        O1 = op.one.detach().cpu().numpy()
        lam = op.rank_J
        j2 = ms.j2
        partners = ms.one_body_structure(op.rank_J, op.rank_T, op.parity)
        Oij = 0.0
        for a in ms.particles:
            for b in partners[a]:
                if ms.occ[b] < 0.9:
                    continue
                V1 = 0.0
                for J in range(max(abs(int(j2[i]) - int(j2[a])), abs(int(j2[j]) - int(j2[b]))) // 2,
                               min(int(j2[i]) + int(j2[a]), int(j2[j]) + int(j2[b])) // 2 + 1):
                    V1 -= (2 * J + 1) * sixj(j2[i] / 2., j2[j] / 2., lam, j2[b] / 2., j2[a] / 2., J) * self._tbme(J, i, a, b, j)
                V2 = 0.0
                for J in range(max(abs(int(j2[i]) - int(j2[b])), abs(int(j2[j]) - int(j2[a]))) // 2,
                               min(int(j2[i]) + int(j2[b]), int(j2[j]) + int(j2[a])) // 2 + 1):
                    V2 -= (2 * J + 1) * sixj(j2[i] / 2., j2[j] / 2., lam, j2[a] / 2., j2[b] / 2., J) * self._tbme(J, i, b, a, j)
                D1 = h1[i, i] + h1[a, a] - h1[b, b] - h1[j, j]
                D2 = h1[i, i] + h1[b, b] - h1[a, a] - h1[j, j]
                Oij += V1 * O1[b, a] / D1 - V2 * O1[a, b] / D2
        return Oij
