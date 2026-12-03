"""Hartree-Fock (port of imsrg++ HartreeFock.cc).

The self-consistent loop works with small norb x norb matrices on the host
(numpy).  The two-body monopole contraction  V_ij = sum_ab rho_ab Vbar_iajb
uses the shared contraction kernel; the three-body (NO2B) monopole is supplied
by the 3N storage object if present.  The final transformation of the
Hamiltonian, Gamma = D^T (V + V3NO) D, is done channel by channel on the
compute device.
"""
import math

import numpy as np
import torch

from . import config
from .config import log
from .kernels import get_contraction12
from .operator import Operator

SQRT2 = math.sqrt(2.0)


def _arma_solve(A, b):
    """arma::solve(A, b) for a dense square A (Armadillo 15 glue_solve_gen_full, default options):
    LU + 1-norm rcond estimate; if A is singular or rcond < eps, the minimum-norm least-squares
    solution of gelsd with rcond = n*eps (auxlib::solve_approx_svd)."""
    from scipy.linalg import lapack, lstsq
    eps = np.finfo(float).eps
    lu, piv, info = lapack.dgetrf(A)
    rcond = 0.0
    if info == 0:
        x, info = lapack.dgetrs(lu, piv, b)
        if info == 0:
            rcond, _ = lapack.dgecon(lu, np.abs(A).sum(axis=0).max(), norm="1")
    if info == 0 and rcond >= eps:
        return x
    log(f"warning: solve(): system is close to singular; rcond: {rcond:g}; attempting approx solution")
    return lstsq(A, b, cond=max(A.shape) * eps, lapack_driver="gelsd")[0]


class HartreeFock:
    def __init__(self, H, threebody=None):
        """H: bare Hamiltonian (scalar). threebody: optional NO2B 3N storage (see io.no2b)."""
        self.H = H
        self.ms = H.ms
        self.threebody = threebody
        ms = self.ms
        N = ms.norbits
        self.KE = H.one.cpu().numpy().copy()
        self.energies = np.diag(self.KE).copy()
        self.prev_energies = np.zeros(N)
        self.C = np.eye(N)
        self.Vij = np.zeros((N, N))
        self.V3ij = np.zeros((N, N))
        self.F = np.zeros((N, N))
        self.tolerance = 1e-8
        self.freeze_occupations = True
        self.discard_no2b_from_3n = False
        self.holeorbs = np.array(ms.holes, dtype=np.int64)
        self.hole_occ = ms.occ[self.holeorbs].copy()
        self.DIIS_error_mats = []
        self.DIIS_density_mats = []
        self.iterations = 0
        self.EHF = self.e1hf = self.e2hf = self.e3hf = 0.0
        self.rng = np.random.default_rng(12345)
        mask = ms.one_body_mask()
        self._K = get_contraction12(H.layout, (0, 0), (0, 0))
        self._W = None
        self._obc = [np.array(v, dtype=np.int64) for k, v in sorted(ms.one_body_channels.items())]
        self._obmask = mask

    # ---------------------------------------------------------------- pieces
    def build_monopole_v(self):
        self._W = self._K.reduce_y(self.H.two.data, self.H.herm)

    def update_density_matrix(self):
        Ch = self.C[:, self.holeorbs]
        self.rho = (Ch * self.hole_occ[None, :]) @ Ch.T

    def update_F(self):
        rho_t = config.to_device(self.rho * self._obmask)
        V = self._K.apply_w(self._W, rho_t).cpu().numpy()
        V = np.triu(V * self._obmask)
        self.Vij = V + np.triu(V, 1).T
        if self.threebody is not None:
            V3 = self.threebody.monopole_contract(self.rho)
            V3 = np.triu(V3)
            self.V3ij = V3 + np.triu(V3, 1).T
        else:
            self.V3ij[:] = 0.0
        self.F = self.KE + self.Vij + 0.5 * self.V3ij

    def diagonalize(self):
        self.prev_energies = self.energies.copy()
        for orbs in self._obc:
            Fch = self.F[np.ix_(orbs, orbs)]
            E, V = np.linalg.eigh(Fch)
            self.energies[orbs] = E
            self.C[np.ix_(orbs, orbs)] = V

    def reorder_coefficients(self):
        # eigh returns eigenvalues sorted, so only the sign convention is needed
        neg = np.diag(self.C) < 0
        self.C[:, neg] *= -1

    def fill_lowest_orbits(self):
        ms = self.ms
        F_hf = self.C.T @ self.F @ self.C
        order = np.argsort(np.diag(F_hf), kind="stable")
        refZ = ms.Zref
        refN = ms.Aref - refZ
        placedZ = placedN = 0.0
        holes, occs = [], []
        for i in order:
            j2 = ms.j2[i]
            if ms.tz2[i] < 0 and placedZ < refZ:
                holes.append(i)
                occs.append(min(1.0, (refZ - placedZ) / (j2 + 1.0)))
                placedZ = min(placedZ + j2 + 1.0, refZ)
            elif ms.tz2[i] > 0 and placedN < refN:
                holes.append(i)
                occs.append(min(1.0, (refN - placedN) / (j2 + 1.0)))
                placedN = min(placedN + j2 + 1.0, refN)
            if placedZ >= refZ and placedN >= refN:
                break
        if set(holes) != set(self.holeorbs.tolist()):
            log("Changing hole orbits. New holes:", holes, " Old holes:", self.holeorbs.tolist())
        self.holeorbs = np.array(holes, dtype=np.int64)
        self.hole_occ = np.array(occs)

    def update_density_matrix_DIIS(self):
        N_MATS = 5
        err = self.F @ self.rho - self.rho @ self.F
        self.update_density_matrix()
        nsave = len(self.DIIS_error_mats)
        if nsave > N_MATS:
            self.DIIS_error_mats.pop(0)
        self.DIIS_error_mats.append(err)
        if len(self.DIIS_density_mats) > N_MATS:
            self.DIIS_density_mats.pop(0)
        self.DIIS_density_mats.append(self.rho.copy())
        if nsave < N_MATS:
            return
        B = np.ones((nsave + 1, nsave + 1))
        B[nsave, nsave] = 0
        for i in range(nsave):
            for j in range(nsave):
                B[i, j] = np.linalg.norm(self.DIIS_error_mats[i] @ self.DIIS_error_mats[j].T)
        rhs = np.zeros(nsave + 1)
        rhs[nsave] = 1
        c = np.abs(_arma_solve(B, rhs))
        c /= c[:nsave].sum()
        self.rho = sum(c[i] * self.DIIS_density_mats[i] for i in range(nsave))

    def calc_EHF(self):
        jf = (self.ms.j2 + 1.0)[:, None]
        m = self._obmask
        self.e1hf = float(np.sum((self.rho * jf * self.KE)[m]))
        self.e2hf = float(np.sum((self.rho * jf * 0.5 * self.Vij)[m]))
        self.e3hf = float(np.sum((self.rho * jf * (1.0 / 6) * self.V3ij)[m]))
        self.EHF = self.e1hf + self.e2hf + self.e3hf

    def check_convergence(self):
        self.calc_EHF()
        ediff = np.linalg.norm(self.energies - self.prev_energies) / len(self.energies)
        return ediff < self.tolerance

    # ---------------------------------------------------------------- main
    def solve(self):
        maxiter = 1000
        density_mixing = 0.2
        field_mixing = 0.0
        fill_modulus = 3
        self.build_monopole_v()
        self.update_density_matrix()
        self.update_F()
        converged = False
        for it in range(maxiter):
            self.iterations = it
            self.diagonalize()
            self.reorder_coefficients()
            if it > 10 and it % fill_modulus == 0 and not self.freeze_occupations:
                self.fill_lowest_orbits()
                fill_modulus = fill_modulus % 5 + 1
            if it == 500:
                density_mixing, field_mixing = 0.7, 0.5
                log("Still not converged after 500 iterations. Increasing mixing.")
            if it > 600 and it % 10 == 3:
                field_mixing = 1 - 0.005 * self.rng.integers(100)
                density_mixing = 1 - 0.005 * self.rng.integers(100)
            if it == 800:
                log("Not converged after 800 iterations. Freezing the occupations.")
                self.freeze_occupations = True
            if it > 100 and (len(self.DIIS_error_mats) < 1 or np.linalg.norm(self.DIIS_error_mats[-1]) > 0.01):
                if it == 101 and not self.DIIS_error_mats:
                    log("Still not converged after 100 iterations. Switching to DIIS.")
                    self.C = np.eye(self.ms.norbits)
                    self.update_density_matrix()
                    self.update_F()
                self.update_density_matrix_DIIS()
            else:
                last_rho = self.rho
                self.update_density_matrix()
                self.rho = (1.0 - density_mixing) * self.rho + density_mixing * last_rho
            last_F = self.F
            self.update_F()
            self.F = (1.0 - field_mixing) * self.F + field_mixing * last_F
            if self.check_convergence():
                converged = True
                break
        self.calc_EHF()
        if self.threebody is not None:
            self.threebody.free_device_memory()   # the 3N monopole is only needed by the iterations
        if converged:
            log(f"HF converged after {self.iterations} iterations. ")
        else:
            log(f"!!!! Warning: Hartree-Fock calculation didn't converge after {self.iterations} iterations.")
        self.update_reference()
        log(f"e1hf = {self.e1hf:.7f}\ne2hf = {self.e2hf:.7f}\ne3hf = {self.e3hf:.7f}\nEHF = {self.EHF:.7f}")
        return self.EHF

    def update_reference(self):
        ms = self.ms
        changed = False
        hole_map = {}
        for h, o in zip(self.holeorbs, self.hole_occ):
            hole_map[int(h)] = float(o)
            if abs(ms.occ[h] - o) > 1e-3:
                changed = True
                log(f"After HF, occupation of orbit {h} has changed. Modelspace will be updated.")
        if changed:
            ms.set_reference_occupations(hole_map)

    def print_spe(self):
        ms = self.ms
        lines = ["  i:   n   l  2j 2tz            SPE         occ."]
        for i in range(ms.norbits):
            lines.append(f"{i:3d}: {ms.n[i]:3d} {ms.l[i]:3d} {ms.j2[i]:3d} {ms.tz2[i]:3d}  {self.energies[i]:14.6f}  {ms.occ[i]:10.6f}")
        log("\n".join(lines))

    # ---------------------------------------------------------------- transformations
    def _D_matrix(self, tbc, C):
        """D(J)_{ab, alpha beta} = sqrt((1+d_ab)/(1+d_alpha beta)) (C_a.C_b. - phase C_b.C_a.)."""
        P, Q = tbc.p, tbc.q
        J = tbc.J
        j2 = self.ms.j2
        ph = np.where(((j2[P] + j2[Q]) // 2 + 1 + J) % 2 == 0, 1.0, -1.0)
        D = C[np.ix_(P, P)] * C[np.ix_(Q, Q)]
        D += np.where((P != Q)[:, None], ph[:, None] * C[np.ix_(Q, P)] * C[np.ix_(P, Q)], 0.0)
        D *= np.where(P == Q, SQRT2, 1.0)[:, None]
        D /= np.where(P == Q, SQRT2, 1.0)[None, :]
        return D

    def get_normal_ordered_H(self, particle_rank=2):
        """Normal-ordered Hamiltonian in the HF basis, NO2B approximation for the 3N."""
        if not self.freeze_occupations:
            self.update_reference()
        ms = self.ms
        HNO = Operator(ms, 0, 0, 0, 2)
        HNO.zero = self.EHF
        HNO.one = config.to_device(self.C.T @ self.F @ self.C)
        Ct = config.to_device(self.C)
        for ib, (chb, chk) in enumerate(HNO.layout.blocks):
            tbc = ms.channels[chb]
            D = config.to_device(self._D_matrix(tbc, self.C))
            V = self.H.two.get_block(chb, chb)
            if self.threebody is not None and not self.discard_no2b_from_3n:
                V3 = config.to_device(self.threebody.no2b_channel(tbc, self.rho))
                V = V + V3
            HNO.two.block(ib).copy_(D.T @ V @ D)
        if self.threebody is not None:
            self.threebody.free_device_memory()   # frees the NO2B matrices for the IMSRG flow
        return HNO

    def get_normal_ordered_H_oscillator(self):
        """Normal ordering in the oscillator basis (C = identity), including the NO2B 3N part."""
        self.C = np.eye(self.ms.norbits)
        self.build_monopole_v()
        self.update_density_matrix()
        self.update_F()
        self.calc_EHF()
        return self.get_normal_ordered_H(2)

    def transform_to_hf_basis(self, op):
        """C^T O1 C and D_bra^T O2 D_ket for any operator (TransformToHFBasis)."""
        from . import devices
        op = devices.compute(op)
        ms = self.ms
        out = op.copy()
        Ct = config.to_device(self.C)
        out.one = Ct.T @ op.one @ Ct
        Dcache = {}

        def D(ch):
            if ch not in Dcache:
                Dcache[ch] = config.to_device(self._D_matrix(ms.channels[ch], self.C))
            return Dcache[ch]

        for ib, (chb, chk) in enumerate(op.layout.blocks):
            out.two.block(ib).copy_(D(chb).T @ op.two.block(ib) @ D(chk))
        return out
