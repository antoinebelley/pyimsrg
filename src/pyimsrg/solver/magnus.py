"""Magnus IMSRG solver (port of IMSRGSolver::Solve_magnus_euler and friends)."""
import os
import time

import numpy as np
import torch

from .. import config
from .. import devices
from ..config import log
from . import bch
from .bch import bch_product, bch_transform
from .generator import Generator


def mp2_energy(H):
    """Second-order MBPT energy (Operator::GetMP2_Energy)."""
    H = devices.compute(H)
    ms = H.ms
    f = H.one
    e = torch.diagonal(f)
    occ = config.to_device(ms.occ)
    jf = config.to_device(ms.j2 + 1.0)
    holes = config.to_index(np.array(ms.holes, dtype=np.int64))
    parts = config.to_index(np.array(ms.particles, dtype=np.int64))
    E = 0.0
    if len(ms.holes) and len(ms.particles):
        fia = f[parts][:, holes]
        den = e[holes][None, :] - e[parts][:, None]
        t = (jf[holes] * occ[holes])[None, :] * fia * fia / den
        E += float(torch.sum(torch.where(torch.abs(fia) > 1e-9, t, torch.zeros_like(t))))
    for ib, (chb, chk) in enumerate(H.layout.blocks):
        if chb != chk:
            continue
        tbc = ms.channels[chb]
        if len(tbc.kets_hh) == 0 or len(tbc.kets_pp) == 0:
            continue
        hh = config.to_index(tbc.kets_hh)
        pp = config.to_index(tbc.kets_pp)
        V = H.two.block(ib)[hh][:, pp]
        a, b = config.to_index(tbc.p[tbc.kets_hh]), config.to_index(tbc.q[tbc.kets_hh])
        i, j = config.to_index(tbc.p[tbc.kets_pp]), config.to_index(tbc.q[tbc.kets_pp])
        den = (e[a] + e[b])[:, None] - (e[i] + e[j])[None, :]
        w = (occ[a] * occ[b])[:, None]
        t = (2 * tbc.J + 1) * w * V * V / den
        E += float(torch.sum(torch.where(torch.abs(V) > 1e-9, t, torch.zeros_like(t))))
    return E


def mp3_energy(H):
    """Third-order MBPT energy (Operator::GetMP3_Energy): the pp-ladder, hh-ladder and ph-ring terms.

    As in imsrg++ there are no occupation factors, and the ph term keeps its phase conventions
    (imsrg++ itself notes that this term is not verified).
    """
    H = devices.compute(H)
    from ..commutator.tables import get_layout_tables, get_tables, scalar_tbme_gather
    ms = H.ms
    e = torch.diagonal(H.one)
    Epp = Ehh = Eph = 0.0
    for ib, (chb, chk) in enumerate(H.layout.blocks):
        if chb != chk:
            continue
        tbc = ms.channels[chb]
        if len(tbc.kets_hh) == 0 or len(tbc.kets_pp) == 0:
            continue
        M = H.two.block(ib)
        hh, pp = config.to_index(tbc.kets_hh), config.to_index(tbc.kets_pp)
        i, j = config.to_index(tbc.p[tbc.kets_hh]), config.to_index(tbc.q[tbc.kets_hh])
        a, b = config.to_index(tbc.p[tbc.kets_pp]), config.to_index(tbc.q[tbc.kets_pp])
        M_hhpp = M[hh][:, pp] / ((e[i] + e[j])[:, None] - (e[a] + e[b])[None, :])
        Ehh += (2 * tbc.J + 1) * float(torch.trace(M_hhpp.T @ M[hh][:, hh] @ M_hhpp))
        Epp += (2 * tbc.J + 1) * float(torch.trace(M_hhpp @ M[pp][:, pp] @ M_hhpp.T))

    tab, lt = get_tables(ms), get_layout_tables(H.layout)
    sixj = tab.sixj

    def tbme(J, p, q, r, s):
        """Unnormalized <pq J|H|rs J> (TwoBodyME::GetTBME_J)."""
        flat, fac = scalar_tbme_gather(tab, lt, J, p, q, r, s)
        norm = (1.0 + (2.0 ** 0.5 - 1.0) * (p == q).to(fac.dtype)) * (1.0 + (2.0 ** 0.5 - 1.0) * (r == s).to(fac.dtype))
        return H.two.data[flat] * fac * norm

    for tbc in ms.cc_channels:
        if len(tbc.kets_ph) == 0:
            continue
        Jph = tbc.J
        p, q = tbc.p[tbc.kets_ph], tbc.q[tbc.kets_ph]
        # each ket as (hole h, particle x): phase_hx = 1 and phase_xh = -(-1)^(jh+jx-J), swapped when p is the particle
        swap = ms.occ[p] < ms.occ[q]
        sign = np.where(((ms.j2[p] + ms.j2[q]) // 2 - Jph) % 2 == 0, -1.0, 1.0)
        h = config.to_index(np.where(swap, q, p))
        x = config.to_index(np.where(swap, p, q))
        ph_hx = config.to_device(np.where(swap, sign, 1.0))
        ph_xh = config.to_device(np.where(swap, 1.0, sign))
        # rows: ket I = (a, i);  columns: ket II = (b, j)
        a, i, b, j = h[:, None], x[:, None], h[None, :], x[None, :]
        ja, ji, jb, jj = tab.j2[a], tab.j2[i], tab.j2[b], tab.j2[j]
        ka, ki, kb, kj = tab.jidx[a], tab.jidx[i], tab.jidx[b], tab.jidx[j]
        lo1 = torch.maximum((ja - jb).abs(), (ji - jj).abs()) // 2
        hi1 = torch.minimum(ja + jb, ji + jj) // 2
        lo2 = torch.maximum((ji - jb).abs(), (ja - jj).abs()) // 2
        hi2 = torch.minimum(ji + jb, ja + jj) // 2
        V_iabj = torch.zeros(lo1.shape, dtype=H.one.dtype, device=H.one.device)
        V_bjck = torch.zeros_like(V_iabj)
        for J1 in range(int(torch.minimum(lo1, lo2).min()), int(torch.maximum(hi1, hi2).max()) + 1):
            m1 = (lo1 <= J1) & (J1 <= hi1)
            if m1.any():
                t = sixj[ka, ki, Jph, kj, kb, J1] * (2 * J1 + 1) * tbme(J1, i, j, b, a)
                V_iabj -= torch.where(m1, t, 0.0)
            m2 = (lo2 <= J1) & (J1 <= hi2)
            if m2.any():
                t = sixj[kb, kj, Jph, ka, ki, J1] * (2 * J1 + 1) * tbme(J1, b, i, a, j)
                V_bjck -= torch.where(m2, t, 0.0)
        den = e[i] + e[j] - e[a] - e[b]
        V_iabj = V_iabj * ph_xh[:, None] * ph_hx[None, :] / den
        V_bjck = (V_bjck * ph_hx[None, :] * ph_hx[:, None]).T
        Eph += (2 * Jph + 1) * float(torch.trace(V_iabj @ V_bjck @ V_iabj.T))
    return Epp, Ehh, Eph


def _omega_filename(scratch, n):
    return os.path.join(scratch, f"OMEGA_{os.getpid():06d}{n:03d}.npz")


def save_operator(op, filename):
    extra = {} if op.three is None else {"three": op.three.data.cpu().numpy()}
    np.savez(filename, zero=op.zero, one=op.one.cpu().numpy(), two=op.two.data.cpu().numpy(), **extra)


def load_operator_into(op, filename):
    d = np.load(filename)
    op.zero = float(d["zero"])
    op.one = config.to_device(d["one"])
    op.two.data = config.to_device(d["two"])
    if "three" in d:
        op.allocate_three().data = config.to_device(d["three"])
    return op


class IMSRGSolver:
    def __init__(self, H):
        self.ms = H.ms
        self.H_0 = H
        self.H_s = H
        self.H_saved = None
        self.eta = H.same_kind(herm=-1)
        self.omegas = [self.eta.copy()]
        self.generator = Generator()
        self.s = 0.0
        self.ds = 0.1
        self.ds_0 = 0.5
        self.ds_max = 0.5
        self.smax = 2.0
        self.norm_domega = 0.1
        self.omega_norm_max = 2.0
        self.eta_criterion = 1e-6
        self.magnus_adaptive = True
        self.method = "magnus_euler"
        self.scratch = ""
        self.n_omega_written = 0
        self.max_omega_written = 500
        self.flowfile = ""
        self.hunter_gatherer = False
        # split-Omega IMSRG(3f2) (bch.use_cross_terms): (Omega_b, F_b, ||Omega_b|| ||F_b||) of H for the completed
        # Omegas, and F of the last transformation of H (it becomes F_b when its Omega is completed)
        self.cross_pairs = []
        self._F_last = None
        self.istep = 0
        self.t_start = time.time()
        self.Elast = H.zero

    # ------------------------------------------------------------ settings
    def set_ds(self, ds):
        self.ds = ds
        self.ds_0 = ds

    def set_dsmax(self, d):
        self.ds_max = d
        if self.ds > d:
            self.ds = d

    def set_flowfile(self, fname):
        self.flowfile = fname
        if fname:
            d = os.path.dirname(fname)
            if d:
                os.makedirs(d, exist_ok=True)
            open(fname, "w").close()

    def set_generator(self, gen):
        self.generator.set_type(gen)
        if self.omegas[-1].norm() > 1e-6:
            self.eta.erase()
            if self.hunter_gatherer:
                self.gather_omega()
            else:
                self.new_omega()
        if self.magnus_adaptive:
            self.ds = self.ds_0

    def set_denominator_partitioning(self, dp):
        self.generator.set_denominator_partitioning(dp)

    # ------------------------------------------------------------ omega bookkeeping
    def _keep_pair(self, pairs, omega, F):
        """Append (Omega, F, ||Omega|| ||F||) to ``pairs``, both kept off the compute device when possible."""
        pairs.append((devices.stash(omega), devices.stash(F), omega.norm() * F.norm()))

    def new_omega(self):
        self.H_saved = self.H_s
        if bch.cross_terms_on():
            if self._F_last is None:
                raise RuntimeError("split-Omega cross terms: no F for the completed Omega")
            self._keep_pair(self.cross_pairs, self.omegas[-1], self._F_last)
            self._F_last = None
            log(f"split-Omega IMSRG(3f2): {len(self.cross_pairs)} (Omega, F) pairs carried")
        log(f"pushing back another Omega. Omega.size = {len(self.omegas)}")
        if self.scratch:
            fname = _omega_filename(self.scratch, self.n_omega_written)
            save_operator(self.omegas[-1], fname)
            log(f"Omega written to file {fname}  written {self.n_omega_written} so far.")
            if self.n_omega_written > self.max_omega_written:
                self.cleanup_scratch()
                raise RuntimeError("n_omega_written > max_omega_written")
            self.n_omega_written += 1
            self.omegas[-1] = self.eta.copy().erase()
        else:
            self.omegas.append(self.eta.copy().erase())

    def gather_omega(self):
        """IMSRGSolver::GatherOmega (hunter-gatherer mode).

        Only two Omegas are kept: the last one (the hunter) is updated by the flow; when its norm reaches
        omega_norm_max it is gathered into the one before it, e^Omega_g = e^Omega_h e^Omega_g, the hunter is
        cleared, and H(s) restarts from e^Omega_g H(0) e^-Omega_g.  The flow then needs few nested
        commutators (small hunter) and operators are transformed with a single Omega.
        """
        log("gathering Omega. ")
        if len(self.omegas) < 2:
            self.omegas.append(self.omegas[-1].copy().erase())
        log(f"Omega length = {len(self.omegas)}")
        hunter = self.omegas[-1]
        if hunter.norm() > 1e-12:
            self.omegas[-2] = bch_product(hunter, self.omegas[-2])
        hunter.erase()
        H = self.H_0
        if bch.cross_terms_on():          # the gathered Omega and its F: the pair of the hunter's transformations
            self.cross_pairs = []
            for om in self.omegas[:-1]:
                H, F = bch_transform(H, om, carried=self.cross_pairs, want_F=True)
                self._keep_pair(self.cross_pairs, om, F)
        else:
            for om in self.omegas[:-1]:
                H = bch_transform(H, om)
        self.H_saved = H

    def cleanup_scratch(self):
        if not self.scratch:
            return
        for i in range(self.n_omega_written):
            try:
                os.remove(_omega_filename(self.scratch, i))
            except OSError:
                pass

    # ------------------------------------------------------------ solve
    def solve(self):
        if self.s < 1e-4:
            self.write_flow_status_header()
        if self.method in ("magnus", "magnus_euler"):
            self.solve_magnus_euler()
        else:
            raise NotImplementedError(f"IMSRGSolver method {self.method} is not implemented in pyimsrg")
        if self.hunter_gatherer:
            self.gather_omega()

    def solve_magnus_euler(self):
        # with storage devices (devices.py) H(0), the saved H, H(s) between steps and the Omegas are parked there;
        # the compute device holds eta and the operators of the commutator being evaluated
        devices.park(self.H_0)
        self.istep = 0
        self.generator.update(self.H_s, self.eta)
        if abs(self.omega_norm_max - self.norm_domega) < 1e-6:
            self.norm_domega += 1e-4
            log(f"adjusting norm_domega to {self.norm_domega} to avoid numerical trouble")
        self.Elast = self.H_0.zero
        self.write_flow_status()
        self.istep = 1
        while self.s < self.smax:
            norm_eta = self.eta.norm()
            if norm_eta < self.eta_criterion:
                break
            if norm_eta > 1e12 or abs(self.Elast) > 1e9:
                log(f"!!! Norm of eta is {norm_eta} E0 = {self.Elast}  things are clearly broken. Giving up.")
                self.H_s = self.H_s * float("inf")
                break
            norm_omega = self.omegas[-1].norm()
            if norm_omega > self.omega_norm_max:
                if self.hunter_gatherer:
                    self.gather_omega()
                else:
                    self.new_omega()
                norm_omega = 0.0
            if self.magnus_adaptive:
                self.ds = min(self.norm_domega / norm_eta, self.norm_domega / norm_eta / (norm_omega + 1.0e-9),
                              (self.omega_norm_max + 1e-5) / norm_eta, self.ds_max)
            self.ds = min(self.ds, self.smax - self.s)
            self.s += self.ds
            self.eta *= self.ds
            self.omegas[-1] = bch_product(self.eta, self.omegas[-1])
            devices.park(self.eta)         # (with storage devices) not needed until the next generator update
            if bch.cross_terms_on():      # split-Omega IMSRG(3f2): carry the pairs of the completed Omegas
                first = len(self.omegas) + self.n_omega_written < 2
                self.H_s, self._F_last = bch_transform(self.H_0 if first else self.H_saved, self.omegas[-1],
                                                       carried=None if first else self.cross_pairs, want_F=True)
                devices.stash(self._F_last)
            elif len(self.omegas) + self.n_omega_written < 2:
                self.H_s = bch_transform(self.H_0, self.omegas[-1])
            else:
                self.H_s = bch_transform(self.H_saved, self.omegas[-1])
            if norm_eta < 1.0 and self.generator.type == "shell-model-atan":
                self.generator.denominator_cutoff = 1e-6
            self.eta = devices.compute(self.eta)
            self.generator.update(self.H_s, self.eta)
            self.write_flow_status()
            self.Elast = self.H_s.zero
            self.istep += 1

    # ------------------------------------------------------------ transformations
    def transform(self, op):
        """e^Omega O e^-Omega with all Omegas (scratch files first, then in memory); op is not modified."""
        devices.park(self.eta)     # (with storage devices) only a template for the Omegas read back from scratch
        out = op                   # bch_transform works on a copy (in the storage pool when there is one)
        cross = bch.cross_terms_on()
        pairs = []                 # split-Omega IMSRG(3f2): (Omega_b, F_b) of this operator

        def step(out, omega):
            if not cross:
                return bch_transform(out, omega)
            res, F = bch_transform(out, omega, carried=pairs, want_F=True)
            self._keep_pair(pairs, omega, F)
            return res
        for i in range(self.n_omega_written):
            omega = self.eta.copy()
            load_operator_into(omega, _omega_filename(self.scratch, i))
            log(f"Transforming using {_omega_filename(self.scratch, i)}")
            out = step(out, omega)
            del omega
        for om in self.omegas:
            out = step(out, om)
        del pairs
        if out is op:
            out = op.copy()
        if out.particle_rank == 1:
            out.particle_rank = 2
        return out

    def calculate_perturbative_triples(self):
        """IMSRGSolver::CalculatePerturbativeTriples: E_T from W = [Omega, Htilde]_3b (solver/triples.py).

        Omega is the BCH product of the Omegas kept in memory (as imsrg++), Htilde = e^Omega H(0) e^-Omega with
        1/(i+1)! in place of 1/i!, and the denominators use the one-body part of H(s); E3max = 3 emax.
        """
        from . import bch as _bch
        from .triples import perturbative_triples
        omega = self.omegas[0]
        for om in self.omegas[1:]:
            omega = bch_product(omega, om)
        _bch.bch_skip_ieq1 = True
        try:
            Htilde = self.transform(self.H_0)
        finally:
            _bch.bch_skip_ieq1 = False
        return perturbative_triples(devices.compute(omega), devices.compute(Htilde), devices.compute(self.H_s).one)

    # ------------------------------------------------------------ output
    def write_flow_status_header(self):
        hdr = (f"{'i':>5}{'s':>12}{'E0':>16}{'||H||':>16}{' estim. err':>16}{'||Omega_1||':>16}{'||Omega_2||':>16}"
               f"{'||Omega_3||':>16}{'||Eta_1||':>16}{'||Eta_2||':>16}{'||Eta_3||':>16}{'Ncomm':>7}{'E(MP2)':>16}"
               f"{'N_Ops':>7}{'Walltime (s)':>16}")
        log(hdr)
        log("-" * len(hdr))
        if self.flowfile:
            with open(self.flowfile, "a") as f:
                f.write(hdr + "\n")

    def write_flow_status(self):
        H = self.H_s
        om = self.omegas[-1]
        line = (f"{self.istep:5d}{self.s:12.5f}{H.zero:16.9f}{H.norm():16.9f}{0.0:16.9f}"
                f"{om.one_body_norm():16.9f}{om.two_body_norm():16.9f}{om.three_body_norm():16.9f}"
                f"{self.eta.one_body_norm():16.9f}{self.eta.two_body_norm():16.9f}{self.eta.three_body_norm():16.9f}"
                f"{config.profiler.counter['N_Commutators']:7d}{mp2_energy(H):16.9f}{0:7d}"
                f"{time.time() - self.t_start:12.3f}")
        log(line)
        if self.flowfile:
            with open(self.flowfile, "a") as f:
                f.write(line + "\n")
