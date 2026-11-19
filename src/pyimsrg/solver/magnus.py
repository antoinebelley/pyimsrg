"""Magnus IMSRG solver (port of IMSRGSolver::Solve_magnus_euler and friends)."""
import os
import time

import numpy as np
import torch

from .. import config
from ..config import log
from .bch import bch_product, bch_transform
from .generator import Generator


def mp2_energy(H):
    """Second-order MBPT energy (Operator::GetMP2_Energy)."""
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


def _omega_filename(scratch, n):
    return os.path.join(scratch, f"OMEGA_{os.getpid():06d}{n:03d}.npz")


def save_operator(op, filename):
    np.savez(filename, zero=op.zero, one=op.one.cpu().numpy(), two=op.two.data.cpu().numpy())


def load_operator_into(op, filename):
    d = np.load(filename)
    op.zero = float(d["zero"])
    op.one = config.to_device(d["one"])
    op.two.data = config.to_device(d["two"])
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
            self.new_omega()
        if self.magnus_adaptive:
            self.ds = self.ds_0

    def set_denominator_partitioning(self, dp):
        self.generator.set_denominator_partitioning(dp)

    # ------------------------------------------------------------ omega bookkeeping
    def new_omega(self):
        self.H_saved = self.H_s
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

    def solve_magnus_euler(self):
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
                self.new_omega()
                norm_omega = 0.0
            if self.magnus_adaptive:
                self.ds = min(self.norm_domega / norm_eta, self.norm_domega / norm_eta / (norm_omega + 1.0e-9),
                              (self.omega_norm_max + 1e-5) / norm_eta, self.ds_max)
            self.ds = min(self.ds, self.smax - self.s)
            self.s += self.ds
            self.eta *= self.ds
            self.omegas[-1] = bch_product(self.eta, self.omegas[-1])
            if len(self.omegas) + self.n_omega_written < 2:
                self.H_s = bch_transform(self.H_0, self.omegas[-1])
            else:
                self.H_s = bch_transform(self.H_saved, self.omegas[-1])
            if norm_eta < 1.0 and self.generator.type == "shell-model-atan":
                self.generator.denominator_cutoff = 1e-6
            self.generator.update(self.H_s, self.eta)
            self.write_flow_status()
            self.Elast = self.H_s.zero
            self.istep += 1

    # ------------------------------------------------------------ transformations
    def transform(self, op):
        """e^Omega O e^-Omega with all Omegas (scratch files first, then in memory)."""
        out = op.copy()
        if out.particle_rank == 1:
            out.particle_rank = 2
        for i in range(self.n_omega_written):
            omega = self.eta.copy()
            load_operator_into(omega, _omega_filename(self.scratch, i))
            log(f"Transforming using {_omega_filename(self.scratch, i)}")
            out = bch_transform(out, omega)
        for om in self.omegas:
            out = bch_transform(out, om)
        return out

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
                f"{om.one_body_norm():16.9f}{om.two_body_norm():16.9f}{0.0:16.9f}"
                f"{self.eta.one_body_norm():16.9f}{self.eta.two_body_norm():16.9f}{0.0:16.9f}"
                f"{config.profiler.counter['N_Commutators']:7d}{mp2_energy(H):16.9f}{0:7d}"
                f"{time.time() - self.t_start:12.3f}")
        log(line)
        if self.flowfile:
            with open(self.flowfile, "a") as f:
                f.write(line + "\n")
