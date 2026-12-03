"""IMSRG generators (port of Generator.cc).

Supported: white, atan, imaginary-time, wegner, qtransfer-atan(_n) for core
(single-reference) decoupling; shell-model, shell-model-atan,
shell-model-imaginary-time, shell-model-wegner for valence-space decoupling.
Denominators use Epstein-Nesbet (default), Moller-Plesset or MP_isospin
partitioning.  Everything is vectorized per two-body channel.
"""
import math

import numpy as np
import torch

from .. import config
from ..kernels import diag_ket_entries
from ..physconst import HBARC, M_NUCLEON


def _white(H, D):
    return H / D


def _atan(H, D):
    return 0.5 * torch.atan(2 * H / D)


def _imaginary_time(H, D):
    return H * torch.sign(D)


def _wegner(H, D):
    return H * D


def _qtransfer_atan(n):
    def f(H, D):
        return torch.pow(torch.abs(D) * M_NUCLEON / HBARC / HBARC, 0.5 * n) * _atan(H, D)
    return f


SINGLE_REF = {"white": _white, "atan": _atan, "imaginary-time": _imaginary_time, "wegner": _wegner,
              "qtransfer-atan": _qtransfer_atan(1)}
SHELL_MODEL = {"shell-model": _white, "shell-model-atan": _atan, "shell-model-imaginary-time": _imaginary_time,
               "shell-model-wegner": _wegner}


def monopole_matrix(H):
    """Vbar[p,q] = GetTBMEmonopole(p,q,p,q) = (1+d_pq) sum_J (2J+1) V^J_pqpq / ((2jp+1)(2jq+1))."""
    ms = H.ms
    flat, Js, ps, qs = diag_ket_entries(H.layout)
    N = ms.norbits
    vals = H.two.data[config.to_index(flat)] * config.to_device(2.0 * Js + 1)
    W = torch.zeros(N * N, dtype=config.DTYPE, device=H.one.device)
    W.index_add_(0, config.to_index(ps * N + qs), vals)
    W = W.view(N, N)
    W = W + W.T - torch.diag(torch.diagonal(W))
    jf = config.to_device(ms.j2 + 1.0)
    fac = 1.0 + torch.eye(N, dtype=config.DTYPE, device=W.device)
    return W * fac / (jf[:, None] * jf[None, :])


class Generator:
    def __init__(self, gen_type="white"):
        self.type = gen_type
        self.denominator_cutoff = 1e-6
        self.denominator_delta = 0.0
        self.denominator_delta_index = -1
        self.partitioning = "Epstein_Nesbet"
        self.only_2b_eta = False
        self.only_1b_eta = False      # Generator::SetOnly1bEta: no two- and three-body eta

    def set_type(self, t):
        self.type = t

    def set_denominator_partitioning(self, dp):
        if dp in ("Moller_Plesset", "Moller-Plesset", "MollerPlesset", "MP"):
            self.partitioning = "Moller_Plesset"
        elif dp == "MP_isospin":
            self.partitioning = "MP_isospin"
        else:
            self.partitioning = "Epstein_Nesbet"

    def _etafunc(self):
        t = self.type
        if t in SINGLE_REF:
            return SINGLE_REF[t], "single"
        if t in SHELL_MODEL:
            return SHELL_MODEL[t], "shell"
        if t.startswith("qtransfer-atan_"):
            return _qtransfer_atan(int(t.split("_")[1])), "single"
        raise ValueError(f"Unknown generator type {t}")

    # ------------------------------------------------------------------ denominators
    def _prepare(self, H):
        ms = H.ms
        self.h1 = torch.diagonal(H.one).clone()
        if self.partitioning == "MP_isospin":
            partner = np.array([ms.get_orbit_index(int(ms.n[i]), int(ms.l[i]), int(ms.j2[i]), -int(ms.tz2[i])) for i in range(ms.norbits)])
            self.h1_partner = self.h1[config.to_index(partner)]
        self.Vmon = monopole_matrix(H) if self.partitioning == "Epstein_Nesbet" else None
        self.n = config.to_device(ms.occ)

    def _cut(self, D):
        return torch.where(torch.abs(D) < self.denominator_cutoff, torch.full_like(D, self.denominator_cutoff), D)

    def denom1b(self, i, a):
        D = self.h1[i] - self.h1[a]
        if self.partitioning == "Epstein_Nesbet":
            D = D + (self.n[i] - self.n[a]) * self.Vmon[i, a]
        elif self.partitioning == "MP_isospin":
            D = (D + self.h1_partner[i] - self.h1_partner[a]) / 2
        if self.denominator_delta_index != -1:
            m = (self.denominator_delta_index == -12345) | (i == self.denominator_delta_index) | (a == self.denominator_delta_index)
            D = D + torch.where(m, self.denominator_delta, 0.0)
        return self._cut(D)

    def denom2b(self, i, j, k, l):
        """Broadcasted Get2bDenominator for bra (i,j) and ket (k,l)."""
        h = self.h1
        D = h[i] + h[j] - h[k] - h[l]
        if self.partitioning == "MP_isospin":
            hp = self.h1_partner
            D = (D + hp[i] + hp[j] - hp[k] - hp[l]) / 2
        if self.denominator_delta_index == -12345:
            D = D + self.denominator_delta
        if self.partitioning == "Epstein_Nesbet":
            n, V = self.n, self.Vmon
            D = (D + (1 - n[i] - n[j]) * V[i, j] - (1 - n[k] - n[l]) * V[k, l]
                 + (n[i] - n[k]) * V[i, k] + (n[i] - n[l]) * V[i, l]
                 + (n[j] - n[k]) * V[j, k] + (n[j] - n[l]) * V[j, l])
        return self._cut(D)

    # ------------------------------------------------------------------ update
    def update(self, H, Eta, H_denom=None):
        """Eta = eta(H) (Generator::Update).

        With ``H_denom`` the energy denominators are those of H_denom and the numerators those of H
        (Generator::UpdateGeneral, used by the perturbative Magnus expansion of solver/mbpt.py).
        """
        from .. import devices
        H, H_denom = devices.compute(H), devices.compute(H_denom)
        devices.unpark(Eta)
        Eta.erase()
        f, kind = self._etafunc()
        self._prepare(H if H_denom is None else H_denom)
        ms = H.ms
        ti = config.to_index
        if kind == "single":
            core = ms.core
            others = ms.valence + ms.qspace
            pairs_i = [i for a in core for i in others]
            pairs_a = [a for a in core for i in others]
            self._set_1b(H, Eta, f, ti(np.array(pairs_i, dtype=np.int64)), ti(np.array(pairs_a, dtype=np.int64)))
            if self.only_1b_eta:
                return
            self._eta_2b(H, Eta, f, kind)
        else:
            cv = ms.core + ms.valence
            vq = ms.valence + ms.qspace
            val = set(ms.valence)
            pi, pa = [], []
            for a in cv:
                for i in vq:
                    if i == a:
                        continue
                    if a in val and i in val and i > a:
                        continue  # overwritten later in the C++ loop order
                    pi.append(i)
                    pa.append(a)
            self._set_1b(H, Eta, f, ti(np.array(pi, dtype=np.int64)), ti(np.array(pa, dtype=np.int64)))
            if self.only_1b_eta:
                return
            self._eta_2b(H, Eta, f, kind)
        if Eta.particle_rank > 2 and H.particle_rank > 2 and not self.only_2b_eta:
            self._set_3b(H, Eta, f, kind)

    def _eta_2b(self, H, Eta, f, kind):
        """Two-body part of a (scalar) generator: pp'|hh' (single reference) or pp'|cc,cv + qq,qv|vv (shell model)."""
        ms = H.ms
        for ib, (chb, chk) in enumerate(Eta.layout.blocks):
            tbc = ms.channels[chb]
            if kind == "single":
                self._set_2b(H, Eta, f, ib, tbc, np.concatenate([tbc.kets_qq, tbc.kets_vv, tbc.kets_qv]), tbc.kets_cc)
            else:
                self._set_2b(H, Eta, f, ib, tbc, np.concatenate([tbc.kets_vv, tbc.kets_qv, tbc.kets_qq]),
                             np.concatenate([tbc.kets_cc, tbc.kets_vc]))
                self._set_2b(H, Eta, f, ib, tbc, np.concatenate([tbc.kets_qv, tbc.kets_qq]), tbc.kets_vv)

    def _set_3b(self, H, Eta, f, kind):
        """ConstructGenerator_SingleRef_3body (ppp|ccc) / ConstructGenerator_ShellModel_3body (ppp|ccc, ppp|ccv,
        ppp|cvv, ppp|vvv except vvv|vvv; p = v or q), denominators h_a + h_b + h_c - h_i - h_j - h_k."""
        E3 = Eta.allocate_three()
        if H.three is None:
            return
        ms = H.ms
        cvq = np.full(ms.norbits, 2, dtype=np.int64)
        cvq[list(ms.core)] = 0
        cvq[list(ms.valence)] = 1
        sp = E3.space
        h = self.h1
        for ib, (chb, chk) in enumerate(E3.layout.blocks):
            if chb != chk:
                continue
            c = sp.channels[chb]
            o = np.stack([cvq[c.p], cvq[c.q], cvq[c.r]], axis=1)
            if kind == "single":
                bra, ket = np.all(o > 0, axis=1), np.all(o == 0, axis=1)
                M = bra[:, None] & ket[None, :]
            else:
                p_, cv, vv = np.all(o > 0, axis=1), np.all(o < 2, axis=1), np.all(o == 1, axis=1)
                M = (p_[:, None] & cv[None, :]) | (cv[:, None] & p_[None, :])
                M &= ~(vv[:, None] & vv[None, :])
            if not M.any():
                continue
            ti = config.to_index
            e = h[ti(c.p)] + h[ti(c.q)] + h[ti(c.r)]
            D = e[:, None] - e[None, :]
            Mt = torch.as_tensor(M, device=config.device)
            eta = torch.where(Mt, f(H.three.get_block(chb, chk), D), 0.0)
            if kind == "single":
                eta = eta - eta.T
            E3.block(ib).copy_(eta)

    def _set_1b(self, H, Eta, f, i, a):
        if i.numel() == 0:
            return
        D = self.denom1b(i, a)
        e1 = f(H.one[i, a], D)
        e2 = f(H.one[a, i], -D)
        Eta.one[i, a] = e1
        Eta.one[a, i] = e2

    def _set_2b(self, H, Eta, f, ib, tbc, bras, kets):
        if len(bras) == 0 or len(kets) == 0:
            return
        ti = config.to_index
        bra = ti(bras)
        ket = ti(kets)
        i = ti(tbc.p[bras])[:, None]
        j = ti(tbc.q[bras])[:, None]
        k = ti(tbc.p[kets])[None, :]
        l = ti(tbc.q[kets])[None, :]
        D = self.denom2b(i, j, k, l)
        H2 = H.two.block(ib)
        E2 = Eta.two.block(ib)
        eta = f(H2[bra[:, None], ket[None, :]], D)
        E2[bra[:, None], ket[None, :]] = eta
        E2[ket[:, None], bra[None, :]] = -eta.T
