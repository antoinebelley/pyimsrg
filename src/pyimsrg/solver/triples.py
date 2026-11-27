"""Perturbative triples of IMSRG(3f2) (IMSRGSolver::CalculatePerturbativeTriples, comm223ss with
Commutator::perturbative_triples).

The induced three-body operator W = [Omega, Htilde]_3b, with Htilde = H + 1/2! [Omega,H] + 1/3! [Omega,[Omega,H]] + ...,
is never stored: for every three-body channel (J, parity, Tz) its elements between the occupied (n_i n_j n_k > 0)
and unoccupied ((1-n_i)(1-n_j)(1-n_k) > 0) three-body states are built and summed into

    E_T = sum_ch (2J+1)/36 sum_{b,k} s_b s_k n_b nbar_k |W_bk|^2 / (E_b - E_k)

with E_b the sum of the diagonal one-body energies of H(s) and s = 6, 3, 1 the symmetry factors of the states.

Three-body states and their conventions are those of imsrg++ (ModelSpace::Setup3bKets, ThreeBodyChannel):
|pqr; Jpq, J> with p <= q <= r, e_p+e_q+e_r <= E3max (3 emax for the triples), p,q,r of energy <= emax_3body.
An element is expanded over the permutations ABC, CBA, ACB of each state into |(I1 I2) J1', I3; J> with the
recoupling coefficients of ThreeBodyStorage, and the two sides are joined through one orbit a:

    W = sum hat(J1') hat(J2') {j6 ja J1'; j3 J J2'} [X^J1'(I1 I2, I6 a) Y^J2'(I3 a, I4 I5) - (X <-> Y)]

with unnormalized two-body elements.  Everything below the channel level is a vectorized gather.
"""
import itertools
import math

import numpy as np
import torch

from .. import config
from ..angmom.wigner import sixj_array
from ..commutator.tables import expand, gather, get_layout_tables, get_tables

SQRT2 = math.sqrt(2.0)
PAIR_CHUNK = 1 << 22         # (bra expansion, ket expansion, a) triples per chunk


class _SixJHalf:
    """t[i1, i2, J1, i3, iJ, J2] = {j1 j2 J1; j3 J J2} with j = i + 1/2 and the half-integer J = iJ + 1/2."""

    def __init__(self, ms, twoJ_max):
        nj = (ms.one_body_jmax + 1) // 2
        nJ2 = ms.Jmax + 1
        nJ3 = (twoJ_max - 1) // 2 + 1
        j2 = 2 * np.arange(nj) + 1
        J2 = 2 * np.arange(nJ2)
        tJ = 2 * np.arange(nJ3) + 1
        a, b, c, d, e, f = np.meshgrid(j2, j2, J2, j2, tJ, J2, indexing="ij")
        self.shape = a.shape
        self.t = config.to_device(sixj_array(a, b, c, d, e, f).reshape(-1))

    def index(self, i1, i2, J1, i3, iJ, J2):
        s = self.shape
        return ((((i1 * s[1] + i2) * s[2] + J1) * s[3] + i3) * s[4] + iJ) * s[5] + J2


def three_body_states(ms, e3max, emax_3body):
    """All three-body kets of imsrg++ with their channel: dict (twoJ, parity, twoTz) -> (p, q, r, Jpq) arrays."""
    e = 2 * ms.n + ms.l
    orbs = [i for i in range(ms.norbits) if e[i] <= emax_3body]
    if not orbs:
        return {}
    P, Q, R = np.array(list(itertools.combinations_with_replacement(orbs, 3)), dtype=np.int64).T
    keep = e[P] + e[Q] + e[R] <= e3max
    P, Q, R = P[keep], Q[keep], R[keep]
    j2, l, tz2 = ms.j2, ms.l, ms.tz2
    lo = np.abs(j2[P] - j2[Q]) // 2
    cnt = (j2[P] + j2[Q]) // 2 - lo + 1
    idx = np.repeat(np.arange(len(P)), cnt)
    Jpq = lo[idx] + (np.arange(len(idx)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    P, Q, R = P[idx], Q[idx], R[idx]
    ok = ~((P == Q) & (Jpq % 2 == 1)) & ~((P == Q) & (P == R) & (j2[P] == 1))
    P, Q, R, Jpq = P[ok], Q[ok], R[ok], Jpq[ok]
    # total J of each state: |2Jpq - jr| <= twoJ <= 2Jpq + jr
    lo = np.abs(2 * Jpq - j2[R])
    cnt = (2 * Jpq + j2[R] - lo) // 2 + 1
    idx = np.repeat(np.arange(len(P)), cnt)
    twoJ = lo[idx] + 2 * (np.arange(len(idx)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    P, Q, R, Jpq = P[idx], Q[idx], R[idx], Jpq[idx]
    jp, jq, jr = j2[P], j2[Q], j2[R]
    jsum = jp + jq + jr
    bad = (twoJ == jsum) & ((P == Q) | (P == R) | (Q == R))              # ThreeBodyChannel::CheckChannel_ket
    bad |= (P == Q) & (np.abs(twoJ - jr) == 2 * jp)
    bad |= (Q == R) & (np.abs(twoJ - jp) == 2 * jq)
    bad |= (P == Q) & (P == R) & (twoJ > 3 * jp - 3)
    keep = ~bad
    P, Q, R, Jpq, twoJ = P[keep], Q[keep], R[keep], Jpq[keep], twoJ[keep]
    par = (l[P] + l[Q] + l[R]) % 2
    tz = tz2[P] + tz2[Q] + tz2[R]
    out = {}
    key = (twoJ * 2 + par) * 8 + (tz + 3)
    order = np.argsort(key, kind="stable")
    key = key[order]
    bounds = np.flatnonzero(np.diff(key)) + 1
    for sl in np.split(np.arange(len(key)), bounds):
        if len(sl) == 0:
            continue
        o = order[sl]
        out[(int(twoJ[o[0]]), int(par[o[0]]), int(tz[o[0]]))] = (P[o], Q[o], R[o], Jpq[o])
    return out


def _expansions(ms, sixj, twoJ, P, Q, R, Jpq):
    """Expand the states over the permutations ABC, CBA, ACB into |(I1 I2) J1', I3; J>.

    Returns (state, I1, I2, I3, J1p, coef) numpy arrays, coef including the recoupling coefficient, the
    permutation phase, the sqrt(2) of unnormalized elements for I1 == I2 and the pair phase for I1 > I2.
    """
    j2 = ms.j2
    st_l, I1_l, I2_l, I3_l, J_l, c_l = [], [], [], [], [], []
    sid = np.arange(len(P))
    iJ = (twoJ - 1) // 2
    six = sixj.t.cpu().numpy() if not hasattr(sixj, "t_np") else sixj.t_np
    for perm in ("ABC", "CBA", "ACB"):
        if perm == "ABC":
            I1, I2, I3 = P, Q, R
        elif perm == "CBA":
            I1, I2, I3 = R, Q, P
        else:
            I1, I2, I3 = P, R, Q
        if perm == "ABC":
            ii, J1p, s = sid, Jpq, np.ones(len(P))
        else:
            lo = np.maximum(np.abs(j2[I1] - j2[I2]), np.abs(twoJ - j2[I3])) // 2
            hi = np.minimum(j2[I1] + j2[I2], twoJ + j2[I3]) // 2
            cnt = np.maximum(hi - lo + 1, 0)
            ii = np.repeat(sid, cnt)
            J1p = lo[ii] + (np.arange(len(ii)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            ja, jb, jc = j2[P[ii]], j2[Q[ii]], j2[R[ii]]
            J1 = Jpq[ii]
            hat = np.sqrt((2 * J1p + 1) * (2 * J1 + 1))
            xa, xb, xc = (ja - 1) // 2, (jb - 1) // 2, (jc - 1) // 2
            if perm == "CBA":            # -hat {ja jb J1; jc J J1'}
                s = -hat * six[sixj.index(xa, xb, J1, xc, iJ, J1p)]
            else:                        # (-1)^(jb+jc+J1'-J1) hat {jb ja J1; jc J J1'}
                ph = np.where(((jb + jc) // 2 + J1p - J1) % 2 == 0, 1.0, -1.0)
                s = ph * hat * six[sixj.index(xb, xa, J1, xc, iJ, J1p)]
            s = -s                       # odd permutation of fermion operators
        i1, i2, i3 = I1[ii], I2[ii], I3[ii]
        loc = ms.ket_local[J1p, i1, i2]
        s = s * np.where(i1 == i2, SQRT2, 1.0)
        ph12 = np.where(i1 > i2, np.where(((j2[i1] + j2[i2]) // 2 - J1p) % 2 == 0, -1.0, 1.0), 1.0)
        keep = (loc >= 0) & (s != 0)
        st_l.append(ii[keep]); I1_l.append(i1[keep]); I2_l.append(i2[keep]); I3_l.append(i3[keep])
        J_l.append(J1p[keep]); c_l.append((s * ph12)[keep])
    cat = np.concatenate
    return cat(st_l), cat(I1_l), cat(I2_l), cat(I3_l), cat(J_l), cat(c_l)


def _channel_energy(ms, tab, X, Y, lt, sixj, twoJ, bra_states, ket_states, e1, by_pt):
    """E_T contribution of one three-body channel."""
    P, Q, R, Jpq = bra_states
    Pk, Qk, Rk, Jk = ket_states
    nb, nk = len(P), len(Pk)
    if nb == 0 or nk == 0:
        return 0.0
    eb = _expansions(ms, sixj, twoJ, P, Q, R, Jpq)
    ek = _expansions(ms, sixj, twoJ, Pk, Qk, Rk, Jk)
    if len(eb[0]) == 0 or len(ek[0]) == 0:
        return 0.0
    dev = config.device
    N = ms.norbits
    ti = config.to_index
    sb, b1, b2, b3, bJ, bc = (ti(x) if i < 5 else config.to_device(x) for i, x in enumerate(eb))
    sk, k4, k5, k6, kJ, kc = (ti(x) if i < 5 else config.to_device(x) for i, x in enumerate(ek))
    chan, kloc, pph = tab.chan.reshape(-1), tab.ket_local.reshape(-1), tab.pair_phase.reshape(-1)
    bid = torch.diagonal(lt.bid).contiguous()
    # row (bra side) of X^J1', Y^J1' and column (ket side) of X^J2', Y^J2'
    ch12 = gather(chan, bJ * (N * N) + b1 * N + b2)
    row12 = gather(lt.offsets, gather(bid, ch12)) + gather(kloc, bJ * (N * N) + b1 * N + b2) * gather(lt.ncols, gather(bid, ch12))
    ch45 = gather(chan, kJ * (N * N) + k4 * N + k5)
    col45 = gather(kloc, kJ * (N * N) + k4 * N + k5)
    par_a = (tab.l[b1] + tab.l[b2]) % 2                    # parity and Tz of (I1 I2) = those of (I6 a)
    tz_a12 = tab.tz2[b1] + tab.tz2[b2]
    iJ = (twoJ - 1) // 2
    hat_b = torch.sqrt(2.0 * bJ + 1)
    hat_k = torch.sqrt(2.0 * kJ + 1)
    z = torch.zeros(nb * nk, dtype=config.DTYPE, device=dev)
    xd, yd = X.two.data, Y.two.data
    nEk = len(sk)
    per_bra = max(1, PAIR_CHUNK // max(1, nEk * 4))
    for s0 in range(0, len(sb), per_bra):
        s1 = min(s0 + per_bra, len(sb))
        # all (bra expansion, ket expansion) pairs of the chunk
        ib = torch.arange(s0, s1, device=dev).repeat_interleave(nEk)
        ik = torch.arange(nEk, device=dev).repeat(s1 - s0)
        # orbit a: parity and Tz fixed by the channel of (I1 I2) and I6
        pa = (gather(par_a, ib) + gather(tab.l, gather(k6, ik))) % 2
        ta = gather(tz_a12, ib) - gather(tab.tz2, gather(k6, ik))
        ok = (ta == -1) | (ta == 1)
        ib, ik, pa, ta = ib[ok], ik[ok], pa[ok], ta[ok]
        grp = pa * 2 + (ta + 1) // 2
        cnt = by_pt["count"][grp]
        ei, pos = expand(torch.zeros_like(cnt), cnt)
        a = gather(by_pt["orbits"], gather(by_pt["start"][grp], ei) + pos)
        ib, ik = gather(ib, ei), gather(ik, ei)
        I3, I6 = gather(b3, ib), gather(k6, ik)
        J1p, J2p = gather(bJ, ib), gather(kJ, ik)
        # (I6 a) in the channel of (I1 I2) at J1', (I3 a) in the channel of (I4 I5) at J2'
        k6a = J1p * (N * N) + I6 * N + a
        k3a = J2p * (N * N) + I3 * N + a
        l6a, l3a = gather(kloc, k6a), gather(kloc, k3a)
        c12, c45 = gather(ch12, ib), gather(ch45, ik)
        good = (l6a >= 0) & (l3a >= 0) & (gather(chan, k6a) == c12) & (gather(chan, k3a) == c45)
        j6, j3, ja = tab.j2[I6], tab.j2[I3], tab.j2[a]
        good &= (torch.abs(j6 - ja) <= 2 * J1p) & (2 * J1p <= j6 + ja) & (torch.abs(j3 - ja) <= 2 * J2p) & (2 * J2p <= j3 + ja)
        if not bool(good.any()):
            continue
        sel = torch.nonzero(good).squeeze(1)
        ib, ik, a, I3, I6, J1p, J2p, l6a, l3a, c45 = (t[sel] for t in (ib, ik, a, I3, I6, J1p, J2p, l6a, l3a, c45))
        k6a, k3a = k6a[sel], k3a[sel]
        x6a = gather(row12, ib) + l6a
        r3a = gather(lt.offsets, gather(bid, c45)) + l3a * gather(lt.ncols, gather(bid, c45)) + gather(col45, ik)
        ph = gather(pph, k6a) * gather(pph, k3a)
        ph = ph * torch.where(I6 == a, SQRT2, 1.0) * torch.where(I3 == a, SQRT2, 1.0)
        s6 = sixj.t[sixj.index(tab.jidx[I6], tab.jidx[a], J1p, tab.jidx[I3], iJ, J2p)]
        w = gather(bc, ib) * gather(kc, ik) * gather(hat_b, ib) * gather(hat_k, ik) * s6 * ph
        val = w * (gather(xd, x6a) * gather(yd, r3a) - gather(yd, x6a) * gather(xd, r3a))
        z.index_add_(0, gather(sb, ib) * nk + gather(sk, ik), val)
    z = z.view(nb, nk)
    occ = ms.occ

    def props(Pa, Qa, Ra):
        n_ = occ[Pa] * occ[Qa] * occ[Ra]
        u_ = (1 - occ[Pa]) * (1 - occ[Qa]) * (1 - occ[Ra])
        s_ = np.where((Pa == Qa) & (Pa == Ra), 1.0, np.where((Pa == Qa) | (Pa == Ra) | (Qa == Ra), 3.0, 6.0))
        return n_, u_, s_

    nb_, ub_, sb_ = props(P, Q, R)
    nk_, uk_, sk_ = props(Pk, Qk, Rk)
    Eb = e1[P] + e1[Q] + e1[R]
    Ek = e1[Pk] + e1[Qk] + e1[Rk]
    # pair factor of imsrg++, f = n_b nbar_k - nbar_b n_k, pairs with |f| < 1e-8 skipped.  A pair whose two states are
    # both occupied and unoccupied (fractional occupations) is met from both sides: weight 1/2 each.
    f = nb_[:, None] * uk_[None, :] - ub_[:, None] * nk_[None, :]
    twice = (ub_[:, None] > 1e-8) & (nk_[None, :] > 1e-8)
    use = np.abs(f) >= 1e-8
    den = np.where(use, Eb[:, None] - Ek[None, :], 1.0)
    fac = np.where(use, f * sb_[:, None] * sk_[None, :] / den / np.where(twice, 2.0, 1.0), 0.0)
    return (twoJ + 1) / 36.0 * float(torch.sum(config.to_device(fac) * z * z))


def perturbative_triples(X, Y, e1, e3max=None):
    """E_T from comm223ss(X, Y, Wbar) with perturbative_triples: X = Omega, Y = Htilde, e1 the one-body energies
    (diagonal of a matrix or vector).  e3max defaults to 3 emax (IMSRGSolver::CalculatePerturbativeTriples).

    As in imsrg++, the three-body orbits are all orbits up to emax (ModelSpace::SetEmax3Body does not change them).
    """
    if not (X.is_scalar and Y.is_scalar):
        raise NotImplementedError("Perturbative triples are implemented for scalar operators")
    if X.reduced or Y.reduced:
        raise ValueError("comm223ss with reduced matrix elements")
    if X.two_body_norm() * Y.two_body_norm() < 1e-6:
        return 0.0
    ms = X.ms
    e3max = 3 * ms.emax if e3max is None else e3max
    with config.profiler.time("PerturbativeTriples"):
        tab = get_tables(ms)
        lt = get_layout_tables(X.layout)
        if isinstance(e1, torch.Tensor):
            e1 = e1.cpu().numpy()
        e1 = np.asarray(e1, dtype=np.float64)
        if e1.ndim == 2:
            e1 = np.diagonal(e1).copy()
        states = three_body_states(ms, e3max, ms.emax)
        if not states:
            return 0.0
        twoJ_max = max(k[0] for k in states)
        sixj = _SixJHalf(ms, twoJ_max)
        sixj.t_np = sixj.t.cpu().numpy()
        # orbits grouped by (parity, Tz) for the orbit a
        groups = [[i for i in range(ms.norbits) if ms.l[i] % 2 == p and ms.tz2[i] == t] for p in (0, 1) for t in (-1, 1)]
        by_pt = {"orbits": config.to_index(np.array([i for g in groups for i in g], dtype=np.int64)),
                 "count": config.to_index(np.array([len(g) for g in groups], dtype=np.int64)),
                 "start": config.to_index(np.cumsum([0] + [len(g) for g in groups[:-1]]).astype(np.int64))}
        occ = ms.occ
        E = 0.0
        for (twoJ, par, tz), (P, Q, R, Jpq) in states.items():
            n3 = occ[P] * occ[Q] * occ[R]
            u3 = (1 - occ[P]) * (1 - occ[Q]) * (1 - occ[R])
            bra = n3 > 1e-8
            ket = u3 > 1e-8
            if not bra.any() or not ket.any():
                continue
            E += _channel_energy(ms, tab, X, Y, lt, sixj, twoJ, (P[bra], Q[bra], R[bra], Jpq[bra]),
                                 (P[ket], Q[ket], R[ket], Jpq[ket]), e1, by_pt)
        return E
