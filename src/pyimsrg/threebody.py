"""Three-body operators in the proton-neutron jj-coupled basis (port of ThreeBodyStorage_pn and its helpers).

Conventions are those of imsrg++ (ModelSpace::Setup3bKets, ThreeBodyChannel, ThreeBodyStorage):

* a ket is |pqr; Jpq, J> with p <= q <= r (orbit indices), e_p+e_q+e_r <= E3max, Jpq even if p == q, and the
  exclusions of ThreeBodyChannel::CheckChannel_ket for stretched states with repeated orbits;
* channels (2J, parity, 2Tz) are ordered as in imsrg++, and so are the kets of a channel (p, q, r, Jpq);
* an element with orbits in any order is obtained by sorting the orbits and summing over the recoupled Jab
  (ThreeBodyStorage::GetKetIndex_withRecoupling with RecouplingCoefficient and PermutationPhase).

Storage: one dense block per pair of channels (ch_bra <= ch_ket) allowed by the symmetries of the operator,
all in one flat float64 tensor (the C++ code stores triangles; the full blocks make the commutators matrix
products).  The norm is that of the packed C++ storage (sum of the squares of the stored triangle).
"""
import itertools

import numpy as np
import torch

from . import config
from .angmom.wigner import sixj_array
from .commutator.tables import expand, gather

# permutation cases of ThreeBodyStorage (the order is irrelevant here, the names follow imsrg++)
ABC, BCA, CAB, ACB, BAC, CBA = range(6)
PERM_PHASE = np.array([1, 1, 1, -1, -1, -1])           # odd permutations of fermion operators


class SixJHalf:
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
        self.t_np = sixj_array(a, b, c, d, e, f).reshape(-1)
        self.t = config.to_device(self.t_np)

    def index(self, i1, i2, J1, i3, iJ, J2):
        s = self.shape
        return ((((i1 * s[1] + i2) * s[2] + J1) * s[3] + i3) * s[4] + iJ) * s[5] + J2


class SixJIntHalf:
    """t[J1, J2, J3, i1, i2, iJ] = {J1 J2 J3; j1 j2 J} with integer J1, J2, J3 and half-integer j1, j2 (j = i + 1/2)
    and J = iJ + 1/2 (the particle-hole recoupling of the three-body commutators)."""

    def __init__(self, ms, twoJ_max):
        nj = (ms.one_body_jmax + 1) // 2
        nJ2 = ms.Jmax + 1
        nJ3 = (twoJ_max - 1) // 2 + 1
        J2 = 2 * np.arange(nJ2)
        j2 = 2 * np.arange(nj) + 1
        tJ = 2 * np.arange(nJ3) + 1
        a, b, c, d, e, f = np.meshgrid(J2, J2, J2, j2, j2, tJ, indexing="ij")
        self.shape = a.shape
        self.t_np = sixj_array(a, b, c, d, e, f).reshape(-1)
        self.t = config.to_device(self.t_np)

    def index(self, J1, J2, J3, i1, i2, iJ):
        s = self.shape
        return ((((J1 * s[1] + J2) * s[2] + J3) * s[3] + i1) * s[4] + i2) * s[5] + iJ


class SixJBig:
    """t[i1, iA, J1, i2, iB, J2] = {j1 A J1; j2 B J2} with one-body j1, j2 (j = i + 1/2), half-integer A, B up to
    twoJ_max (A = iA + 1/2) and integer J1, J2 (the pph recoupling of comm333_pph_hhpss)."""

    def __init__(self, ms, twoJ_max):
        nj = (ms.one_body_jmax + 1) // 2
        nJ2 = ms.Jmax + 1
        nJ3 = (twoJ_max - 1) // 2 + 1
        j2 = 2 * np.arange(nj) + 1
        tJ = 2 * np.arange(nJ3) + 1
        J2 = 2 * np.arange(nJ2)
        a, b, c, d, e, f = np.meshgrid(j2, tJ, J2, j2, tJ, J2, indexing="ij")
        self.shape = a.shape
        self.t_np = sixj_array(a, b, c, d, e, f).reshape(-1)
        self.t = config.to_device(self.t_np)

    def index(self, i1, iA, J1, i2, iB, J2):
        s = self.shape
        return ((((i1 * s[1] + iA) * s[2] + J1) * s[3] + i2) * s[4] + iB) * s[5] + J2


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


class ThreeBodyChannel:
    def __init__(self, index, twoJ, parity, twoTz, p, q, r, Jpq):
        self.index, self.twoJ, self.parity, self.twoTz = index, twoJ, parity, twoTz
        self.p, self.q, self.r, self.Jpq = p, q, r, Jpq
        self.nkets = len(p)

    def __repr__(self):
        return f"ThreeBodyChannel(2J={self.twoJ}, parity={self.parity}, 2Tz={self.twoTz}, nkets={self.nkets})"


class ThreeBodySpace:
    """The three-body channels and kets of a model space for given E3max and emax_3body."""

    def __init__(self, ms, e3max, emax_3body=None):
        self.ms = ms
        self.e3max = e3max
        self.emax_3body = ms.emax if emax_3body is None else emax_3body
        states = three_body_states(ms, e3max, ms.emax)       # kets from all orbits (orbits_3body_space_)
        self.channels = []
        for key in sorted(states):                             # (twoJ, parity, twoTz) as the C++ std::set
            P, Q, R, Jpq = states[key]
            self.channels.append(ThreeBodyChannel(len(self.channels), *key, P, Q, R, Jpq))
        self.lookup = {(c.twoJ, c.parity, c.twoTz): c.index for c in self.channels}
        N = ms.norbits
        self.keymax = N * N * N * (ms.Jmax + 1)
        self.twoJ_max = max((c.twoJ for c in self.channels), default=1)
        # dense channel index [ (twoJ-1)/2, parity, (twoTz+3)/2 ]
        chan = -np.ones(((self.twoJ_max - 1) // 2 + 1, 2, 4), dtype=np.int64)
        for c in self.channels:
            chan[(c.twoJ - 1) // 2, c.parity, (c.twoTz + 3) // 2] = c.index
        self.chan_np = chan
        self.chan_t = config.to_index(chan.reshape(-1))
        keys = [c.index * self.keymax + self._key(c.p, c.q, c.r, c.Jpq) for c in self.channels]
        self.keys = config.to_index(np.concatenate(keys) if keys else np.zeros(0, dtype=np.int64))
        self.start = config.to_index(np.cumsum([0] + [c.nkets for c in self.channels[:-1]]).astype(np.int64))
        self._sixj = None

    def _key(self, p, q, r, Jpq):
        N = self.ms.norbits
        return ((p * N + q) * N + r) * (self.ms.Jmax + 1) + Jpq

    @property
    def sixj(self):
        """{j1 j2 J1; j3 J J2} table; J covers the three-body J and every one-body j."""
        if self._sixj is None:
            self._sixj = SixJHalf(self.ms, max(self.twoJ_max, self.ms.one_body_jmax, 1))
        return self._sixj

    @property
    def twoJ_pph(self):
        """Largest 2J of a pair coupled to one orbit, |(ab)Jab, c; J>, without the E3max cut."""
        return max(2 * self.ms.Jmax + self.ms.one_body_jmax, self.twoJ_max)

    @property
    def sixj_big(self):
        """{j1 A J1; j2 B J2} table, see SixJBig."""
        if getattr(self, "_sixj_big", None) is None:
            self._sixj_big = SixJBig(self.ms, self.twoJ_pph)
        return self._sixj_big

    @property
    def sixj_ph(self):
        """{J1 J2 J3; j1 j2 J} table (integer top row), see SixJIntHalf."""
        if getattr(self, "_sixj_ph", None) is None:
            self._sixj_ph = SixJIntHalf(self.ms, max(self.twoJ_max, 1))
        return self._sixj_ph

    def channel_index(self, twoJ, parity, twoTz):
        """Vectorized channel index (-1 if absent); torch int64 inputs."""
        iJ = (twoJ - 1) // 2
        ok = (twoJ >= 1) & (iJ < self.chan_np.shape[0])
        flat = torch.where(ok, (iJ * 2 + parity) * 4 + (twoTz + 3) // 2, 0)
        return torch.where(ok, gather(self.chan_t, flat), -1)

    def local_index(self, ch, p, q, r, Jpq):
        """Local index of the sorted ket (p <= q <= r, Jpq) in channel ch (-1 if absent)."""
        if len(self.keys) == 0:
            return torch.full_like(p, -1)
        N = self.ms.norbits
        k = ch * self.keymax + ((p * N + q) * N + r) * (self.ms.Jmax + 1) + Jpq
        pos = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        found = (gather(self.keys, pos) == k) & (ch >= 0)
        return torch.where(found, pos - gather(self.start, ch.clamp(min=0)), -1)

    # -------------------------------------------------------------------------------------------- recoupling
    def ket_expansion(self, a, b, c, Jab, twoJ):
        """|(a b)Jab, c; J> = sum coef |sorted kets>  (GetKetIndex_withRecoupling with the permutation phase).

        Inputs: int64 tensors.  Returns (element index, channel, local index, coef) for every term.
        """
        ms = self.ms
        dev = config.device
        tab_j2 = config.to_index(ms.j2)
        e = config.to_index(2 * ms.n + ms.l)
        tz2 = config.to_index(ms.tz2)
        l = config.to_index(ms.l)
        ja_in, jb_in, jc_in = tab_j2[a], tab_j2[b], tab_j2[c]
        # IsKetValid
        valid = (e[a] <= self.emax_3body) & (e[b] <= self.emax_3body) & (e[c] <= self.emax_3body)
        valid &= e[a] + e[b] + e[c] <= self.e3max
        valid &= (2 * Jab >= torch.abs(ja_in - jb_in)) & (2 * Jab <= ja_in + jb_in)
        valid &= (twoJ >= torch.abs(2 * Jab - jc_in)) & (twoJ <= 2 * Jab + jc_in)
        # SortOrbits
        x = torch.stack([a, b, c], dim=1)
        s, _ = torch.sort(x, dim=1)
        A, B, C = s[:, 0], s[:, 1], s[:, 2]
        case = torch.where(a == A, torch.where(b == B, ABC, ACB),
                           torch.where(a == B, torch.where(b == A, BAC, BCA), torch.where(b == A, CAB, CBA)))
        ja, jb, jc = tab_j2[A], tab_j2[B], tab_j2[C]
        lo = torch.maximum(torch.abs(ja - jb), torch.abs(jc - twoJ)) // 2
        hi = torch.minimum(ja + jb, jc + twoJ) // 2
        empty = ((a == b) & (Jab % 2 == 1)) | ((a == b) & (Jab > ja_in - 1)) | ((a == b) & (a == c) & (twoJ > 3 * ja - 3))
        empty |= (twoJ == ja + jb + jc) & ((A == B) | (A == C) | (B == C))
        cnt = torch.where(valid & ~empty, (hi - lo + 1).clamp(min=0), 0)
        ei, Jp = expand(lo, cnt)
        A_, B_, C_ = gather(A, ei), gather(B, ei), gather(C, ei)
        keep = ~((A_ == B_) & (Jp % 2 == 1))
        ei, Jp, A_, B_, C_ = ei[keep], Jp[keep], A_[keep], B_[keep], C_[keep]
        tJ = gather(twoJ, ei)
        par = (l[A_] + l[B_] + l[C_]) % 2
        tz = tz2[A_] + tz2[B_] + tz2[C_]
        ch = self.channel_index(tJ, par, tz)
        loc = self.local_index(ch, A_, B_, C_, Jp)
        coef = recoupling_coefficient(self, gather(case, ei), A_, B_, C_, gather(Jab, ei), Jp, tJ)
        coef = coef * config.to_device(PERM_PHASE)[gather(case, ei)]
        ok = (loc >= 0) & (torch.abs(coef) >= 1e-10)
        return ei[ok], ch[ok], loc[ok], coef[ok]


def recoupling_coefficient(space, case, A, B, C, Jab_in, Jab, twoJ):
    """ThreeBodyStorage::RecouplingCoefficient(case, ja, jb, jc, Jab_in, Jab, twoJ) for the sorted orbits A, B, C."""
    ms = space.ms
    j2 = config.to_index(ms.j2)
    ja, jb, jc = j2[A], j2[B], j2[C]
    xa, xb, xc = (ja - 1) // 2, (jb - 1) // 2, (jc - 1) // 2
    iJ = (twoJ - 1) // 2
    six = space.sixj
    hat = torch.sqrt((2.0 * Jab_in + 1) * (2.0 * Jab + 1))
    s_ab = six.t[six.index(xa, xb, Jab, xc, iJ, Jab_in)]          # {ja jb Jab; jc J Jab_in}
    s_ba = six.t[six.index(xb, xa, Jab, xc, iJ, Jab_in)]          # {jb ja Jab; jc J Jab_in}

    def ph(x):
        return torch.where(x % 2 == 0, 1.0, -1.0)

    same = (Jab == Jab_in).to(config.DTYPE)
    out = torch.zeros(len(A), dtype=config.DTYPE, device=config.device)
    out = torch.where(case == ABC, same, out)
    out = torch.where(case == BAC, same * ph((ja + jb) // 2 - Jab), out)
    out = torch.where(case == BCA, ph((jb + jc) // 2 + Jab_in + 1) * hat * s_ab, out)
    out = torch.where(case == CAB, ph((ja + jb) // 2 - Jab + 1) * hat * s_ba, out)
    out = torch.where(case == ACB, ph((jb + jc) // 2 + Jab_in - Jab) * hat * s_ba, out)
    out = torch.where(case == CBA, -hat * s_ab, out)
    return out


def get_space(ms, e3max=None):
    """The ThreeBodySpace of ms for its current e3max (cached)."""
    e3max = ms.e3max if e3max is None else e3max
    emax3b = getattr(ms, "emax_3body", ms.emax)
    key = ("threebodyspace", e3max, emax3b)
    if key not in ms.cache:
        ms.cache[key] = ThreeBodySpace(ms, e3max, emax3b)
    return ms.cache[key]


class ThreeBodyME:
    """The three-body part of an operator: dense blocks per pair of channels (ch_bra <= ch_ket)."""

    def __init__(self, space, rank_J=0, rank_T=0, parity=0, herm=1, data=None):
        self.space = space
        self.rank_J, self.rank_T, self.parity, self.herm = rank_J, rank_T, parity, herm
        key = ("3b_layout", rank_J, rank_T, parity)
        cache = space.ms.cache.setdefault(("3b_layouts", id(space)), {})
        if key not in cache:
            cache[key] = _ThreeBodyLayout(space, rank_J, rank_T, parity)
        self.layout = cache[key]
        self.data = torch.zeros(self.layout.size, dtype=config.DTYPE, device=config.device) if data is None else data

    def block(self, ib):
        off = self.layout.offsets[ib]
        nr, nc = self.layout.shapes[ib]
        return self.data[off:off + nr * nc].view(nr, nc)

    def get_block(self, chb, chk):
        ib = self.layout.index.get((chb, chk))
        return None if ib is None else self.block(ib)

    def copy(self):
        return ThreeBodyME(self.space, self.rank_J, self.rank_T, self.parity, self.herm, self.data.clone())

    def erase(self):
        self.data.zero_()
        return self

    def norm(self):
        """ThreeBodyStorage_pn::Norm: the stored triangle of each diagonal block plus the off-diagonal blocks."""
        tot = torch.zeros((), dtype=config.DTYPE, device=self.data.device)
        for ib, (chb, chk) in enumerate(self.layout.blocks):
            M = self.block(ib)
            tot = tot + (torch.sum(torch.tril(M) ** 2) if chb == chk else torch.sum(M * M))
        return float(torch.sqrt(tot))

    def get_pn(self, Jab, Jde, twoJ, a, b, c, d, e, f):
        """Scalar elements <(ab)Jab c; J| V |(de)Jde f; J> for arbitrary orbit orders (vectorized GetME_pn)."""
        sp = self.space
        ti = config.to_index
        Jab, Jde, twoJ, a, b, c, d, e, f = (ti(np.asarray(x)).reshape(-1) if not isinstance(x, torch.Tensor) else x
                                             for x in (Jab, Jde, twoJ, a, b, c, d, e, f))
        n = len(a)
        eb, chb, lb, cb = sp.ket_expansion(a, b, c, Jab, twoJ)
        ek, chk, lk, ck = sp.ket_expansion(d, e, f, Jde, twoJ)
        out = torch.zeros(n, dtype=config.DTYPE, device=config.device)
        if len(eb) == 0 or len(ek) == 0:
            return out
        # pair the bra and ket terms of each element
        nb = torch.bincount(eb, minlength=n)
        nk = torch.bincount(ek, minlength=n)
        sb = torch.cumsum(nb, 0) - nb
        sk = torch.cumsum(nk, 0) - nk
        cnt = gather(nb, eb) * 0 + gather(nk, eb)                # for every bra term: number of ket terms
        bi, kj = expand(torch.zeros_like(cnt), cnt)            # bra term index, ket offset within its element
        el = gather(eb, bi)
        ki = gather(sk, el) + kj
        ch1, ch2 = gather(chb, bi), gather(chk, ki)
        vals = self.lookup(ch1, gather(lb, bi), ch2, gather(lk, ki))
        out.index_add_(0, el, gather(cb, bi) * gather(ck, ki) * vals)
        return out

    def lookup(self, chb, ib, chk, ik):
        """M[chb][ib, ik] for channel pairs in any order (herm and the (-1)^(Jb-Jk) phase for swapped blocks)."""
        lay = self.layout
        swap = chb > chk
        c1, c2 = torch.where(swap, chk, chb), torch.where(swap, chb, chk)
        r, cidx = torch.where(swap, ik, ib), torch.where(swap, ib, ik)
        nch = len(self.space.channels)
        bid = gather(lay.bid_t, c1 * nch + c2)
        ok = bid >= 0
        bid = torch.where(ok, bid, 0)
        flat = gather(lay.off_t, bid) + r * gather(lay.ncol_t, bid) + cidx
        v = torch.where(ok, gather(self.data, torch.where(ok, flat, 0)), 0.0)
        if self.rank_J > 0 or bool(swap.any()):
            tJ = config.to_index([c.twoJ for c in self.space.channels])
            ph = torch.where(((gather(tJ, chb) - gather(tJ, chk)) // 2) % 2 == 0, 1.0, -1.0)
            v = torch.where(swap, self.herm * ph * v, v)
        return v


class _ThreeBodyLayout:
    def __init__(self, space, rank_J, rank_T, parity):
        chs = space.channels
        nch = len(chs)
        self.blocks, self.offsets, self.shapes, self.index = [], [], [], {}
        bid = -np.ones((nch, nch), dtype=np.int64)
        off = 0
        for i, cb in enumerate(chs):
            for j in range(i, nch):
                ck = chs[j]
                if not (abs(cb.twoJ - ck.twoJ) <= 2 * rank_J <= cb.twoJ + ck.twoJ):
                    continue
                if (cb.parity + ck.parity) % 2 != parity or abs(cb.twoTz - ck.twoTz) != 2 * rank_T:
                    continue
                bid[i, j] = len(self.blocks)
                self.index[(i, j)] = len(self.blocks)
                self.blocks.append((i, j))
                self.offsets.append(off)
                self.shapes.append((cb.nkets, ck.nkets))
                off += cb.nkets * ck.nkets
        self.size = off
        self.bid_t = config.to_index(bid.reshape(-1))
        self.off_t = config.to_index(np.array(self.offsets + [0], dtype=np.int64))
        self.ncol_t = config.to_index(np.array([s[1] for s in self.shapes] + [0], dtype=np.int64))
