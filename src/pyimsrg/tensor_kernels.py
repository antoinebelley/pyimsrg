"""Vectorized kernels for tensor (rank_J > 0) and parity/isospin-changing operators.

* ``tbme_gather``: TwoBodyME::GetTBME_J_norm for any block structure (device tables).
* ``sixj_JJL``: dense table of {J1 J2 L; ja jb jc} (three integer, three half-integer arguments).
* ``Lift``: a one-body operator lifted to the two-body space, stored per (channel, target J) as
  sparse COO structure; used by comm122ss_slower and comm122st.
* ``reduced_no_contraction``: the reduced-operator branch of Operator::DoNormalOrdering2.
"""
import math

import numpy as np
import torch

from . import config
from .angmom.wigner import sixj_array
from .kernels import tbme_flat_index

SQRT2 = math.sqrt(2.0)


def hsign(op):
    """Sign used for the (ch_bra > ch_ket) element: 'hermitian ? +1 : -1' (non-hermitian counts as -1)."""
    return 1 if op.herm == 1 else -1


def _ph(x):
    """(-1)^x for integer numpy arrays / python ints."""
    return np.where(np.asarray(x) % 2 == 0, 1.0, -1.0)


def sixj_JJL(ms, Lam):
    """(numpy, device) tables S[ia, ib, ic, J1, J2] = {J1 J2 Lam; ja jb jc}, with ja = ia + 1/2."""
    key = ("sixj_JJL", Lam)
    if key not in ms.cache:
        nj = (ms.one_body_jmax + 1) // 2
        j2 = 2 * np.arange(nj) + 1
        J = 2 * np.arange(ms.Jmax + 1)
        a, b, c, J1, J2 = np.meshgrid(j2, j2, j2, J, J, indexing="ij")
        t = sixj_array(J1, J2, np.full_like(J1, 2 * Lam), a, b, c)
        ms.cache[key] = (t, config.to_device(t))
    return ms.cache[key]


def tbme_gather(tab, lt, Jb, Jk, a, b, c, d, herm_sign=1):
    """Flat index and factor of the normalized <ab Jb| O |cd Jk> (python int Jb, Jk; index tensors a..d).

    lt is the LayoutTables of O.  Elements of a (ch_bra > ch_ket) pair come from the stored
    transposed block times (-1)^(Jb-Jk) * herm_sign.  factor is 0 where the element does not exist.
    """
    lb = tab.ket_local[Jb][a, b]
    lk = tab.ket_local[Jk][c, d]
    chb = tab.chan[Jb][a, b]
    chk = tab.chan[Jk][c, d]
    fwd = chb <= chk
    ib = lt.bid[torch.minimum(chb, chk), torch.maximum(chb, chk)]
    valid = (lb >= 0) & (lk >= 0) & (ib >= 0)
    ib = torch.where(valid, ib, 0)
    row = torch.where(fwd, lb, lk)
    col = torch.where(fwd, lk, lb)
    flat = torch.where(valid, lt.offsets[ib] + row * lt.ncols[ib] + col, 0)
    fac = tab.pair_phase[Jb][a, b] * tab.pair_phase[Jk][c, d]
    tph = herm_sign * (1.0 if (Jb - Jk) % 2 == 0 else -1.0)
    if tph != 1.0:
        fac = torch.where(fwd, fac, tph * fac)
    return flat, torch.where(valid, fac, 0.0)


def block_any(op, chb, chk):
    """Dense block <chb| op |chk> of normalized elements, also for chb > chk (transpose with phase)."""
    if chb <= chk:
        return op.two.get_block(chb, chk)
    M = op.two.get_block(chk, chb)
    if M is None:
        return None
    dJ = op.ms.channels[chb].J - op.ms.channels[chk].J
    return (hsign(op) * (1 if dJ % 2 == 0 else -1)) * M.T


# ----------------------------------------------------------------------------- one-body lifted to two-body

class Lift:
    """Sparse lift of a one-body operator O from the kets of channel s (J_s) to kets with J = Jm.

    Each ket |pq> of s gets entries from O acting on p (spectator q) and on q (spectator p).
    The entry for (p -> a) points to the new pair (f, g) of channel m = channel(Jm, f, g):

    * kind 'scalar' (Jm = J_s, comm122ss_slower / comm122st X1 terms):  (a, q) and (p, a), weight 1.
    * kind 'left' (bra side of comm122st Y1 X2):   (a, q) and (a, p) with
      -hat (-1)^(jp+jq+Jm+L) {Jm Js L; jp ja jq}  and  hat (-1)^(Js-Jm+L) {Jm Js L; jq ja jp}.
    * kind 'right' (ket side of comm122st X2 Y1):  (q, a) and (p, a) with
      -hat (-1)^(Jm-Js+L) {Jm Js L; jp ja jq}  and  hat (-1)^(jp+jq-Jm+L) {Jm Js L; jq ja jp}.

    All entries carry sqrt(1+d_fg)/sqrt(1+d_pq) (unnormalized TBMEs, normalized result) and the
    exchange phase of (f, g).  Used on the left, the value is O[x, a] (x the orbit acted on);
    on the right (ket side) it is O[a, x].
    """

    def __init__(self, ms, s, Jm, prank, kind="scalar", Lam=0):
        tbc = ms.channels[s]
        Js = tbc.J
        P, Q = tbc.p, tbc.q
        N = ms.norbits
        j2 = ms.j2
        pm = ms.one_body_mask(*prank)
        S = sixj_JJL(ms, Lam)[0] if kind != "scalar" else None
        hat = math.sqrt((2 * Js + 1) * (2 * Jm + 1))
        parts = []
        for which in (0, 1):
            xo, so = (P, Q) if which == 0 else (Q, P)
            r, a = np.nonzero(pm[xo])
            x, y = xo[r], so[r]
            if kind == "scalar":
                f, g = (a, y) if which == 0 else (y, a)
                ang = np.ones(len(r))
            else:
                f, g = (a, y) if kind == "left" else (y, a)
                six = S[(j2[x] - 1) // 2, (j2[a] - 1) // 2, (j2[y] - 1) // 2, Jm, Js]
                jpq = (j2[P[r]] + j2[Q[r]]) // 2
                if kind == "left":
                    ph = -_ph(jpq + Jm + Lam) if which == 0 else _ph(Js - Jm + Lam) * np.ones(len(r))
                else:
                    ph = -_ph(Jm - Js + Lam) * np.ones(len(r)) if which == 0 else _ph(jpq - Jm + Lam)
                ang = hat * ph * six
            loc = ms.ket_local[Jm, f, g]
            ok = (loc >= 0) & (ang != 0)
            r, x, a, f, g, loc, ang = (v[ok] for v in (r, x, a, f, g, loc, ang))
            coef = (ang * np.where(f == g, SQRT2, 1.0) / np.where(P[r] == Q[r], SQRT2, 1.0)
                    * ms.pair_phase(Jm, f, g))
            parts.append((ms.pair_channel(Jm, f, g), r, loc, x, a, coef))
        m_all = np.concatenate([p[0] for p in parts])
        cols = [np.concatenate([p[k] for p in parts]) for k in range(1, 6)]
        self.nrows = tbc.nkets
        self.targets = {}
        for m in np.unique(m_all):
            sel = m_all == m
            r, loc, x, a, coef = (c[sel] for c in cols)
            self.targets[int(m)] = (config.to_index(np.stack([r, loc])), config.to_index(x * N + a),
                                    config.to_index(a * N + x), config.to_device(coef), ms.channels[int(m)].nkets)

    def matrices(self, O, side="left"):
        """Yield (m, sparse L[s -> m]) with values from the one-body matrix O."""
        Of = O.reshape(-1)
        for m, (idx, lob, rob, coef, nm) in self.targets.items():
            vals = coef * Of[lob if side == "left" else rob]
            yield m, torch.sparse_coo_tensor(idx, vals, (self.nrows, nm))


def get_lift(ms, s, Jm, prank, kind="scalar", Lam=0):
    key = ("lift", s, Jm, tuple(prank), kind, Lam)
    if key not in ms.cache:
        ms.cache[key] = Lift(ms, s, Jm, prank, kind, Lam)
    return ms.cache[key]


def lift_left(lift, O, op2, chk):
    """sum_m L[s->m] @ op2(m, chk), or None."""
    out = None
    for m, L in lift.matrices(O, "left"):
        B = block_any(op2, m, chk)
        if B is None:
            continue
        t = torch.sparse.mm(L, B)
        out = t if out is None else out + t
    return out


def lift_right(lift, O, op2, chb):
    """sum_m op2(chb, m) @ L[s->m]^T, or None (s is the ket channel)."""
    out = None
    for m, L in lift.matrices(O, "right"):
        A = block_any(op2, chb, m)
        if A is None:
            continue
        t = torch.sparse.mm(L, A.T.contiguous()).T
        out = t if out is None else out + t
    return out


# ----------------------------------------------------------------------------- reduced normal ordering

class ReducedNOList:
    """Ordered contributions of the reduced branch of Operator::DoNormalOrdering2 (Operator.cc:530-582).

    The C++ loop runs over the stored blocks (ch_bra <= ch_ket, lexicographic), then a, then b in the
    one-body channel of a (b >= a for diagonal blocks unless non-hermitian), then the occupied h, and
    for every (block, a, b, h) passing the coupling checks ("touch") it does
        O(a,b) += ME;   O(b,a) = herm * (-1)^(ja-jb) * O(a,b)
    with ME = hat sign n_h (-1)^(ja+jh-J_ket-L) {Jb Jk L; jb ja jh} <ah Jb|O|bh Jk> (x2 if a==b, Jb!=Jk).
    The running mirror makes the result depend on the touch order.  We encode the final state as
    O1 + sum_t w_t ME_t (per element) + a linear map of the initial O1, with weights:

    * herm = +-1, a != b: after its first touch a pair stays (anti)symmetric, so
      O(p,q) = base + sum ME(p,q) + F sum ME(q,p), O(q,p) = F O(p,q); base is O0(p,q) or F O0(q,p)
      depending on which orientation is touched first.
    * herm = +1, a == b: plain sum.  herm = -1, a == b: each touch flips the sign.
    * herm = 0: every touch zeroes the mirror element, so only touches after the last opposite one survive.
    """

    def __init__(self, layout, herm, nvec):
        ms = layout.ms
        N = ms.norbits
        nch = ms.n_channels
        L = layout.rank_J
        j2, Jmax = ms.j2, ms.Jmax
        S = sixj_JJL(ms, L)[0]
        occ_idx = np.nonzero(nvec)[0]
        A0, B0 = np.nonzero(ms.one_body_mask(layout.rank_J, layout.rank_T, layout.parity))
        nh = len(occ_idx)
        A0, B0, H0 = np.repeat(A0, nh), np.repeat(B0, nh), np.tile(occ_idx, len(A0))
        cols = {k: [] for k in ("a", "b", "h", "Jb", "Jk", "key")}
        for Jb in range(Jmax + 1):
            selb = (np.abs(j2[A0] - j2[H0]) <= 2 * Jb) & (2 * Jb <= j2[A0] + j2[H0])
            if not selb.any():
                continue
            for Jk in range(max(0, Jb - L), min(Jmax, Jb + L) + 1):
                if Jb + Jk < L:
                    continue
                sel = selb & (np.abs(j2[B0] - j2[H0]) <= 2 * Jk) & (2 * Jk <= j2[B0] + j2[H0])
                a, b, h = A0[sel], B0[sel], H0[sel]
                chb, chk = ms.pair_channel(Jb, a, h), ms.pair_channel(Jk, b, h)
                keep = chb <= chk
                if herm != 0:
                    keep &= ~((chb == chk) & (b < a))
                for k, v in (("a", a), ("b", b), ("h", h), ("Jb", np.full(len(a), Jb)), ("Jk", np.full(len(a), Jk)),
                             ("key", chb * nch + chk)):
                    cols[k].append(v[keep])
        a, b, h, Jb, Jk, bo = (np.concatenate(cols[k]) if cols[k] else np.zeros(0, dtype=np.int64)
                               for k in ("a", "b", "h", "Jb", "Jk", "key"))
        flat, fac, _, valid = tbme_flat_index(layout, Jb, Jk, a, h, b, h)
        coef = (np.sqrt((2 * Jb + 1.0) * (2 * Jk + 1.0)) * nvec[h] * _ph((j2[a] + j2[h]) // 2 - Jk - L)
                * S[(j2[b] - 1) // 2, (j2[a] - 1) // 2, (j2[h] - 1) // 2, Jb, Jk]
                * np.where((a == b) & (Jb != Jk), 2.0, 1.0)
                * np.where(a == h, SQRT2, 1.0) * np.where(b == h, SQRT2, 1.0) * np.where(valid, fac, 0.0))
        nt = len(a)
        t_idx = np.arange(nt)
        ent_t, ent_dst, ent_w = [], [], []      # ME_t contributions
        o0_dst, o0_src, o0_w = [], [], []        # contributions of the initial one-body matrix
        diag = a == b
        p, q = np.minimum(a, b), np.maximum(a, b)
        up, lo = p * N + q, q * N + p
        o = a > b
        F = herm * _ph((j2[a] - j2[b]) // 2)
        big = np.iinfo(np.int64).max
        if herm != 0:
            od = ~diag
            first0 = np.full(N * N, big)
            first1 = np.full(N * N, big)
            np.minimum.at(first0, up[od & ~o], bo[od & ~o])
            np.minimum.at(first1, up[od & o], bo[od & o])
            w = np.where(o, F, 1.0)
            ent_t += [t_idx[od], t_idx[od]]
            ent_dst += [up[od], lo[od]]
            ent_w += [w[od], (F * w)[od]]
            touched = np.unique(up[od])
            pp, qq = touched // N, touched % N
            Fp = herm * _ph((j2[pp] - j2[qq]) // 2)
            f1 = first1[touched] < first0[touched]
            # first touch (q,p): O(p,q) starts from F*O0(q,p); otherwise O(q,p) restarts from F*O0(p,q)
            o0_dst += [touched[f1], touched[f1], (qq * N + pp)[~f1], (qq * N + pp)[~f1]]
            o0_src += [(qq * N + pp)[f1], touched[f1], touched[~f1], (qq * N + pp)[~f1]]
            o0_w += [Fp[f1], -np.ones(f1.sum()), Fp[~f1], -np.ones((~f1).sum())]
            if herm == 1:
                ent_t.append(t_idx[diag])
                ent_dst.append(up[diag])
                ent_w.append(np.ones(diag.sum()))
            else:
                td = t_idx[diag]
                order = np.lexsort((h[td], bo[td], a[td]))
                td = td[order]
                ad = a[td]
                n_per = np.bincount(ad, minlength=N)
                start = np.concatenate([[0], np.cumsum(n_per)[:-1]])
                k = np.arange(len(td)) - start[ad] + 1
                ent_t.append(td)
                ent_dst.append(ad * (N + 1))
                ent_w.append(_ph(n_per[ad] - k + 1))
                aa = np.nonzero(n_per)[0]
                o0_dst.append(aa * (N + 1))
                o0_src.append(aa * (N + 1))
                o0_w.append(_ph(n_per[aa]) - 1.0)
        else:
            last0 = np.full(N * N, -1)
            last1 = np.full(N * N, -1)
            od = ~diag
            np.maximum.at(last0, up[od & ~o], bo[od & ~o])
            np.maximum.at(last1, up[od & o], bo[od & o])
            k0 = od & ~o & (bo > last1[up])
            k1 = od & o & (bo >= last0[up])
            ent_t += [t_idx[k0], t_idx[k1]]
            ent_dst += [up[k0], lo[k1]]
            ent_w += [np.ones(k0.sum()), np.ones(k1.sum())]
            had1 = np.unique(up[od & o])
            had0 = np.unique(up[od & ~o])
            dd = np.unique(a[diag] * (N + 1))
            lo1 = (had0 % N) * N + had0 // N
            o0_dst += [had1, lo1, dd]
            o0_src += [had1, lo1, dd]
            o0_w += [-np.ones(len(had1)), -np.ones(len(lo1)), -np.ones(len(dd))]
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
        self.flat = config.to_index(flat)
        self.coef = config.to_device(coef)
        self.ent_t = config.to_index(cat(ent_t, np.int64))
        self.ent_dst = config.to_index(cat(ent_dst, np.int64))
        self.ent_w = config.to_device(cat(ent_w, np.float64))
        self.o0_dst = config.to_index(cat(o0_dst, np.int64))
        self.o0_src = config.to_index(cat(o0_src, np.int64))
        self.o0_w = config.to_device(cat(o0_w, np.float64))
        self.N = N


def reduced_no_contraction(op, sign, nvec):
    """Increment of op.one from normal ordering a reduced operator (DoNormalOrdering2, reduced branch).

    Reproduces the C++ result element by element, including the running hermitian mirroring; for
    herm = -1 the C++ diagonal (a sign-alternating sum) is dropped by Operator.symmetrize_one_body.
    """
    ms = op.ms
    key = ("redno", op.rank_J, op.rank_T, op.parity, op.herm, np.asarray(nvec, dtype=np.float64).tobytes())
    if key not in ms.occ_cache:
        ms.occ_cache[key] = ReducedNOList(op.layout, op.herm, np.asarray(nvec, dtype=np.float64))
    T = ms.occ_cache[key]
    me = sign * T.coef * op.two.data[T.flat]
    inc = torch.zeros(T.N * T.N, dtype=config.DTYPE, device=config.device)
    inc.index_add_(0, T.ent_dst, T.ent_w * me[T.ent_t])
    inc.index_add_(0, T.o0_dst, T.o0_w * op.one.reshape(-1)[T.o0_src])
    return inc.view(T.N, T.N)
