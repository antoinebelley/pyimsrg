"""Factorized double commutators [Eta, [Eta, Gamma]_3b]_{1b,2b} of the IMSRG(3f2) approximation.

Port of Commutator/FactorizedDoubleCommutator.cc (B. C. He and S. R. Stroberg, PRC 110, 044317 (2024)).
The three-body part of [Eta, Gamma] is never built: inserting its expression into the second commutator,
the diagrams factorize into one-body ("chi1b", fast) or two-body ("chi2b", slow) intermediates.

    comm223_231(Eta, Gamma, Z):  Z_1b += [Eta, [Eta, Gamma]_3b]_1b
    comm223_232(Eta, Gamma, Z):  Z_2b += [Eta, [Eta, Gamma]_3b]_2b

With ``inner=B`` (not in imsrg++) they give [Eta, [B, Gamma]_3b]: the cross terms of split-Omega IMSRG(3f2)
(solver/bch.py); ROLES assigns the outer and inner operator to the two Eta factors of each term.

As in imsrg++, the hermiticity used for Z is that of Gamma (Eta anti-hermitian) and the module switches
``use_1b_intermediates`` / ``use_2b_intermediates`` select the topologies.  A tensor (or parity-changing) Gamma
goes to commutator/factorized_tensor.py (not in imsrg++; checked against its nested IMSRG(3) tensor commutators).

The 1b-intermediate topologies are written with the kernels of the IMSRG(2) commutators:
per-channel products  A diag(w) B  of two-body blocks (as the pp/hh ladder), the one-body contraction
sum_ab M_ab sum_J (2J+1)/(2j_i+1) Y^J(ia,jb) (kernels.Contraction12) and the one-body operator lifted to the
two-body space (scalar.Lifted1b, as comm122).  The matrix elements of the C++ code are unnormalized and summed
over ordered orbit pairs; a sum over the kets of a channel with weight 2 is the same thing.
"""
import numpy as np
import torch

from .. import config
from .. import devices as dv
from ..kernels import get_contraction12
from .pandya import SQRT2, _sixj_base
from .scalar import _lifted
from .tables import expand, gather, get_layout_tables, get_tables

# switches of imsrg++ (Commutator::FactorizedDoubleCommutator), same defaults
use_1b_intermediates = True
use_2b_intermediates = True
use_goose_tank_only_1b = False


def _sign(op):
    return 1 if op.herm == 1 else -1


def _pair_weights(ms, tbc):
    """(n_p n_q, nbar_p nbar_q) for the kets of a channel, on the device."""
    n = ms.occ
    p, q = tbc.p, tbc.q
    P = n[p] * n[q]
    Q = (1 - n[p]) * (1 - n[q])
    return config.to_device(P), config.to_device(Q)


def _products(A, B, weights):
    """Flat buffers (in the scalar layout) of A_J diag(w) B_J for each weight function w(ms, tbc)."""
    ms = A.ms
    lay = A.layout
    out = [torch.zeros_like(A.two.data) for _ in weights]
    for ib, (chb, chk) in enumerate(lay.blocks):
        tbc = ms.channels[chb]
        Ab, Bb = A.two.block(ib), B.two.get_block(chb, chk)
        off = lay.offsets[ib]
        n = Ab.numel()
        for buf, w in zip(out, weights):
            buf[off:off + n] = (Ab @ (w(ms, tbc)[:, None] * Bb)).reshape(-1)
    return out


def _w2P(ms, tbc):
    return 2 * _pair_weights(ms, tbc)[0]


def _w2Q(ms, tbc):
    return 2 * _pair_weights(ms, tbc)[1]


def _add_one_body_lower(Z, dZ, h):
    """Z1 += dZ for the lower triangle (q <= p) and h times its transpose above (the C++ loop order)."""
    L = torch.tril(dZ, diagonal=-1)
    Z.one += L + torch.diag(torch.diagonal(dZ)) + h * L.T


def _diag(v):
    return config.to_device(np.diag(v))


def _check(Eta, Gamma, Z):
    for op in (Eta, Gamma, Z):
        if not op.is_scalar:
            raise NotImplementedError("Factorized double commutators are implemented for scalar operators only")


# ----------------------------------------------------------------------------- full Pandya transforms

class FullPandya:
    """Layout of the full cross-coupled matrices of a scalar operator, for every CC channel:

        Xbar^Jcc[(a,b),(c,d)] = - sum_J (2J+1) {ja jb Jcc; jc jd J} X^J(ad, cb)       (X unnormalized)

    as 2n x 2n matrices (n kets (p,q) of the channel, then the same kets as (q,p)); the second-half rows and
    columns of p == q kets are zero, as in imsrg++ (so sums over the doubled index count each ordering once).
    The element lists are generated channel by channel (``element_chunks``), never stored for all channels.
    """

    def __init__(self, ms):
        self.channels = []          # (ch, offset, n, J)
        self.offset = {}
        self.cc_pairs = {}          # doubled kets (x, y) of each channel
        self.valid = {}             # rows/columns that are not the second-half copy of a p == q ket
        off = 0
        for ch in ms.sorted_cc_channels:
            tbc = ms.cc_channels[ch]
            n = tbc.nkets
            if n == 0:
                continue
            self.cc_pairs[ch] = (np.concatenate([tbc.p, tbc.q]), np.concatenate([tbc.q, tbc.p]))
            self.valid[ch] = np.flatnonzero(np.concatenate([np.ones(n, dtype=bool), tbc.p != tbc.q]))
            self.channels.append((ch, off, n, tbc.J))
            self.offset[ch] = off
            off += 4 * n * n
        self.size = off

    def element_chunks(self, max_elements=1 << 18):
        """(a, b, c, d, J, pos) device tensors of the matrix elements (a,b),(c,d), channel by channel."""
        ti = config.to_index
        for ch, off, n, J in self.channels:
            x, y = self.cc_pairs[ch]
            idx = self.valid[ch]
            X, Y, I = ti(x), ti(y), ti(idx)
            per = max(1, max_elements // len(idx))
            for r0 in range(0, len(idx), per):
                rows = I[r0:r0 + per]
                R = rows.repeat_interleave(len(idx))
                K = I.repeat(len(rows))
                yield (gather(X, R), gather(Y, R), gather(X, K), gather(Y, K),
                       torch.full_like(R, J), off + R * (2 * n) + K)


def _full_pandya(ms):
    if "fullpandya" not in ms.cache:
        ms.cache["fullpandya"] = FullPandya(ms)
    return ms.cache["fullpandya"]


def pandya_full(X, fp):
    """Flat buffer of the full cross-coupled matrices of the scalar operator X (layout of FullPandya)."""
    ms = X.ms
    tab = get_tables(ms)
    lt = get_layout_tables(X.layout)
    N = ms.norbits
    six = tab.sixj_w
    ket_local, chan, pphase = tab.ket_local.reshape(-1), tab.chan.reshape(-1), tab.pair_phase.reshape(-1)
    bid = torch.diagonal(lt.bid).contiguous()
    xd = X.two.data
    out = dv.zeros(fp.size)
    for a, b, c, d, Jcc, pos in fp.element_chunks():
        ja, jb, jc, jd = tab.j2[a], tab.j2[b], tab.j2[c], tab.j2[d]
        Jmin = torch.maximum(torch.abs(ja - jd), torch.abs(jc - jb)) // 2
        Jmax = torch.minimum(ja + jd, jc + jb) // 2
        ei, J = expand(Jmin, (Jmax - Jmin + 1).clamp(min=0))
        ad = gather(a * N + d, ei) + J * (N * N)
        cb = gather(c * N + b, ei) + J * (N * N)
        lb, lk, ch = gather(ket_local, ad), gather(ket_local, cb), gather(chan, ad)
        ok = (lb >= 0) & (lk >= 0) & (ch == gather(chan, cb))
        blk = gather(bid, torch.where(ok, ch, 0))
        ok &= blk >= 0
        blk = torch.where(ok, blk, 0)
        flat = torch.where(ok, gather(lt.offsets, blk) + lb * gather(lt.ncols, blk) + lk, 0)
        s6 = gather(_sixj_base(tab, tab.jidx[a], tab.jidx[b], Jcc, tab.jidx[c], tab.jidx[d]), ei)
        w = torch.where(ok, -gather(six, s6 + J) * gather(pphase, ad) * gather(pphase, cb), 0.0)
        xs = torch.zeros(len(a), dtype=config.DTYPE, device=config.device).index_add_(0, ei, w * gather(xd, flat))
        norm = torch.where(a == d, SQRT2, 1.0) * torch.where(c == b, SQRT2, 1.0)
        dv.put(out, pos, xs * norm)
    return out


def _cc_ph_weights(ms, fp, ch):
    """A = n_x nbar_y and B = nbar_x n_y over the doubled kets (x, y) of CC channel ch."""
    x, y = fp.cc_pairs[ch]
    n = ms.occ
    return config.to_device(n[x] * (1 - n[y])), config.to_device((1 - n[x]) * n[y])


class _Gather231:
    """Index lists of diagrams IIa and IIc of comm223_231_chi2b: for p, q in the same one-body channel,

        z_pq = 1/(2j_p+1) sum_e sum_Jt [  EEG(pe,qe)  (p<=e)  or  -hGamma EEG(ep,eq)  (p>e)
                                       - EEG(eq,ep)  (e<=q)  or  +hGamma EEG(qe,pe)  (e>q) ]

    with EEG the n x 2n products of each CC channel (rows: kets with first index <= second).
    """

    def __init__(self, ms, fp):
        N = ms.norbits
        pq = np.argwhere(ms.one_body_mask(0, 0, 0))
        P, Q = pq[:, 0], pq[:, 1]
        E = np.arange(N)
        P3, Q3, E3 = (np.repeat(P, N), np.repeat(Q, N), np.tile(E, len(P)))
        j2 = ms.j2
        lo = np.abs(j2[P3] - j2[E3]) // 2
        cnt = (j2[P3] + j2[E3]) // 2 - lo + 1
        idx = np.repeat(np.arange(len(P3)), cnt)
        Jt = lo[idx] + (np.arange(len(idx)) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        p, q, e = P3[idx], Q3[idx], E3[idx]
        ch = ms.cc_pair_channel(Jt, p, e)
        n2 = np.array([2 * ms.cc_channels[c].nkets for c in range(len(ms.cc_channels))])[ch]
        off = np.array([fp.offset.get(c, 0) // 2 for c in range(len(ms.cc_channels))])[ch]   # n x 2n blocks
        loc = ms.cc_local
        def el(r1, r2, c1, c2):
            return off + loc[Jt, r1, r2] * n2 + loc[Jt, c1, c2]
        t1 = np.where(p <= e, el(p, e, q, e), el(e, p, e, q))
        t2 = np.where(e <= q, el(e, q, e, p), el(q, e, p, e))
        self.target = config.to_index(np.concatenate([p * N + q, p * N + q]))
        self.flat = config.to_index(np.concatenate([t1, t2]))
        # coefficient = c0 + hGamma * ch
        self.c0 = config.to_device(np.concatenate([np.where(p <= e, 1.0, 0.0), np.where(e <= q, -1.0, 0.0)]))
        self.ch = config.to_device(np.concatenate([np.where(p <= e, 0.0, -1.0), np.where(e <= q, 0.0, 1.0)]))
        self.inv = config.to_device(1.0 / (j2[np.concatenate([p, p])] + 1.0))
        self.N = N


def _gather231(ms, fp):
    if "gather231" not in ms.cache:
        ms.cache["gather231"] = _Gather231(ms, fp)
    return ms.cache["gather231"]



# ----------------------------------------------------------------------------- two-body helpers

def _add_two_body_upper(Z, ib, D):
    """Z2 block += D for the upper triangle (ket >= bra) and its mirror with the hermiticity of Z (AddToTBME)."""
    U = torch.triu(D)
    blk = Z.two.block(ib)
    blk += U
    if Z.herm != 0:
        blk += Z.herm * torch.triu(D, diagonal=1).T


# ----------------------------------------------------------------------------- comm223_232 with 2b intermediates
#
# The compact formulation of the imsrg++ reference (written there for isospin-changing Gamma, and identical
# to its long scalar code for scalar operators, checked element by element): cross-coupled (CC) matrices
# E, G of Eta and Gamma, occupation-weighted products, and recouplings between CC and standard channels.
# All matrices of a channel are "doubled": 2n x 2n over the kets (p,q) and then (q,p), with zero second-half
# rows/columns for p == q.  One engine evaluates every recoupling,
#     out[e] += coef * outer(e) * sum_K (2K+1) {j_o0 j_o1 J; j_o2 j_o3 K} * phase(K) * src[(r0,r1),(c0,c1)]^K
# with the orbit labels o, r, c taken from the output element (a, b, c, d) of angular momentum J.

class _StdDoubled:
    """Offsets of the doubled (2n x 2n) buffers of the standard channels, and the S matrices that map the
    stored (normalized, p <= q) blocks to unnormalized doubled ones: X_dbl = S X S^T."""

    def __init__(self, ms):
        nch = ms.n_channels
        self.off = np.zeros(nch, dtype=np.int64)
        self.n2 = np.zeros(nch, dtype=np.int64)
        self.channels = []
        self.S = {}
        off = 0
        for ch in range(nch):
            tbc = ms.channels[ch]
            n = tbc.nkets
            if n == 0:
                continue
            self.off[ch], self.n2[ch] = off, 2 * n
            self.channels.append((ch, off, n, tbc.J))
            pp, qq = tbc.p, tbc.q
            norm = np.where(pp == qq, SQRT2, 1.0)
            ph = np.where(((ms.j2[pp] + ms.j2[qq]) // 2 - tbc.J) % 2 == 0, -1.0, 1.0)   # |qp J> = ph |pq J>
            S = np.zeros((2 * n, n))
            S[np.arange(n), np.arange(n)] = norm
            S[n + np.arange(n), np.arange(n)] = np.where(pp == qq, 0.0, ph * norm)
            self.S[ch] = config.to_device(S)
            off += 4 * n * n
        self.size = off
        self.off_t, self.n2_t = config.to_index(self.off), config.to_index(self.n2)


def _std_doubled(ms):
    if "stddoubled" not in ms.cache:
        ms.cache["stddoubled"] = _StdDoubled(ms)
    return ms.cache["stddoubled"]


def _cc_offsets(ms, fp):
    """Dense per-CC-channel offsets and 2n of the FullPandya layout, on the device."""
    if "cc_dbl_off" not in ms.cache:
        off = np.zeros(len(ms.cc_channels), dtype=np.int64)
        n2 = np.zeros(len(ms.cc_channels), dtype=np.int64)
        for ch, o, n, J in fp.channels:
            off[ch], n2[ch] = o, 2 * n
        ms.cache["cc_dbl_off"] = (config.to_index(off), config.to_index(n2))
    return ms.cache["cc_dbl_off"]


def _std_element_chunks(layout, max_elements=1 << 18):
    """(a, b, c, d, J, pos, norm) device tensors of all elements (kets p <= q) of the blocks of the scalar
    ``layout``, block by block; norm = 1/sqrt((1+d_ab)(1+d_cd))."""
    ms = layout.ms
    ti = config.to_index
    for ib, (chb, chk) in enumerate(layout.blocks):
        tbc = ms.channels[chb]
        n = tbc.nkets
        P, Q = ti(tbc.p), ti(tbc.q)
        cols = torch.arange(n, device=config.device)
        per = max(1, max_elements // n)
        for r0 in range(0, n, per):
            rows = torch.arange(r0, min(r0 + per, n), device=config.device)
            R = rows.repeat_interleave(n)
            K = cols.repeat(len(rows))
            a, b, c, d = gather(P, R), gather(Q, R), gather(P, K), gather(Q, K)
            norm = 1.0 / torch.sqrt((1.0 + (a == b).to(config.DTYPE)) * (1.0 + (c == d).to(config.DTYPE)))
            yield a, b, c, d, torch.full_like(R, tbc.J), layout.offsets[ib] + R * n + K, norm


ECHUNK = 1 << 17


def _phase(tab, x, y, K):
    """(-1)^((j_x + j_y)/2 - K) (ModelSpace::phase of imsrg++)."""
    return torch.where(((tab.j2[x] + tab.j2[y]) // 2 - K) % 2 == 0, 1.0, -1.0)


def _recouple(ms, src, kind, labels, J, terms, n_out):
    """Evaluate sum_terms coef * outer * sum_K (2K+1) 6j * phase * src[...] for every output element.

    labels: (a, b, c, d) int64 tensors of the output elements; J: their angular momentum.
    terms: (o6, row, col, phase, coef, outer) with o6/row/col index tuples into the labels, phase a label pair
           (or None) for (-1)^((j+j)/2-K), coef a float, outer a function(labels, J) -> tensor or None.
    kind: "cc" (src in the FullPandya layout) or "std" (src in the _StdDoubled layout).
    """
    tab = get_tables(ms)
    N = ms.norbits
    six = tab.sixj_w
    if kind == "cc":
        off_t, n2_t = _cc_offsets(ms, _full_pandya(ms))
        chan_t, loc_t = tab.cc_chan.reshape(-1), tab.cc_local.reshape(-1)
    else:
        dbl = _std_doubled(ms)
        off_t, n2_t = dbl.off_t, dbl.n2_t
        chan_t, loc_t = tab.chan.reshape(-1), tab.ket_local.reshape(-1)
    out = torch.zeros(n_out, dtype=config.DTYPE, device=config.device)

    def lookup(K, x, y):
        idx = K * (N * N) + x * N + y
        ch, loc = gather(chan_t, idx), gather(loc_t, idx)
        if kind == "std":
            loc = torch.where((loc >= 0) & (x > y), loc + gather(n2_t, ch) // 2, loc)
        return ch, loc

    for s in range(0, n_out, ECHUNK):
        e = min(s + ECHUNK, n_out)
        lab = [t[s:e] for t in labels]
        Jc = J[s:e]
        for o6, row, col, ph, coef, outer in terms:
            x0, x1, x2, x3 = (lab[i] for i in o6)
            j0, j1, j2_, j3 = tab.j2[x0], tab.j2[x1], tab.j2[x2], tab.j2[x3]
            lo = torch.maximum(torch.abs(j0 - j3), torch.abs(j1 - j2_)) // 2
            hi = torch.minimum(j0 + j3, j1 + j2_) // 2
            ei, K = expand(lo, (hi - lo + 1).clamp(min=0))
            if len(ei) == 0:
                continue
            chr_, lr = lookup(K, gather(lab[row[0]], ei), gather(lab[row[1]], ei))
            chc, lc = lookup(K, gather(lab[col[0]], ei), gather(lab[col[1]], ei))
            ok = (lr >= 0) & (lc >= 0) & (chr_ == chc)
            chr_ = torch.where(ok, chr_, 0)
            flat = torch.where(ok, gather(off_t, chr_) + lr * gather(n2_t, chr_) + lc, 0)
            s6 = gather(_sixj_base(tab, tab.jidx[x0], tab.jidx[x1], Jc, tab.jidx[x2], tab.jidx[x3]), ei) + K
            w = gather(six, s6)
            if ph is not None:
                w = w * _phase(tab, gather(lab[ph[0]], ei), gather(lab[ph[1]], ei), K)
            val = torch.where(ok, w * dv.take(src, flat), 0.0)
            acc = torch.zeros(e - s, dtype=config.DTYPE, device=config.device).index_add_(0, ei, val)
            if outer is not None:
                acc = acc * outer(lab, Jc)
            out[s:e] += coef * acc
    return out


def _cc_from(ms, src, kind, terms):
    """A CC buffer (FullPandya layout) from recouplings of ``src``."""
    fp = _full_pandya(ms)
    out = dv.zeros(fp.size)
    for a, b, c, d, J, pos in fp.element_chunks():
        dv.put(out, pos, _recouple(ms, src, kind, (a, b, c, d), J, terms, len(a)))
    return out


_ALL = (0, 1, 2, 3)


def _std_from_cc(ms, layout, src, f, coef, phase_ab=False):
    """Standard-layout flat buffer: coef * [ph_ab(J)] * anti(J, a,b,c,d, f) / sqrt((1+d_ab)(1+d_cd)),
    f = (o6, row, col, ph) applied to the CC buffer src, for every element of the scalar ``layout``."""
    tab = get_tables(ms)

    def phab(lab, J):
        return torch.where(((tab.j2[lab[0]] + tab.j2[lab[1]]) // 2 - J) % 2 == 0, 1.0, -1.0)

    def phcd(lab, J):
        return torch.where(((tab.j2[lab[2]] + tab.j2[lab[3]]) // 2 - J) % 2 == 0, 1.0, -1.0)

    outers = {None: None, "ab": lambda lab, J: -phab(lab, J), "cd": lambda lab, J: -phcd(lab, J),
              "abcd": lambda lab, J: phab(lab, J) * phcd(lab, J)}
    o6, row, col, ph = f
    terms = []
    for perm, which in [((0, 1, 2, 3), None), ((1, 0, 2, 3), "ab"), ((0, 1, 3, 2), "cd"), ((1, 0, 3, 2), "abcd")]:
        m = (lambda t, perm=perm: tuple(perm[i] for i in t))
        terms.append((m(o6), m(row), m(col), None if ph is None else m(ph), coef, outers[which]))
    out = dv.zeros(layout.size)
    for a, b, c, d, J, pos, norm in _std_element_chunks(layout):
        labels = (a, b, c, d)
        vals = _recouple(ms, src, "cc", labels, J, terms, len(a)) * norm
        if phase_ab:
            vals = vals * phab(labels, J)
        dv.put(out, pos, vals)
    return out


# f(p,q,r,s) of the inverse transformations, in terms of the positions of (p, q, r, s):
_INV = ((0, 1, 2, 3), (0, 3), (2, 1), None)          # -sum_K {jp jq J; jr js K} x((p,s),(r,q))   (coef -1)
_INV_QP = ((1, 0, 2, 3), (1, 3), (2, 0), None)       # inverse(x, J, q, p, r, s)
_MODE1 = ((1, 0, 2, 3), (1, 3), (0, 2), (0, 2))      # -sum_K {jq jp J; jr js K} ph(p,r,K) x((q,s),(p,r))


def _cc_blocks(fp, buf):
    for ch, off, n, J in fp.channels:
        yield ch, n, J, buf[off:off + 4 * n * n].view(2 * n, 2 * n)


def _occ_cc(ms, fp, ch):
    """Row weights A = n_x nbar_y, B = nbar_x n_y and column occupations n_x, n_y of the doubled CC kets."""
    x, y = fp.cc_pairs[ch]
    n = ms.occ
    t = config.to_device
    return t(n[x] * (1 - n[y])), t((1 - n[x]) * n[y]), t(n[x]), t(n[y])


def _std_doubled_op(X):
    """Unnormalized doubled blocks S X S^T of a scalar operator, in the _StdDoubled layout."""
    ms = X.ms
    dbl = _std_doubled(ms)
    out = dv.zeros(dbl.size)
    for ch, off, n, J in dbl.channels:
        blk = X.two.get_block(ch, ch)
        if blk is None:
            continue
        S = dbl.S[ch]
        dv.store(out[off:off + 4 * n * n], (S @ blk @ S.T).reshape(-1))
    return out


# ----------------------------------------------------------------------------- roles of the two Eta factors
#
# The kernels evaluate [A, [B, Gamma]_3b] with A = Eta (outer) and B = ``inner`` (default: Eta, the IMSRG(3f2)
# term of one Omega; split-Omega IMSRG(3f2) also needs the cross terms [Omega_a, [Omega_b, F_b]_3b]).  Every term
# contains two Eta factors, (first, second) as written in the kernels below; ROLES[term] is the weight of the
# assignment (first, second) = (A, B), 1 - ROLES[term] that of (B, A).  With B = A these are the imsrg++ kernels.
# The roles were fitted against [A, comm223ss(B, Gamma)]_{1b,2b} with explicit three-body intermediates (exact,
# all 0 or 1; tests/test_factorized_cross.py): where an intermediate contains Gamma, its Eta is the outer A.
ROLES = {
    # one-body part, 1b intermediates: goose tank Chi_a = A_nnnn B (+ transpose); Chi_b from Gamma and A
    "231_I": 1.0, "231_I_T": 1.0, "231_III": 1.0, "231_III_T": 1.0,
    # one-body part, 2b intermediates: B (A o F) Gamma and Bbar (Abar o O) Gammabar
    "231_IIb": 0.0, "231_IId": 0.0, "231_IIa": 0.0, "231_IIc": 0.0,
    # two-body part, 1b intermediates: CHI_I = A B (left lift), B A (right lift); CHI_II from Gamma and A
    "232_I_PL": 1.0, "232_I_PR": 0.0, "232_I_QL": 1.0, "232_I_QR": 0.0,
    "232_II_PL": 1.0, "232_II_PR": 1.0, "232_II_QL": 1.0, "232_II_QR": 1.0,
    # two-body part, 2b intermediates: III and IV from B and A; VI, VI2, V, VII from Gamma and A
    "232_P3": 0.0, "232_P3T": 0.0, "232_R3a": 0.0, "232_R3b": 0.0, "232_P6": 1.0, "232_P62": 1.0,
    "232_RVa": 1.0, "232_RVb": 1.0, "232_IVa": 0.0, "232_IVb": 0.0, "232_VIIa": 1.0, "232_VIIb": 1.0,
}


def _groups(A, B, terms, roles=None):
    """[(first, second, {term: weight})]: the assignments of (A, B) to the two Eta factors of ``terms``."""
    if B is None or B is A:
        return [(A, A, {t: 1.0 for t in terms})]
    roles = ROLES if roles is None else roles
    g = {}
    for t in terms:
        a = roles[t]
        if a != 0.0:
            g.setdefault("AB", {})[t] = a
        if a != 1.0:
            g.setdefault("BA", {})[t] = 1.0 - a
    return [((A, B) if k == "AB" else (B, A)) + (w,) for k, w in g.items()]


# ----------------------------------------------------------------------------- [Eta,[Eta,Gamma]_3b]_1b

def comm223_231_chi1b(Eta, Gamma, Z, inner=None):
    """Diagrams I (goose tank) and III of the one-body part, with one-body intermediates."""
    ms = Z.ms
    hEta, hZ = _sign(Eta), _sign(Gamma)
    lay = Eta.layout
    K_diag = get_contraction12(lay, (0, 0), "diag")
    K = get_contraction12(lay, (0, 0), (0, 0))
    n = ms.occ

    # Diagram I: Chi_a(d,e) = 1/(2j_d+1) sum_b sum_J [2 (Eta_nnnn Eta + h.c.)]^J(bd,be) (2J+1),
    # Eta_nnnn(x,y) = (P_x Q_y - Q_x P_y) Eta(x,y)
    Y = torch.zeros_like(Eta.two.data)
    for X, W, wt in _groups(Eta, inner, ("231_I", "231_I_T")):
        a, b = wt.get("231_I", 0.0), wt.get("231_I_T", 0.0)
        for ib, (chb, chk) in enumerate(lay.blocks):
            tbc = ms.channels[chb]
            E1, E2 = X.two.block(ib), W.two.block(ib)
            P, Q = _pair_weights(ms, tbc)
            Ennnn = P[:, None] * E1 * Q[None, :] - Q[:, None] * E1 * P[None, :]
            tmp = 2 * (Ennnn @ E2)
            off = lay.offsets[ib]
            Y[off:off + E1.numel()] += (a * tmp + b * tmp.T).reshape(-1)
    chi_a = K_diag(Y, _diag(np.ones(ms.norbits)))
    # Z_pq += 1/2 sum_de Chi_a(d,e) sum_J (2J+1)/(2j_p+1) Gamma^J(ep,dq)
    _add_one_body_lower(Z, 0.5 * K(Gamma.two.data, chi_a.T, herm_y=Gamma.herm), hZ)
    if use_goose_tank_only_1b:
        return

    # Diagram III: Chi_b(d,e) = 1/(2j_d+1) sum_J (2J+1) sum_a sum_bc (nbar_a nbar_e n_b n_c - nbar_b nbar_c n_a n_e)
    #                           Eta^J(bc,ae) Gamma^J(ad,bc)
    nbar = 1 - n
    for X, W, wt in _groups(Eta, inner, ("231_III_T", "231_III")):
        M1, M2 = _products(Gamma, X, (_w2P, _w2Q))
        chi_b = (K_diag(M1, _diag(nbar)) * config.to_device(nbar)[None, :]
                 - K_diag(M2, _diag(n)) * config.to_device(n)[None, :])
        M = wt.get("231_III_T", 0.0) * chi_b.T + wt.get("231_III", 0.0) * hEta * hZ * chi_b
        _add_one_body_lower(Z, 0.5 * K(W.two.data, M, herm_y=W.herm), hZ)


def comm223_231_chi2b(Eta, Gamma, Z, inner=None):
    """Diagrams IIa-IId of the one-body part, with two-body intermediates."""
    ms = Z.ms
    hGamma = _sign(Gamma)
    hZ = hGamma
    lay = Eta.layout
    K_diag = get_contraction12(lay, (0, 0), "diag")

    # IIb and IId: Chi = Eta (Eta o F) Gamma + hGamma (...)^T per channel, F(x,y) = P_x Q_y - Q_x P_y;
    # z_pq = 1/4 * 1/(2j_p+1) sum_c sum_J 4 (2J+1) Chi^J(cp, cq)
    Y = torch.zeros_like(Eta.two.data)
    for X, W, wt in _groups(Eta, inner, ("231_IIb", "231_IId")):
        a, b = wt.get("231_IIb", 0.0), wt.get("231_IId", 0.0)
        for ib, (chb, chk) in enumerate(lay.blocks):
            tbc = ms.channels[chb]
            E1, E2 = X.two.block(ib), W.two.block(ib)
            P, Q = _pair_weights(ms, tbc)
            F = P[:, None] * Q[None, :] - Q[:, None] * P[None, :]
            chi = (E1 @ (E2 * F)) @ Gamma.two.get_block(chb, chk)
            off = lay.offsets[ib]
            Y[off:off + E1.numel()] += (a * chi + b * hGamma * chi.T).reshape(-1)
    _add_one_body_lower(Z, K_diag(Y, _diag(np.ones(ms.norbits))), hZ)
    del Y

    # IIa and IIc: cross-coupled products EEG = (2J+1) Etabar[:n] (Etabar o O) Gammabar per CC channel
    fp = _full_pandya(ms)
    cc = {id(Eta): pandya_full(Eta, fp)}
    if inner is not None and inner is not Eta:
        cc[id(inner)] = pandya_full(inner, fp)
    YB = pandya_full(Gamma, fp)
    g = _gather231(ms, fp)
    half = g.flat.numel() // 2
    for X, W, wt in _groups(Eta, inner, ("231_IIa", "231_IIc")):
        XB, WB = cc[id(X)], cc[id(W)]
        eeg = dv.zeros(fp.size // 2)
        for ch, off, n, J in fp.channels:
            Xb = dv.here(XB[off:off + 4 * n * n]).view(2 * n, 2 * n)
            Wb = Xb if WB is XB else dv.here(WB[off:off + 4 * n * n]).view(2 * n, 2 * n)
            Yb = dv.here(YB[off:off + 4 * n * n]).view(2 * n, 2 * n)
            A, B = _cc_ph_weights(ms, fp, ch)
            O = A[:, None] * B[None, :] - B[:, None] * A[None, :]
            EE = (2 * J + 1) * (Xb[:n] @ (Wb * O))
            dv.store(eeg[off // 2:off // 2 + 2 * n * n], (EE @ Yb).reshape(-1))
        w = torch.cat([torch.full((half,), wt.get("231_IIa", 0.0), dtype=config.DTYPE, device=config.device),
                       torch.full((g.flat.numel() - half,), wt.get("231_IIc", 0.0), dtype=config.DTYPE,
                                  device=config.device)])
        vals = w * (g.c0 + hGamma * g.ch) * g.inv * dv.take(eeg, g.flat)
        del eeg
        dZ = torch.zeros(g.N * g.N, dtype=config.DTYPE, device=config.device).index_add_(0, g.target, vals)
        _add_one_body_lower(Z, dZ.view(g.N, g.N), hZ)
    del cc, YB


def comm223_232_chi1b(Eta, Gamma, Z, inner=None):
    """Diagrams Ia, Ib, IVa, IVb of the two-body part, with the one-body intermediates CHI_I and CHI_II."""
    ms = Z.ms
    hEta, hZ = _sign(Eta), _sign(Gamma)
    lay = Eta.layout
    K_diag = get_contraction12(lay, (0, 0), "diag")
    n = ms.occ
    nbar = 1 - n
    # CHI_I(p,q)  = 1/2 sum_J (2J+1)/(2j_q+1) [ sum_a nbar_a sum_ij n_i n_j Eta(ap,ij) Eta(ij,aq)
    #                                          + sum_i n_i sum_ab nbar_a nbar_b Eta(ip,ab) Eta(ab,iq) ]
    # CHI_II: the same with Gamma(ap,ij), Gamma(ip,ab) in place of the first Eta
    # Z_pqrs += sum_b [CHI_I(p,b) G_bqrs + CHI_I(q,b) G_pbrs + G_pqbs CHI_I(b,r) + G_pqrb CHI_I(b,s)]
    #         - hEta hZ [CHI_II(b,p) E_bqrs + CHI_II(b,q) E_pbrs] - [E_pqbs CHI_II(b,r) + E_pqrb CHI_II(b,s)]
    # With T(X) the lifted one-body operator (W = Y2 T(X): W_{:,rs} = sum_b Y_{:,bs} X_br + Y_{:,rb} X_bs):
    # Z2 += T(CHI_I^T)^T G + G T(CHI_I) - hEta hZ T(CHI_II)^T E - E T(CHI_II)
    # (L: left lift, R: right lift; P, Q: the two occupation weights)
    L = _lifted(ms)
    chis = []        # (chi for the left lift, chi for the right lift, operator they multiply, sign of the left term)
    for X, W, wt in _groups(Eta, inner, ("232_I_PL", "232_I_PR", "232_I_QL", "232_I_QR")):
        EP, EQ = _products(X, W, (_w2P, _w2Q))
        kp, kq = K_diag(EP, _diag(nbar)), K_diag(EQ, _diag(n))
        del EP, EQ
        chis.append((0.5 * (wt.get("232_I_PL", 0.0) * kp + wt.get("232_I_QL", 0.0) * kq),
                     0.5 * (wt.get("232_I_PR", 0.0) * kp + wt.get("232_I_QR", 0.0) * kq), Gamma, 1.0))
    for X, W, wt in _groups(Eta, inner, ("232_II_PL", "232_II_PR", "232_II_QL", "232_II_QR")):
        GP, GQ = _products(Gamma, X, (_w2P, _w2Q))
        kp, kq = K_diag(GP, _diag(nbar)), K_diag(GQ, _diag(n))
        del GP, GQ
        chis.append((0.5 * (wt.get("232_II_PL", 0.0) * kp + wt.get("232_II_QL", 0.0) * kq),
                     0.5 * (wt.get("232_II_PR", 0.0) * kp + wt.get("232_II_QR", 0.0) * kq), W, None))
    for ib, (chb, chk) in enumerate(Z.layout.blocks):
        if chb not in L.per_channel:
            continue
        D = None
        for chiL, chiR, Op, kind in chis:
            O = Op.two.get_block(chb, chk)
            if kind is not None:         # CHI_I: T(CHI_I^T)^T G + G T(CHI_I)
                d = (torch.sparse.mm(L.matrix_T(chb, chiL.T.contiguous()), O)
                     + torch.sparse.mm(L.matrix_T(chb, chiR), O.T.contiguous()).T)
            else:                        # CHI_II: - hEta hZ T(CHI_II)^T E - E T(CHI_II)
                d = (-hEta * hZ * torch.sparse.mm(L.matrix_T(chb, chiL), O)
                     - torch.sparse.mm(L.matrix_T(chb, chiR), O.T.contiguous()).T)
            D = d if D is None else D + d
        _add_two_body_upper(Z, ib, D)


def comm223_232_chi2b(Eta, Gamma, Z, inner=None):
    """Two-body part with two-body intermediates (all diagrams), scalar operators.

    The large buffers (cross-coupled and doubled) are allocated in the storage pool of devices.py and the CC
    products are built one at a time just before they are used."""
    ms = Z.ms
    hE, hG = _sign(Eta), _sign(Gamma)
    fp = _full_pandya(ms)
    lay = Z.layout
    two = inner is not None and inner is not Eta

    # cross-coupled E (of A and B), G and the products III = E N, V = G N, VI = G D, VI2 = hE D^T G
    cc = {id(Eta): pandya_full(Eta, fp)}
    if two:
        cc[id(inner)] = pandya_full(inner, fp)
    G = pandya_full(Gamma, fp)

    def cc_product(which, X, W=None):
        E1 = cc[id(X)]
        out = dv.zeros_like(G)
        for ch, off, n, J in fp.channels:
            sl = slice(off, off + 4 * n * n)
            Eb = dv.here(E1[sl]).view(2 * n, 2 * n)
            A, B, nx, ny = _occ_cc(ms, fp, ch)
            if which == "III":
                Wb = Eb if W is X else dv.here(cc[id(W)][sl]).view(2 * n, 2 * n)
                val = Eb @ (Wb * (B[:, None] * nx[None, :] + A[:, None] * (1 - nx)[None, :]))      # E N
            elif which == "V":
                M = Eb * (B[:, None] * nx[None, :] + A[:, None] * (1 - nx)[None, :])                # N
                val = dv.here(G[sl]).view(2 * n, 2 * n) @ M
            else:
                M = Eb * (A[:, None] * ny[None, :] + B[:, None] * (1 - ny)[None, :])                # D
                Gb = dv.here(G[sl]).view(2 * n, 2 * n)
                val = hE * (M.T @ Gb) if which == "VI2" else Gb @ M
            dv.store(out[sl], val.reshape(-1))
        return out

    def blocks(buf):
        for ib in range(len(lay.blocks)):
            sl = slice(lay.offsets[ib], lay.offsets[ib] + lay.shapes[ib][0] * lay.shapes[ib][1])
            yield ib, dv.here(buf[sl]).view(lay.shapes[ib])

    # Z += PIII G + G PIII^T - Eta PVI - PVI2 Eta  (PX: antisymmetrized inverse transforms of X)
    # RIII = -sum_K {ja jb J; jc jd K} ph(b,c,K) [III((b,c),(a,d)) + III((a,d),(b,c))]
    RIII = None
    for X, W, wt in _groups(Eta, inner, ("232_P3", "232_P3T", "232_R3a", "232_R3b")):
        III = cc_product("III", X, W)
        a, b = wt.get("232_P3", 0.0), wt.get("232_P3T", 0.0)
        if a or b:
            PIII = _std_from_cc(ms, lay, III, _INV, -1.0)
            for ib, P3 in blocks(PIII):
                g = Gamma.two.block(ib)
                Z.two.block(ib).add_(a * (P3 @ g) + b * (g @ P3.T))
            del PIII
        terms = [t for t in [(_ALL, (1, 2), (0, 3), (1, 2), -wt.get("232_R3a", 0.0), None),
                             (_ALL, (0, 3), (1, 2), (1, 2), -wt.get("232_R3b", 0.0), None)] if t[4] != 0.0]
        if terms:
            R = _cc_from(ms, III, "cc", terms)
            if RIII is None:
                RIII = R
            else:
                dv.add_into(RIII, R)
                del R
        del III
    for X, W, wt in _groups(Eta, inner, ("232_P6",)):
        Y = cc_product("VI", X)
        PVI = _std_from_cc(ms, lay, Y, _INV, -1.0)
        del Y
        for ib, P6 in blocks(PVI):
            Z.two.block(ib).sub_(wt["232_P6"] * (W.two.block(ib) @ P6))
        del PVI
    for X, W, wt in _groups(Eta, inner, ("232_P62",)):
        Y = cc_product("VI2", X)
        PVI2 = _std_from_cc(ms, lay, Y, _INV, -1.0)
        del Y
        for ib, P62 in blocks(PVI2):
            Z.two.block(ib).sub_(wt["232_P62"] * (P62 @ W.two.block(ib)))
        del PVI2

    # RV = +sum_K {...} ph(b,c,K) [V((a,d),(b,c)) + hE hG V((b,c),(a,d))];  F = E RV + G RIII
    F = None
    for X, W, wt in _groups(Eta, inner, ("232_RVa", "232_RVb")):
        Y = cc_product("V", X)
        terms = [t for t in [(_ALL, (0, 3), (1, 2), (1, 2), wt.get("232_RVa", 0.0), None),
                             (_ALL, (1, 2), (0, 3), (1, 2), hE * hG * wt.get("232_RVb", 0.0), None)] if t[4] != 0.0]
        RV = _cc_from(ms, Y, "cc", terms)
        del Y
        EW = cc[id(W)]
        for ch, off, n, J in fp.channels:          # E RV, written over RV
            sl = slice(off, off + 4 * n * n)
            Rv = dv.here(RV[sl]).view(2 * n, 2 * n)
            dv.store(RV[sl], (dv.here(EW[sl]).view(2 * n, 2 * n) @ Rv).reshape(-1))
        if F is None:
            F = RV
        else:
            dv.add_into(F, RV)
            del RV
    if RIII is not None:
        for ch, off, n, J in fp.channels:
            sl = slice(off, off + 4 * n * n)
            dv.acc(F[sl], (dv.here(G[sl]).view(2 * n, 2 * n) @ dv.here(RIII[sl]).view(2 * n, 2 * n)).reshape(-1))
        del RIII
    dv.add_into(Z.two.data, _std_from_cc(ms, lay, F, _MODE1, -1.0, phase_ab=True))
    del F

    # standard-channel intermediates IV = EP (EP o C) + (EP (EP o D))^T,  VII = GP (EP o D) + hE (EP o D)^T GP
    dbl = _std_doubled(ms)
    sd = {id(Eta): _std_doubled_op(Eta)}
    if two:
        sd[id(inner)] = _std_doubled_op(inner)
    GP = _std_doubled_op(Gamma)

    def occ_dbl(ch):
        tbc = ms.channels[ch]
        x = np.concatenate([tbc.p, tbc.q])
        y = np.concatenate([tbc.q, tbc.p])
        occ = ms.occ
        P = config.to_device(occ[x] * occ[y])
        Q = config.to_device((1 - occ[x]) * (1 - occ[y]))
        return P, Q, config.to_device(occ[x]), config.to_device(occ[y])

    RIV = None
    for X, W, wt in _groups(Eta, inner, ("232_IVa", "232_IVb")):
        a, b = wt.get("232_IVa", 0.0), wt.get("232_IVb", 0.0)
        IV = dv.zeros_like(GP)
        for ch, off, n, J in dbl.channels:
            sl = slice(off, off + 4 * n * n)
            ep = dv.here(sd[id(X)][sl]).view(2 * n, 2 * n)
            ew = ep if W is X else dv.here(sd[id(W)][sl]).view(2 * n, 2 * n)
            P, Q, nx, ny = occ_dbl(ch)
            C = ew * (Q[:, None] * nx[None, :] + P[:, None] * (1 - nx)[None, :])
            D = ew * (Q[:, None] * ny[None, :] + P[:, None] * (1 - ny)[None, :])
            dv.store(IV[sl], (a * (ep @ C) + b * (ep @ D).T).reshape(-1))
        R = _cc_from(ms, IV, "std", [(_ALL, (0, 3), (2, 1), None, -1.0, None)])
        del IV
        if RIV is None:
            RIV = R
        else:
            dv.add_into(RIV, R)
            del R
    for X, W, wt in _groups(Eta, inner, ("232_VIIa", "232_VIIb")):
        a, b = wt.get("232_VIIa", 0.0), wt.get("232_VIIb", 0.0)
        VII = dv.zeros_like(GP)
        for ch, off, n, J in dbl.channels:
            sl = slice(off, off + 4 * n * n)
            ep = dv.here(sd[id(X)][sl]).view(2 * n, 2 * n)
            gp = dv.here(GP[sl]).view(2 * n, 2 * n)
            P, Q, nx, ny = occ_dbl(ch)
            D = ep * (Q[:, None] * ny[None, :] + P[:, None] * (1 - ny)[None, :])
            dv.store(VII[sl], (a * (gp @ D) + b * hE * (D.T @ gp)).reshape(-1))
        RVII = _cc_from(ms, VII, "std", [(_ALL, (0, 3), (1, 2), (1, 2), 1.0, None)])
        del VII
        EW = cc[id(W)]
        for ch, off, n, J in fp.channels:          # F3 = RVII E, written over RVII
            sl = slice(off, off + 4 * n * n)
            R7 = dv.here(RVII[sl]).view(2 * n, 2 * n)
            dv.store(RVII[sl], (R7 @ dv.here(EW[sl]).view(2 * n, 2 * n)).reshape(-1))
        dv.add_into(Z.two.data, _std_from_cc(ms, lay, RVII, _INV_QP, -0.5, phase_ab=True))
        del RVII
    del sd, GP, cc
    # F2 = RIV G (over RIV)
    for ch, off, n, J in fp.channels:
        sl = slice(off, off + 4 * n * n)
        R4 = dv.here(RIV[sl]).view(2 * n, 2 * n)
        dv.store(RIV[sl], (R4 @ dv.here(G[sl]).view(2 * n, 2 * n)).reshape(-1))
    del G
    dv.add_into(Z.two.data, _std_from_cc(ms, lay, RIV, _INV, -0.5))


# ----------------------------------------------------------------------------- drivers

def _not_reduced(op):
    if op.reduced:
        return op.copy().make_not_reduced()
    return op


def _run_tensor(name, Eta, Gamma, Z, inner=None):
    """Tensor (or parity-changing) Gamma: commutator/factorized_tensor.py, with reduced Gamma and Z."""
    from . import factorized_tensor as FT
    if not Eta.is_scalar or not (inner is None or inner.is_scalar):
        raise NotImplementedError("Factorized double commutators need a scalar Eta")
    Eta = _not_reduced(Eta)
    inner = None if inner is None else _not_reduced(inner)
    if not Gamma.reduced:
        Gamma = Gamma.copy().make_reduced()
    z_was_reduced = Z.reduced
    if not z_was_reduced:
        Z.make_reduced()
    if use_1b_intermediates:
        getattr(FT, name + "_chi1b")(Eta, Gamma, Z, inner=inner)
    if use_2b_intermediates:
        getattr(FT, name + "_chi2b")(Eta, Gamma, Z, inner=inner)
    if not z_was_reduced:
        Z.make_not_reduced()


def _run(chi1b, chi2b, Eta, Gamma, Z, inner=None):
    if not (use_1b_intermediates or use_2b_intermediates):
        return              # both topologies switched off: nothing to add (as imsrg++)
    Eta, Gamma, inner = dv.compute(Eta), dv.compute(Gamma), dv.compute(inner)
    if inner is not None and _sign(inner) != _sign(Eta):
        raise ValueError("the outer and inner operators of a factorized double commutator need the same hermiticity")
    if not (Gamma.is_scalar and Z.is_scalar):
        _run_tensor("comm223_231" if chi1b is comm223_231_chi1b else "comm223_232", Eta, Gamma, Z, inner)
        return
    _check(Eta, Gamma, Z)
    if inner is not None:
        _check(inner, Gamma, Z)
        inner = _not_reduced(inner)
    Eta, Gamma = _not_reduced(Eta), _not_reduced(Gamma)
    z_was_reduced = Z.reduced
    if z_was_reduced:
        Z.make_not_reduced()
    if use_1b_intermediates:
        chi1b(Eta, Gamma, Z, inner=inner)
    if use_2b_intermediates:
        if chi2b is None:
            raise NotImplementedError("Factorized double commutators with two-body intermediates are not ported yet; "
                                      "set use_2b_intermediates = False")
        chi2b(Eta, Gamma, Z, inner=inner)
    if z_was_reduced:
        Z.make_reduced()


def comm223_231(Eta, Gamma, Z, inner=None):
    """Z_1b += [Eta, [inner, Gamma]_3b]_1b, inner = Eta by default (Commutator::FactorizedDoubleCommutator::comm223_231)."""
    with config.profiler.time("comm223_231"):
        _run(comm223_231_chi1b, comm223_231_chi2b, Eta, Gamma, Z, inner)


def comm223_232(Eta, Gamma, Z, inner=None):
    """Z_2b += [Eta, [inner, Gamma]_3b]_2b, inner = Eta by default (Commutator::FactorizedDoubleCommutator::comm223_232)."""
    with config.profiler.time("comm223_232"):
        _run(comm223_232_chi1b, comm223_232_chi2b, Eta, Gamma, Z, inner)
