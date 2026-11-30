"""M-scheme form of a .snt operator, split into products of proton and neutron "words".

Global m-state index g: the proton m-states (MStates order) then the neutron ones.  A component mu (doubled,
2 mu) of the operator is

    O = sum_{g,h} O1[g,h] a+_g a_h + sum_{g1<g2, g3<g4} O2[g1,g2,g3,g4] a+_g1 a+_g2 a_g4 a_g3,

with O1, O2 from the reduced (or plain scalar) matrix elements of the file:
    <a m_a| T^L_mu |b m_b> = <j_b m_b L mu | j_a m_a> / sqrt(2 j_a + 1) <a||T||b>,
    A+_JM(ab) = (1 + d_ab)^(-1/2) sum <j_a m_a j_b m_b | J M> a+_a a+_b,
    <(ab) Jb Mb| T^L_mu |(cd) Jk Mk> = <Jk Mk L mu | Jb Mb> / sqrt(2 Jb + 1) <(ab) Jb || T || (cd) Jk>.

A word of a species is a normal-ordered string a+_c1 a+_c2 ... a_a2 a_a1 (creation indices increasing, the
annihilation part the adjoint of a+_a1 a+_a2 with a1 < a2).  Word types: 'c', 'a', 'ca', 'cc', 'aa', 'cca', 'caa'.
Every piece of O is written as  sign x (proton word) (neutron word)  (or a single-species piece), with the sign
of the reordering; Term objects carry the coefficient matrices C[proton words, neutron words].
"""
from functools import lru_cache
from math import sqrt

import numpy as np

from ..angmom.wigner import cg


WORD_SHAPES = {"c": (1, 0), "a": (0, 1), "ca": (1, 1), "cc": (2, 0), "aa": (0, 2), "cca": (2, 1), "caa": (1, 2)}


class Words:
    """All words of one type for n m-states: arrays cre [K, nc], ann [K, na] and the index of a word."""

    def __init__(self, n, kind):
        self.n, self.kind = n, kind
        nc, na = WORD_SHAPES[kind]
        self.pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64).reshape(-1, 2)
        self.pair_index = -np.ones((n, n), dtype=np.int64)
        self.pair_index[self.pairs[:, 0], self.pairs[:, 1]] = np.arange(len(self.pairs))
        single = np.arange(n, dtype=np.int64)[:, None]
        parts = {1: single, 2: self.pairs, 0: np.zeros((1, 0), dtype=np.int64)}
        C, A = parts[nc], parts[na]
        self.cre = np.repeat(C, len(A), axis=0)
        self.ann = np.tile(A, (len(C), 1))
        self.size = len(self.cre)
        self.nA = len(A)

    def index(self, cre, ann):
        """Word index from creation and annihilation index arrays ([..., nc], [..., na], increasing)."""
        nc, na = WORD_SHAPES[self.kind]
        ic = cre[..., 0] if nc == 1 else (self.pair_index[cre[..., 0], cre[..., 1]] if nc == 2 else 0)
        ia = ann[..., 0] if na == 1 else (self.pair_index[ann[..., 0], ann[..., 1]] if na == 2 else 0)
        return ic * self.nA + ia


@lru_cache(maxsize=None)
def _cg_array(j2a, j2b, J2):
    """C[M, ma, mb] = <ja ma jb mb | J M> (indices from -j)."""
    out = np.zeros((J2 + 1, j2a + 1, j2b + 1))
    for ia, ma in enumerate(range(-j2a, j2a + 1, 2)):
        for ib, mb in enumerate(range(-j2b, j2b + 1, 2)):
            M = ma + mb
            if abs(M) <= J2:
                out[(M + J2) // 2, ia, ib] = cg(j2a / 2, ma / 2, j2b / 2, mb / 2, J2 / 2, M / 2)
    return out


@lru_cache(maxsize=None)
def _wigner_eckart(Jb2, Jk2, L2, mu2):
    """W[Mb, Mk] = <Jk Mk L mu | Jb Mb> / sqrt(Jb2 + 1) (indices from -J)."""
    out = np.zeros((Jb2 + 1, Jk2 + 1))
    for ik, Mk in enumerate(range(-Jk2, Jk2 + 1, 2)):
        Mb = Mk + mu2
        if abs(Mb) <= Jb2:
            out[(Mb + Jb2) // 2, ik] = cg(Jk2 / 2, Mk / 2, L2 / 2, mu2 / 2, Jb2 / 2, Mb / 2) / sqrt(Jb2 + 1)
    return out


class MSchemeOperator:
    """O1 [nG, nG] and the antisymmetrized O2 [nG]^4 of one component of a .snt operator (see module doc)."""

    def __init__(self, snt, pms, nms, mu2=0, parts=("1b", "2b"), tbme_scale=1.0):
        self.snt, self.pms, self.nms, self.mu2 = snt, pms, nms, mu2
        self.nP, self.nN = pms.n, nms.n
        nG = self.nP + self.nN
        self.nG = nG
        L2 = 2 * snt.rank_J
        # orbit -> global m-state indices
        orb_g = {}
        for k in range(pms.n):
            orb_g.setdefault(int(pms.orbit[k]), []).append(k)
        for k in range(nms.n):
            orb_g.setdefault(int(nms.orbit[k]), []).append(self.nP + k)
        self.orb_g = {o: np.array(v, dtype=np.int64) for o, v in orb_g.items()}
        j2 = {o.index: o.j2 for o in snt.orbits}
        self.O1 = np.zeros((nG, nG))
        if "1b" in parts:
            for (a, b), v in snt.one.items():
                if v == 0.0 or a not in self.orb_g or b not in self.orb_g:
                    continue
                ga, gb = self.orb_g[a], self.orb_g[b]
                if snt.reduced:
                    blk = _wigner_eckart(j2[a], j2[b], L2, mu2)          # [ma, mb]
                else:
                    if j2[a] != j2[b] or mu2 != 0:
                        continue
                    blk = np.eye(j2[a] + 1)
                self.O1[np.ix_(ga, gb)] += v * blk
        self.O2 = np.zeros((nG,) * 4) if "2b" in parts and snt.two else None
        if self.O2 is not None:
            T = np.zeros((nG,) * 4)          # coefficient of a+_g1 a+_g2 a_g4 a_g3, not antisymmetrized
            for (a, b, c, d, Jb, Jk), v in snt.two.items():
                if v == 0.0 or any(o not in self.orb_g for o in (a, b, c, d)):
                    continue
                if snt.reduced:
                    W = _wigner_eckart(2 * Jb, 2 * Jk, L2, mu2)
                else:
                    if Jb != Jk or mu2 != 0:
                        continue
                    W = np.eye(2 * Jb + 1)
                if not W.any():
                    continue
                Cb = _cg_array(j2[a], j2[b], 2 * Jb) * (1 / sqrt(2) if a == b else 1.0)
                Ck = _cg_array(j2[c], j2[d], 2 * Jk) * (1 / sqrt(2) if c == d else 1.0)
                blk = np.einsum("MN,Mxy,Nzw->xyzw", W, Cb, Ck)
                T[np.ix_(self.orb_g[a], self.orb_g[b], self.orb_g[c], self.orb_g[d])] += v * tbme_scale * blk
            O2 = T - T.transpose(1, 0, 2, 3) - T.transpose(0, 1, 3, 2) + T.transpose(1, 0, 3, 2)
            iu = np.triu(np.ones((nG, nG), dtype=bool), 1)
            mask = iu[:, :, None, None] & iu[None, None, :, :]
            self.O2 = np.where(mask, O2, 0.0)


class Term:
    """A piece of an operator.

    kind 'cross': sign (-1)^(n_neutron_ops Z_ket) x sum C[i, j] (proton word i) (neutron word j)
                  (ptype, ntype the word types); 'p2' / 'n2': two-body of one species,
                  sum C[i, j] (cc word i)(aa word j); 'p1' / 'n1': one-body of one species, sum w[i] (ca word i).
    """

    def __init__(self, kind, C, ptype=None, ntype=None):
        self.kind, self.C, self.ptype, self.ntype = kind, C, ptype, ntype


def split_terms(mop, dZ):
    """The Terms of an MSchemeOperator that change the proton number by dZ (bra Z - ket Z)."""
    P, N = mop.nP, mop.nN
    Pw = {k: Words(P, k) for k in WORD_SHAPES}
    Nw = {k: Words(N, k) for k in WORD_SHAPES}
    terms = []
    O1, O2 = mop.O1, mop.O2
    sP, sN = slice(0, P), slice(P, P + N)
    tol = 0.0

    def nz(x):
        return x is not None and np.any(np.abs(x) > tol)

    # one-body
    if dZ == 0:
        for kind, s, W in (("p1", sP, Pw["ca"]), ("n1", sN, Nw["ca"])):
            blk = O1[s, s]
            if nz(blk):
                w = np.zeros(W.size)
                n = blk.shape[0]
                g, h = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
                w[W.index(g.reshape(-1, 1), h.reshape(-1, 1))] = blk.reshape(-1)
                terms.append(Term(kind, w))
    elif dZ == 1:
        blk = O1[sP, sN]                                   # a+_p a_n
        if nz(blk):
            terms.append(Term("cross", blk.copy(), "c", "a"))
    elif dZ == -1:
        blk = O1[sN, sP]                                   # a+_n a_p = - a_p a+_n
        if nz(blk):
            terms.append(Term("cross", -blk.T.copy(), "a", "c"))
    if O2 is None:
        return terms
    pP, pN = Pw["cc"].pairs, Nw["cc"].pairs              # increasing pairs (local indices)
    if dZ == 0:
        pp = O2[sP, sP, sP, sP][pP[:, 0], pP[:, 1]][:, pP[:, 0], pP[:, 1]] if len(pP) else None
        if nz(pp):
            terms.append(Term("p2", pp))
        nn = O2[sN, sN, sN, sN][pN[:, 0], pN[:, 1]][:, pN[:, 0], pN[:, 1]] if len(pN) else None
        if nz(nn):
            terms.append(Term("n2", nn))
        pn = O2[sP, sN, sP, sN]                           # [g1 p, g2 n, g3 p, g4 n]
        if nz(pn):
            # (a+_g1 a_g3)_p (a+_g2 a_g4)_n, 'ca' index c * n + a
            C = pn.transpose(0, 2, 1, 3).reshape(P * P, N * N)
            terms.append(Term("cross", C, "ca", "ca"))
    elif dZ == 2:
        blk = O2[sP, sP, sN, sN]
        if len(pP) and len(pN):
            C = blk[pP[:, 0], pP[:, 1]][:, pN[:, 0], pN[:, 1]]
            if nz(C):
                terms.append(Term("cross", C, "cc", "aa"))
    elif dZ == -2:
        blk = O2[sN, sN, sP, sP]                          # bra nn, ket pp: (a a)_p (a+ a+)_n
        if len(pP) and len(pN):
            C = blk[pN[:, 0], pN[:, 1]][:, pP[:, 0], pP[:, 1]].T
            if nz(C):
                terms.append(Term("cross", C.copy(), "aa", "cc"))
    elif dZ == 1:
        # bra pp, ket pn: - (a+_g1 a+_g2 a_g3)_p (a_g4)_n
        if len(pP):
            blk = O2[sP, sP, sP, sN][pP[:, 0], pP[:, 1]]          # [pair, g3, g4]
            if nz(blk):
                C = -blk.reshape(len(pP) * P, N)                    # 'cca' index pair * P + a
                terms.append(Term("cross", C, "cca", "a"))
        # bra pn, ket nn: (a+_g1)_p (a+_g2 a_g4 a_g3)_n
        if len(pN):
            blk = O2[sP, sN, sN, sN][:, :, pN[:, 0], pN[:, 1]]      # [g1, g2, pair]
            if nz(blk):
                C = blk.reshape(P, N * len(pN))                     # 'caa' index c * npairs + pair
                terms.append(Term("cross", C, "c", "caa"))
    elif dZ == -1:
        # bra pn, ket pp: (a+_g1 a_g4 a_g3)_p (a+_g2)_n
        if len(pP):
            blk = O2[sP, sN, sP, sP][:, :, pP[:, 0], pP[:, 1]]      # [g1, g2, pair]
            if nz(blk):
                C = blk.transpose(0, 2, 1).reshape(P * len(pP), N)  # 'caa' (g1, pair) x 'c' g2
                terms.append(Term("cross", C, "caa", "c"))
        # bra nn, ket pn: - (a_g3)_p (a+_g1 a+_g2 a_g4)_n
        if len(pN):
            blk = O2[sN, sN, sP, sN][pN[:, 0], pN[:, 1]]          # [pair, g3, g4]
            if nz(blk):
                C = -blk.transpose(1, 0, 2).reshape(P, len(pN) * N)  # 'a' g3 x 'cca' (pair, g4)
                terms.append(Term("cross", C, "a", "cca"))
    return terms
