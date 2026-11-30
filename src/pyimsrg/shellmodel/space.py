"""M-scheme single-particle states, Slater determinants of one species, and the proton x neutron basis.

* single-particle m-states: per species, orbit by orbit in file order, m from -j to j; bit k of a Slater
  determinant (int64) is the k-th m-state of its species (at most 63 m-states per species);
* a determinant |s> = a+_{k1} a+_{k2} ... |0> with k1 < k2 < ... (creation operators in increasing order);
* a SpeciesSpace (species, number of particles) groups its determinants in sectors (2M, parity) and keeps each
  sector sorted, so that a determinant is found by searchsorted;
* a Basis (Z, N valence particles, 2M, parity) is the direct sum of blocks proton sector x neutron sector with
  2M_p + 2M_n = 2M and parity_p parity_n = parity.
* truncations (hw, particle-hole, as KSHELL's partitions): each one is an integer weight per m-state (2n+l of
  its orbit, or the number of times its orbit is listed) and a window [lo, hi] for the total weight of the
  occupied states.  The sectors then also carry the weight sums of their species, (2M, parity, s_1, ...), and
  a block is kept when lo_i <= s_i(protons) + s_i(neutrons) <= hi_i for every truncation.  A vector is stored block by block, each block an
  [n_neutron x n_proton] row-major matrix (rows: neutron determinants, columns: proton determinants);
  the full state is sum_{P,N} X[N, P] A+_P B+_N |0> (proton creation operators to the left).
"""
from math import comb

import numpy as np

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def popcount(x):
    """Number of set bits of an int64 array (x >= 0)."""
    x = np.ascontiguousarray(x, dtype=np.int64)
    return _POP8[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)


class MStates:
    """The m-states of one species: arrays orbit (file index), j2, m2, l, and the index of (orbit, m2)."""

    def __init__(self, orbits):
        orb, j2, m2, l = [], [], [], []
        for o in orbits:
            for m in range(-o.j2, o.j2 + 1, 2):
                orb.append(o.index)
                j2.append(o.j2)
                m2.append(m)
                l.append(o.l)
        self.orbit = np.array(orb, dtype=np.int64)
        self.j2 = np.array(j2, dtype=np.int64)
        self.m2 = np.array(m2, dtype=np.int64)
        self.l = np.array(l, dtype=np.int64)
        self.n = len(orb)
        if self.n > 63:
            raise ValueError(f"{self.n} m-states for one species (at most 63)")
        self.index = {(int(o), int(m)): k for k, (o, m) in enumerate(zip(self.orbit, self.m2))}


def _combinations(nm, k):
    """All int64 bit patterns with k of the nm low bits set, in increasing order."""
    if k < 0 or k > nm:
        return np.zeros(0, dtype=np.int64)
    if k > nm // 2:                     # enumerate the holes
        full = (1 << nm) - 1
        return np.sort(full ^ _combinations(nm, nm - k))
    states = np.zeros(1, dtype=np.int64)
    count = np.zeros(1, dtype=np.int64)
    for b in range(nm):
        rem = nm - b - 1
        take = states | np.int64(1 << b)
        ctake = count + 1
        keep_n = (count + rem >= k)
        keep_t = (ctake <= k) & (ctake + rem >= k)
        states = np.concatenate([states[keep_n], take[keep_t]])
        count = np.concatenate([count[keep_n], ctake[keep_t]])
    out = np.sort(states)
    assert len(out) == comb(nm, k)
    return out


class SpeciesSpace:
    """Slater determinants of `nparticles` particles in the m-states `ms`, by sector (2M, parity 0/1) or, with
    truncation weights (list of int arrays over the m-states), (2M, parity, s_1, s_2, ...)."""

    def __init__(self, ms, nparticles, weights=()):
        self.ms, self.n = ms, nparticles
        sds = _combinations(ms.n, nparticles)
        cols = [np.zeros(len(sds), dtype=np.int64) for _ in range(2 + len(weights))]
        for k in range(ms.n):
            occ = (sds >> k) & 1
            cols[0] += occ * ms.m2[k]
            cols[1] += occ * ms.l[k]
            for i, w in enumerate(weights):
                cols[2 + i] += occ * int(w[k])
        cols[1] %= 2
        self.sectors = {}
        if len(sds):
            order = np.lexsort((sds,) + tuple(cols[::-1]))
            sds = sds[order]
            cols = [c[order] for c in cols]
            K = np.stack(cols, 1)
            bounds = np.flatnonzero(np.any(np.diff(K, axis=0) != 0, axis=1)) + 1
            for s in np.split(np.arange(len(sds)), bounds):
                self.sectors[tuple(int(x) for x in K[s[0]])] = sds[s]

        # all determinants: concatenated by sector (iteration order) and globally sorted (lookup)
        keys = list(self.sectors)
        self.keys = keys
        self.key_index = {k: i for i, k in enumerate(keys)}
        if keys:
            self.cat_bits = np.concatenate([self.sectors[k] for k in keys])
            self.cat_sector = np.concatenate([np.full(len(self.sectors[k]), i) for i, k in enumerate(keys)])
            self.cat_local = np.concatenate([np.arange(len(self.sectors[k])) for k in keys])
            order = np.argsort(self.cat_bits)
            self.sorted_bits = self.cat_bits[order]
            self.sorted_sector = self.cat_sector[order]
            self.sorted_local = self.cat_local[order]
        else:
            self.cat_bits = self.cat_sector = self.cat_local = np.zeros(0, dtype=np.int64)
            self.sorted_bits = self.sorted_sector = self.sorted_local = np.zeros(0, dtype=np.int64)

    def lookup(self, bits):
        """(sector index, local index) of determinants known to be in this space."""
        pos = np.searchsorted(self.sorted_bits, bits)
        return self.sorted_sector[pos], self.sorted_local[pos]

    def size(self, key):
        s = self.sectors.get(key)
        return 0 if s is None else len(s)

    def find(self, key, bits):
        """Local indices of `bits` in sector `key` (-1 if absent)."""
        s = self.sectors.get(key)
        if s is None:
            return -np.ones(len(bits), dtype=np.int64)
        pos = np.searchsorted(s, bits)
        pos = np.minimum(pos, len(s) - 1)
        return np.where(s[pos] == bits, pos, -1)


class Basis:
    """Proton x neutron M-scheme basis of (Z, N) valence particles, total 2M and parity (0 for +, 1 for -);
    `windows` [(lo, hi), ...]: the truncations (the sector keys of both spaces carry their weight sums).

    One block per proton sector kp: its rows are the neutron determinants of all the neutron sectors kn allowed
    with kp (2M_n = 2M - 2M_p, the parities and the truncation windows), concatenated ("segments"); its columns
    the proton determinants of kp.  blocks[ib] = (kp, segs {kn: (row offset, n)}, offset, n_rows, n_proton)."""

    def __init__(self, pspace, nspace, M2, parity, windows=()):
        self.pspace, self.nspace, self.M2, self.parity = pspace, nspace, int(M2), int(parity)
        self.Z, self.N = pspace.n, nspace.n
        self.blocks = []
        self.index = {}
        self.seg = {}               # (kp, kn) -> (block, row offset)
        nbyMP = {}
        for kn in nspace.sectors:
            nbyMP.setdefault(kn[:2], []).append(kn)
        off = 0
        for kp, sp in sorted(pspace.sectors.items()):
            Mp, pp = kp[:2]
            segs, nrow = {}, 0
            for kn in sorted(nbyMP.get((self.M2 - Mp, (parity - pp) % 2), [])):
                if not all(lo <= a + b <= hi for (lo, hi), a, b in zip(windows, kp[2:], kn[2:])):
                    continue
                segs[kn] = (nrow, len(nspace.sectors[kn]))
                nrow += len(nspace.sectors[kn])
            if not segs:
                continue
            ib = len(self.blocks)
            self.index[kp] = ib
            for kn, (r0, _) in segs.items():
                self.seg[(kp, kn)] = (ib, r0)
            self.blocks.append((kp, segs, off, nrow, len(sp)))
            off += nrow * len(sp)
        self.dim = off

    def view(self, vec, ib):
        _, _, off, nr, npr = self.blocks[ib]
        return vec[off:off + nr * npr].view((nr, npr) + tuple(vec.shape[1:]))
