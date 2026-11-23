"""Three-body matrix elements in the NO2B format (port of ThreeBodyStorage_no2b).

File format (Miyagi's NO2B, .stream.bin / .me3j / .gz):  isospin-coupled
elements <(ab)Jab Tab, c; T | V | (de)Jab Tde, f; T>, already summed over the
total J with weight (2J+1).  Loop order in the file:

    i1; i2<=i1; i3; i4<=i1; i5<=i4; i6 (l6=l3, j6=j3);  J;  (T12,T45,T3) in 5 combos

Only the prefix of the file needed for the model-space emax is read.

Storage mirrors imsrg++: channels (J2, P2, J1=j_c, P1, T3), states
(a<=b, c, Tab) [the (b,a) ordering gives a phase], packed symmetric matrices.

Two contractions are provided (they are all that HF + the NO2B approximation need):
  * ``monopole_contract(rho)``  -> V3_ij = sum rho_ab rho_cd Vmon3(a c i; b d j), used in the Fock matrix
  * ``no2b_channel(tbc, rho)``  -> V3NO^J_(pq),(p'q') = sum_ab rho_ab V(p q a; p' q' b; J)/(2J+1) /norms

Storages can be scaled and added (``*=``, ``+=``, ``-=``), e.g. to build a Hamiltonian from one file
per low-energy constant, see ``weighted_sum``.
"""
import copy
import gzip
import math
import os
from functools import lru_cache

import numpy as np
import torch

from .. import config
from ..angmom.wigner import cg
from ..config import log

ISO_COMBOS = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1), (1, 1, 3)]  # (T12, T45, 2T3)


def iso_orbits(emax, lmax):
    """List of (n, l, 2j, e) in the standard order used by the NO2B files."""
    orbs = []
    for e in range(emax + 1):
        for l in range(e % 2, min(e, lmax) + 1, 2):
            n = (e - l) // 2
            for j2 in range(abs(2 * l - 1), 2 * l + 2, 2):
                orbs.append((n, l, j2, e))
    return np.array(orbs, dtype=np.int64).reshape(-1, 4)


def _file_blocks(orbs, Emax, E2max, E3max, emax_ms):
    """The orbit combinations of a NO2B file in file order, one block per (i1, i2).

    Yields (i1, i2, I3, I4, I5, I6, Jmin, nJ, offset, nrec): the combinations of the block that have
    records, their lowest J and number of J values, the offset of their first record in the block
    and the number of records of the block (5 isospin records per J).  Combinations with e3 > emax_ms
    come last in a block (i3 is the outer loop) and are only counted, not listed.
    """
    n, l, j, e = orbs[:, 0], orbs[:, 1], orbs[:, 2], orbs[:, 3]
    # (i3, i6) with the same (l, j), ordered by i3 then i6
    P3, P6 = np.nonzero((l[:, None] == l[None, :]) & (j[:, None] == j[None, :]))
    for i1 in range(len(orbs)):
        if e[i1] > emax_ms or e[i1] > Emax:
            continue
        # (i4, i5) pairs with i4 <= i1, i5 <= i4, lexicographic
        i4s, i5s = np.tril_indices(i1 + 1)
        ok = (e[i4s] <= Emax) & (e[i5s] <= Emax) & (e[i4s] + e[i5s] <= E2max)
        i4s, i5s = i4s[ok], i5s[ok]
        n45 = len(i4s)
        if n45 == 0:
            continue
        e6s = np.arange(Emax + 1)
        for i2 in range(i1 + 1):
            if e[i2] > Emax or e[i1] + e[i2] > E2max:
                continue
            ok3 = ((e[P3] + e[i2] <= E2max) & (e[P3] + e[i1] <= E2max) & (e[P3] + e[i1] + e[i2] <= E3max))
            p3, p6 = P3[ok3], P6[ok3]
            if len(p3) == 0:
                continue
            # In a group (fixed i3) the records come for each (i4, i5) pair q, then for i6 (same l, j as
            # i3, increasing e6).  q allows i6 up to an e6 threshold, so the i6 with records are a prefix.
            # l6 = l3: parity only requires l1 + l2 = l4 + l5 (mod 2).
            Jmin45 = np.maximum(abs(j[i1] - j[i2]), np.abs(j[i4s] - j[i5s])) // 2
            nJ45 = np.maximum(np.minimum(j[i1] + j[i2], j[i4s] + j[i5s]) // 2 - Jmin45 + 1, 0)
            nJ45 = nJ45 * ((l[i1] + l[i2]) % 2 == (l[i4s] + l[i5s]) % 2)
            e6max = np.minimum(np.minimum(E2max - e[i4s], E2max - e[i5s]), E3max - e[i4s] - e[i5s])
            # groups with e3 > emax_ms come last and are only counted
            tail = e[p3] > emax_ms
            n6 = np.searchsorted(np.sort(e[p6[tail]]), e6max, side="right") if tail.any() else 0
            ntail = 5 * int(np.sum(nJ45 * n6))
            p3, p6 = p3[~tail], p6[~tail]
            starts = np.flatnonzero(np.r_[True, p3[1:] != p3[:-1]]) if len(p3) else np.zeros(0, dtype=np.int64)
            ends = np.r_[starts[1:], len(p3)]
            # nv[g, q]: i6 with records; nk[g, q]: those with e6 <= emax_ms (listed)
            nv = np.zeros((len(starts), n45), dtype=np.int64)
            nk = np.zeros((len(starts), n45), dtype=np.int64)
            for gi, (s0, s1) in enumerate(zip(starts, ends)):
                e6 = e[p6[s0:s1]]
                nv[gi] = np.searchsorted(e6, e6max, side="right")
                nk[gi] = np.minimum(nv[gi], np.searchsorted(e6, emax_ms, side="right"))
            rowrec = (5 * nJ45)[None, :] * nv
            nrec = int(rowrec.sum()) + ntail
            if nrec == 0:
                continue
            rowoff = (np.cumsum(rowrec) - rowrec.ravel()).reshape(rowrec.shape)
            # listed combinations: (group g, pair q, position r of i6 in the group)
            cnt = nk.ravel()
            gq = np.repeat(np.arange(cnt.size), cnt)
            r = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            g, q = gq // n45, gq % n45
            I3, I6 = p3[starts[g]], p6[starts[g] + r]
            yield (i1, i2, I3, i4s[q], i5s[q], I6, Jmin45[q], nJ45[q],
                   rowoff.ravel()[gq] + 5 * nJ45[q] * r, nrec)


def count_me(orbs, Emax, E2max, E3max, emax_ms):
    """Number of elements to read (ThreeBodyStorage_no2b::CountME)."""
    return sum(blk[-1] for blk in _file_blocks(orbs, Emax, E2max, E3max, emax_ms))


class _ValueReader:
    """Sequential access to the matrix elements of a NO2B file."""

    def __init__(self, filename, mode, dtype):
        self.mode = mode
        self.dtype = dtype
        self.pos = 0
        if mode == "bin":
            self.n_total = os.path.getsize(filename) // np.dtype(dtype).itemsize
            self.mm = np.memmap(filename, dtype=dtype, mode="r", shape=(self.n_total,))
        else:
            opener = gzip.open if mode == "gz" else open
            self.f = opener(filename, "rt")
            self.f.readline()
            self.buf = np.zeros(0)

    def take(self, n):
        """The next n values: a view of the file (bin, in the file precision) or float64 (text)."""
        if self.mode == "bin":
            m = max(0, min(n, self.n_total - self.pos))
            out = self.mm[self.pos:self.pos + m]
            if m < n:   # past the end of the file: zeros
                out = np.concatenate([out, np.zeros(n - m, dtype=self.dtype)])
            self.pos += n
            return out
        while len(self.buf) < n:
            line = self.f.readline()
            if not line:
                break
            toks = line.split()
            if toks:
                self.buf = np.concatenate([self.buf, np.array(toks, dtype=np.float64)])
        out = np.zeros(n)
        m = min(n, len(self.buf))
        out[:m] = self.buf[:m]
        self.buf = self.buf[m:]
        self.pos += n
        return out.astype(self.dtype).astype(np.float64)


@lru_cache(maxsize=None)
def _iso_cg(t1, t2, T12):
    """<1/2 t1/2, 1/2 t2/2 | T12 (t1+t2)/2>  for tz2 values t1, t2."""
    return cg(0.5, t1 / 2, 0.5, t2 / 2, T12, (t1 + t2) / 2)


@lru_cache(maxsize=None)
def _iso_cg3(T12, tz12, t3, T3x2):
    """<T12 tz12/2, 1/2 t3/2 | T3x2/2 (tz12+t3)/2>."""
    return cg(T12, tz12 / 2, 0.5, t3 / 2, T3x2 / 2, (tz12 + t3) / 2)


def iso_coeff(ta, tb, tc, T12, T3x2):
    """Isospin Clebsch-Gordan product coupling three nucleons with tz2 = ta,tb,tc to (T12, T3)."""
    if abs(ta + tb) > 2 * T12:
        return 0.0
    return _iso_cg(ta, tb, T12) * _iso_cg3(T12, ta + tb, tc, T3x2)


_CHUNK = 1 << 24   # elements per step of the scale/add loops (bounds the temporaries)


def _chunks(n):
    for start in range(0, n, _CHUNK):
        yield slice(start, min(start + _CHUNK, n))


class ThreeBodyNO2B:
    """NO2B three-body storage, 32-bit (``precision="single"``, imsrg++ mode no2b) or 16-bit
    (``precision="half"``, mode no2bhalf).  Without ``filename`` the storage starts at zero."""

    # imsrg++ rounds every product and sum on 16-bit storage back to 16 bits (half.hpp), so a weighted
    # sum of files loses about 3 digits per step.  pyimsrg instead promotes 16-bit storage to 32 bits on
    # the first scale or add; set this to True to reproduce imsrg++ bit for bit.
    round_half_arithmetic = False

    def __init__(self, ms, filename=None, file_emax=None, file_e2max=-1, file_e3max=None, file_lmax=None,
                 precision="single"):
        self.ms = ms
        self.filename = filename
        self.emax = ms.emax
        self.e2max = ms.e2max
        self.e3max = ms.e3max
        self.lmax = min(ms.emax, ms.lmax)
        self.dtype = np.float16 if precision == "half" else np.float32   # of the files; data may be promoted
        self.orbs = iso_orbits(self.emax, self.lmax)
        self.norb = len(self.orbs)
        self.nlj2idx = {(int(o[0]), int(o[1]), int(o[2])): i for i, o in enumerate(self.orbs)}
        self._build_channels()
        self.data = np.zeros(self.size, dtype=self.dtype)
        self._invalidate()
        if filename is not None:
            self.read_file(filename, file_emax, file_e2max, file_e3max, file_lmax)

    def _invalidate(self):
        """Forget everything computed from the matrix elements."""
        self._rho_key = None
        self._no2b_cache = {}
        self._mono = None

    # ------------------------------------------------------------------ arithmetic
    def copy(self):
        new = copy.copy(self)
        new.data = self.data.copy()
        new._invalidate()
        return new

    def erase(self):
        self.data[:] = 0
        self._invalidate()
        return self

    def _promote(self):
        if self.data.dtype == np.float16 and not self.round_half_arithmetic:
            self.data = self.data.astype(np.float32)

    def __imul__(self, x):
        """Scale with the rounding of imsrg++: float *= double for 32-bit storage, half *= float for 16-bit."""
        self._promote()
        d = self.data
        for s in _chunks(d.size):
            if d.dtype == np.float16:
                d[s] = (d[s].astype(np.float32) * np.float32(x)).astype(np.float16)
            else:
                d[s] = (d[s].astype(np.float64) * x).astype(np.float32)
        self._invalidate()
        return self

    def _add(self, other, sign):
        if not isinstance(other, ThreeBodyNO2B):
            return NotImplemented
        if (other.emax, other.e2max, other.e3max, other.lmax) != (self.emax, self.e2max, self.e3max, self.lmax):
            raise ValueError("Adding NO2B storages with different emax/e2max/e3max/lmax")
        self._promote()
        d, o = self.data, other.data
        for s in _chunks(d.size):
            # summed in double then rounded once: the correctly rounded 16/32-bit sum, as in imsrg++
            d[s] = (d[s].astype(np.float64) + sign * o[s].astype(np.float64)).astype(d.dtype)
        self._invalidate()
        return self

    def __iadd__(self, other):
        return self._add(other, 1)

    def __isub__(self, other):
        return self._add(other, -1)

    @classmethod
    def weighted_sum(cls, ms, terms, file_emax, file_e2max, file_e3max, file_lmax=None, precision="single"):
        """sum_i w_i V_i for terms = [(filename, w), ...], one file in memory at a time.

        Each file is scaled and then added, in the order given, like the Operator arithmetic of imsrg++.
        """
        total = cls(ms, precision=precision)
        for filename, w in terms:
            term = cls(ms, filename, file_emax, file_e2max, file_e3max, file_lmax, precision=precision)
            term *= w
            total += term
            del term
        return total

    # ------------------------------------------------------------------ channels
    def _build_channels(self):
        """Channel structure, shared by all storages of the same model space."""
        key = ("no2b_channels", self.emax, self.e2max, self.e3max, self.lmax)
        if key not in self.ms.cache:
            self.ms.cache[key] = self._make_channels()
        self.__dict__.update(self.ms.cache[key])

    def _make_channels(self):
        o = self.orbs
        N = self.norb
        n, l, j, e = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
        emax, e2max, e3max, lmax = self.emax, self.e2max, self.e3max, self.lmax
        J2max = min(2 * lmax + 1, e2max + 1)
        channels = []           # list of dict(J2,P2,J1,P1,T3, a,b,c,T (arrays), ndim, offset)
        chan_index = {}
        off = 0
        for J2 in range(J2max + 1):
            for P2 in (0, 1):
                for J1 in range(1, 2 * lmax + 2, 2):
                    for P1 in (0, 1):
                        for T3 in (1, 3):
                            A, B, C, T, PH = [], [], [], [], []
                            for ia in range(N):
                                if e[ia] > emax:
                                    continue
                                for ib in range(ia, N):
                                    if e[ib] > emax or e[ia] + e[ib] > e2max:
                                        continue
                                    if not (abs(j[ia] - j[ib]) <= 2 * J2 <= j[ia] + j[ib]):
                                        continue
                                    if (l[ia] + l[ib]) % 2 != P2:
                                        continue
                                    for ic in range(N):
                                        if j[ic] != J1 or l[ic] % 2 != P1 or e[ic] > emax:
                                            continue
                                        if e[ia] + e[ic] > e2max or e[ib] + e[ic] > e2max or e[ia] + e[ib] + e[ic] > e3max:
                                            continue
                                        for T2 in (0, 1):
                                            if not (abs(2 * T2 - 1) <= T3 <= 2 * T2 + 1):
                                                continue
                                            if (J2 + T2) % 2 == 0 and ia == ib:
                                                continue
                                            A.append(ia); B.append(ib); C.append(ic); T.append(T2)
                                            PH.append(1 - 2 * (((j[ia] + j[ib]) // 2 + J2 + T2) % 2))
                            if not A:
                                continue
                            ch = len(channels)
                            nd = len(A)
                            info = dict(J2=J2, P2=P2, J1=J1, P1=P1, T3=T3, a=np.array(A), b=np.array(B), c=np.array(C),
                                        T=np.array(T), ph=np.array(PH), ndim=nd, offset=off)
                            channels.append(info)
                            chan_index[(J2, P2, J1, P1, T3)] = ch
                            off += nd * (nd + 1) // 2
        nchan = len(channels)
        # dense channel lookup [J2, P2, J1idx, P1, T3idx]
        chan_tab = -np.ones((J2max + 1, 2, lmax + 1, 2, 2), dtype=np.int64)
        for (J2, P2, J1, P1, T3), ch in chan_index.items():
            chan_tab[J2, P2, (J1 - 1) // 2, P1, (T3 - 1) // 2] = ch
        log(f"NO2B storage: {nchan} channels, {off} elements ({off * np.dtype(self.dtype).itemsize / 1e9:.3f} GB)")
        return dict(channels=channels, chan_index=chan_index, size=off,
                    _chan_tab=chan_tab, _J2max=J2max,
                    _offsets=np.array([c["offset"] for c in channels] + [off], dtype=np.int64))

    # ------------------------------------------------------------------ reading
    def read_file(self, filename, file_emax, file_e2max, file_e3max, file_lmax=None):
        """Set the elements found in a NO2B file (ThreeBodyStorage_no2b::ReadFile); the others are kept.

        The file is read block by block (one block per i1, i2).  Orbit combinations outside the model
        space are skipped before their records are expanded, and the storage position of each element
        comes from dense lookup tables (``_state_table``).
        """
        if not os.path.exists(filename):
            raise IOError(f"No such file: {filename}")
        if file_e2max is None or file_e2max < 0:
            raise ValueError("file3e2max must be given for no2b files (it has no default in imsrg++ either)")
        self.filename = filename
        Emax, E2max, E3max = file_emax, file_e2max, file_e3max
        Lmax = file_emax if file_lmax is None else file_lmax
        fo = iso_orbits(Emax, Lmax)
        mode = "bin" if "stream.bin" in filename else ("gz" if filename.endswith(".gz") else "me3j")
        log(f"ThreeBodyNO2B::read {filename} (mode {mode}, {8 * np.dtype(self.dtype).itemsize}-bit)")
        reader = _ValueReader(filename, mode, self.dtype)
        nJ2 = self._state_table()[2]
        Ns = self.norb
        # file orbit -> storage orbit (-1 if outside the model space)
        remap = np.array([self.nlj2idx.get((int(o[0]), int(o[1]), int(o[2])), -1) for o in fo], dtype=np.int64)
        l, j = self.orbs[:, 1], self.orbs[:, 2]
        e = fo[:, 3]
        em, e2, e3 = self.emax, self.e2max, self.e3max
        tab = self._record_tables()
        # checks that can fail for the listed combinations, whose six orbits all have e <= emax
        check_pairs, check_triples = e2 < 2 * em, e3 < 3 * em
        check_remap = bool((remap[e <= em] < 0).any())
        counter = nstored = 0
        batch, nbatch = [], 0
        for i1, i2, I3, I4, I5, I6, Jmin, nJ, offset, nrec in _file_blocks(fo, Emax, E2max, E3max, em):
            v = reader.take(nrec)
            counter += nrec
            a, b = remap[i1], remap[i2]
            if a < 0 or b < 0:
                continue
            keep = nJ > 0
            if check_pairs:
                keep &= ((e[i1] + e[i2] <= e2) & (e[i1] + e[I3] <= e2) & (e[i2] + e[I3] <= e2)
                         & (e[I4] + e[I5] <= e2) & (e[I4] + e[I6] <= e2) & (e[I5] + e[I6] <= e2))
            if check_triples:
                keep &= (e[i1] + e[i2] + e[I3] <= e3) & (e[I4] + e[I5] + e[I6] <= e3)
            if check_remap:
                keep &= (remap[I3] >= 0) & (remap[I4] >= 0) & (remap[I5] >= 0) & (remap[I6] >= 0)
            if not keep.any():
                continue
            # per kept combination: the J- and isospin-independent parts of the lookup keys; only the
            # values up to the last kept record of the block are kept
            c, d, f, g = remap[I3[keep]], remap[I4[keep]], remap[I5[keep]], remap[I6[keep]]
            offset, cnt = offset[keep], 5 * nJ[keep]
            batch.append((((a * Ns + b) * Ns + c) * nJ2 * 4, ((d * Ns + f) * Ns + g) * nJ2 * 4,
                          ((((l[a] + l[b]) % 2) * tab["lmax1"] + (j[c] - 1) // 2) * 2 + l[c] % 2) * 2,
                          Jmin[keep], cnt, offset, v[:int((offset + cnt).max())]))
            nbatch += 5 * int(nJ[keep].sum())
            if nbatch > (1 << 23):
                nstored += self._store_records(batch, tab)
                batch, nbatch = [], 0
        if batch:
            nstored += self._store_records(batch, tab)
        self._invalidate()
        log(f"Done reading NO2B: {counter} elements read, {nstored} stored")

    def _record_tables(self):
        """Lookup tables of _store_records, as torch tensors (on the CPU)."""
        st_idx, st_ph, nJ2 = self._state_table()
        iso = np.array(ISO_COMBOS)
        T3 = torch.from_numpy((iso[:, 2] - 1) // 2)
        return dict(nJ2=nJ2, T3=T3, key_b=torch.from_numpy(iso[:, 0] * 2) + T3,
                    key_k=torch.from_numpy(iso[:, 1] * 2) + T3, lmax1=self._chan_tab.shape[2],
                    chan_stride=int(np.prod(self._chan_tab.shape[1:])), chan=torch.from_numpy(self._chan_tab.ravel()),
                    st_idx=torch.from_numpy(st_idx), st_ph=torch.from_numpy(st_ph.astype(np.float64)),
                    offsets=torch.from_numpy(self._offsets))

    def _store_records(self, batch, tab):
        """Store the records of a batch of file blocks; returns the number of elements stored.

        batch: per block (bra key base, ket key base, channel base, Jmin, records, offset in the block,
        block values) for its kept orbit combinations.  The element work runs in torch on all cores; the
        final scatter is sequential numpy, so for an element found twice the later one in file order is
        kept, as in imsrg++.
        """
        T = torch.from_numpy
        base = np.cumsum([0] + [len(blk[-1]) for blk in batch[:-1]])
        kb0, kk0, ch0, Jmin, cnt = (T(np.concatenate([blk[k] for blk in batch])) for k in range(5))
        offset = T(np.concatenate([blk[5] + b0 for blk, b0 in zip(batch, base)]))
        v = T(np.concatenate([blk[6] for blk in batch]))
        nJ2 = tab["nJ2"]
        # records: J, then the 5 isospin combinations
        comb = torch.repeat_interleave(torch.arange(len(cnt)), cnt)
        rec = torch.arange(len(comb)) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        vk = v[offset[comb] + rec].double()
        nz = vk.abs() > 1e-8
        comb, rec, vk = comb[nz], rec[nz], vk[nz]
        J = Jmin[comb] + rec // 5
        t = rec % 5
        Jc = J.clamp(max=nJ2 - 1)
        kb = kb0[comb] + Jc * 4 + tab["key_b"][t]
        kk = kk0[comb] + Jc * 4 + tab["key_k"][t]
        ch = tab["chan"][Jc * tab["chan_stride"] + ch0[comb] + tab["T3"][t]]
        ib, ik = tab["st_idx"][kb], tab["st_idx"][kk]
        good = (J < nJ2) & (ch >= 0) & (ib >= 0) & (ik >= 0)
        if not bool(good.all()):
            bad = ~good & (vk.abs() > 1e-6)
            if bool(bad.any()):
                log(f"Warning: {int(bad.sum())} NO2B elements could not be stored (should be zero)")
            ch, ib, ik, kb, kk, vk = ch[good], ib[good], ik[good], kb[good], kk[good], vk[good]
        hi, lo = torch.maximum(ib, ik).long(), torch.minimum(ib, ik).long()
        idx = tab["offsets"][ch] + hi * (hi + 1) // 2 + lo
        val = vk * (tab["st_ph"][kb] * tab["st_ph"][kk])
        self.data[idx.numpy()] = val.numpy().astype(self.data.dtype)
        return len(val)

    def _state_table(self):
        """Dense lookup of the states: index and phase of (a, b, c, J2, T12, T3) for both orderings of a, b.

        Entry ((((a N + b) N + c) nJ2 + J2) 2 + T12) 2 + (2T3-1)/2; -1 where there is no such state.
        Shared by the storages of the same model space.
        """
        key = ("no2b_states", self.emax, self.e2max, self.e3max, self.lmax)
        if key not in self.ms.cache:
            N, nJ2 = self.norb, self._J2max + 1
            idx = -np.ones(N * N * N * nJ2 * 4, dtype=np.int32)
            ph = np.zeros(N * N * N * nJ2 * 4, dtype=np.int8)
            for info in self.channels:
                st = np.arange(info["ndim"], dtype=np.int32)
                tail = (info["J2"] * 2 + info["T"]) * 2 + (info["T3"] - 1) // 2
                swapped = ((info["b"] * N + info["a"]) * N + info["c"]) * nJ2 * 4 + tail
                idx[swapped], ph[swapped] = st, info["ph"]
                direct = ((info["a"] * N + info["b"]) * N + info["c"]) * nJ2 * 4 + tail   # wins for a == b
                idx[direct], ph[direct] = st, 1
            self.ms.cache[key] = (idx, ph, nJ2)
        return self.ms.cache[key]

    # ------------------------------------------------------------------ dense channel matrices
    def channel_matrix(self, ich):
        """Dense symmetric matrix of a channel (stored as its packed lower triangle, row by row)."""
        info = self.channels[ich]
        nd = info["ndim"]
        packed = self.data[info["offset"]:info["offset"] + nd * (nd + 1) // 2]
        M = np.zeros((nd, nd))
        M[np.tri(nd, dtype=bool)] = packed      # row-major order of the lower triangle = storage order
        M += M.T
        M[np.diag_indices(nd)] *= 0.5
        return M

    def _elements(self, ich, s, sp):
        """Matrix elements M[s, s'] of a channel for (broadcastable) state index arrays, from the packed storage."""
        hi, lo = np.maximum(s, sp), np.minimum(s, sp)
        return self.data[self.channels[ich]["offset"] + hi * (hi + 1) // 2 + lo].astype(np.float64)

    def _expanded(self, ich):
        """Ordered-pair expansion of a channel: states (a,b,c,T) for both orderings with phases."""
        info = self.channels[ich]
        a, b, c, T, ph = info["a"], info["b"], info["c"], info["T"], info["ph"]
        nd = info["ndim"]
        off = a != b
        st = np.concatenate([np.arange(nd), np.arange(nd)[off]])
        A = np.concatenate([a, b[off]])
        B = np.concatenate([b, a[off]])
        C = np.concatenate([c, c[off]])
        TT = np.concatenate([T, T[off]])
        PH = np.concatenate([np.ones(nd), ph[off]])
        return st, A, B, C, TT, PH

    def _pn(self, iso, tz2):
        """pn orbit index in the model space of isospin orbit iso with tz2."""
        o = self.orbs[iso]
        return self.ms.get_orbit_index(int(o[0]), int(o[1]), int(o[2]), int(tz2))

    def _pn_table(self):
        if not hasattr(self, "_pntab"):
            tab = np.zeros((self.norb, 2), dtype=np.int64)
            for i in range(self.norb):
                tab[i, 0] = self._pn(i, -1)
                tab[i, 1] = self._pn(i, +1)
            self._pntab = tab
        return self._pntab

    def _iso_cg_table(self):
        """cg[ta, tb, tc, T12, T3] = iso_coeff for tz2 = -1, +1 (index 0, 1) and 2T3 = 1, 3 (index 0, 1)."""
        cg = np.zeros((2, 2, 2, 2, 2))
        for ta, tb, tc, T12, T3 in np.ndindex(2, 2, 2, 2, 2):
            cg[ta, tb, tc, T12, T3] = iso_coeff(2 * ta - 1, 2 * tb - 1, 2 * tc - 1, T12, 2 * T3 + 1)
        return cg

    def _density_layout(self):
        """The pn one-body channels kappa = (l, 2j, 2tz) of the model space and where their density blocks go.

        orbs[k]: model-space orbits of channel k (increasing n); ofs[k]: offset of the block rho_k (row major)
        in the vector of all blocks (length L); kappa[o, t] and rad[o, t]: channel and position in it of iso
        orbit o with tz2 = 2t - 1 (-1 if absent); lam[o]: index of the (l, 2j) of iso orbit o.
        """
        if not hasattr(self, "_dlay"):
            ms = self.ms
            orbs = [np.array(ms.one_body_channels[k], dtype=np.int64) for k in ms.obc_keys]
            sizes = np.array([len(o) ** 2 for o in orbs], dtype=np.int64)
            ofs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            pn = self._pn_table()
            kappa = -np.ones((self.norb, 2), dtype=np.int64)
            rad = -np.ones((self.norb, 2), dtype=np.int64)
            where = {int(o): (k, r) for k, ob in enumerate(orbs) for r, o in enumerate(ob)}
            for o in range(self.norb):
                for t in (0, 1):
                    if int(pn[o, t]) in where:
                        kappa[o, t], rad[o, t] = where[int(pn[o, t])]
            lj = self.orbs[:, 1] * 1000 + self.orbs[:, 2]
            lam = np.unique(lj, return_inverse=True)[1]
            self._dlay = dict(orbs=orbs, n=np.array([len(o) for o in orbs]), ofs=ofs, L=int(sizes.sum()),
                              kappa=kappa, rad=rad, lam=lam, nlam=int(lam.max()) + 1)
        return self._dlay

    def _density_vector(self, rho):
        lay = self._density_layout()
        return np.concatenate([rho[np.ix_(o, o)].ravel() for o in lay["orbs"]])

    def _packed_on_device(self, ich):
        """The packed lower triangle of a channel as a float64 tensor on the compute device."""
        info = self.channels[ich]
        nd = info["ndim"]
        packed = torch.from_numpy(self.data[info["offset"]:info["offset"] + nd * (nd + 1) // 2])
        return packed.to(config.device).to(config.DTYPE)

    def _matrix_on_device(self, ich):
        """Dense symmetric matrix of a channel on the compute device (as channel_matrix)."""
        nd = self.channels[ich]["ndim"]
        M = torch.zeros((nd, nd), dtype=config.DTYPE, device=config.device)
        M.masked_scatter_(torch.ones((nd, nd), dtype=torch.bool, device=config.device).tril(), self._packed_on_device(ich))
        M = M + M.T
        M.diagonal().mul_(0.5)
        return M

    def free_device_memory(self):
        """Drop the device copies made for Hartree-Fock (monopole, NO2B matrices); recomputed when needed."""
        self._invalidate()

    # ------------------------------------------------------------------ HF monopole
    def build_monopole(self):
        """Vmon3(a c i; b d j)/(2j_i+1) of HartreeFock::BuildMonopoleV3, as a dense L^2 x L matrix on the device.

        a~b, c~d and i~j are in the same pn one-body channels.  Row (a b, c d) and column (i j) index the
        entries of the density blocks, so that V3 = (rho (x) rho) @ mono (see monopole_contract).  Only the
        elements between states whose pair orbits have the same (l, j) contribute; they are taken from the
        packed storage, one channel at a time.
        """
        lay = self._density_layout()
        L = lay["L"]
        ti, dev = config.to_index, config.device
        ofs, nk, kappa, rad = ti(lay["ofs"]), ti(lay["n"]), ti(lay["kappa"]), ti(lay["rad"])
        cg = config.to_device(self._iso_cg_table())
        mono = torch.zeros(L * L * L, dtype=config.DTYPE, device=dev)
        for ich, info in enumerate(self.channels):
            st, A, B, C, TT, PH = self._expanded(ich)
            T3 = (info["T3"] - 1) // 2
            j2i = info["J1"] + 1.0
            # all pairs (r, r') of expanded states in the same class (l, j of A; l, j of B)
            cls = lay["lam"][A] * lay["nlam"] + lay["lam"][B]
            order = np.argsort(cls, kind="stable")
            cs = cls[order]
            starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            sizes = ti(np.diff(np.r_[starts, len(cs)]))
            msz = torch.repeat_interleave(sizes, sizes)
            r = torch.repeat_interleave(torch.arange(len(cs), device=dev), msz)
            rp = (torch.repeat_interleave(torch.repeat_interleave(ti(starts), sizes) - (torch.cumsum(msz, 0) - msz), msz)
                  + torch.arange(len(r), device=dev))
            order_t = ti(order)
            r, rp = order_t[r], order_t[rp]
            st_t, ph_t = ti(st), config.to_device(PH)
            hi, lo = torch.maximum(st_t[r], st_t[rp]), torch.minimum(st_t[r], st_t[rp])
            v = self._packed_on_device(ich)[hi * (hi + 1) // 2 + lo] * (ph_t[r] * ph_t[rp] / j2i)
            TT_t = ti(TT)
            T, Tp = TT_t[r], TT_t[rp]
            # row and column parts for each isospin projection; -1 where an orbit is not in the model space
            part = {}
            for name, X in (("a", A), ("c", B), ("i", C)):
                X = ti(X)
                for t in (0, 1):
                    k = kappa[X[r], t]
                    ok = (k >= 0) & (rad[X[r], t] >= 0) & (rad[X[rp], t] >= 0)
                    k = torch.where(ok, k, 0)
                    part[name, t] = torch.where(ok, ofs[k] + rad[X[r], t] * nk[k] + rad[X[rp], t], -1)
            for ta, tb, tc in np.ndindex(2, 2, 2):
                wt = cg[ta, tb, tc, :, T3][:, None] * cg[ta, tb, tc, :, T3][None, :]
                if not bool(wt.any()):
                    continue
                pa, pc, pi = part["a", ta], part["c", tb], part["i", tc]
                wv = v * wt[T, Tp]
                ok = (wv != 0) & (pa >= 0) & (pc >= 0) & (pi >= 0)
                mono.index_add_(0, ((pa * L + pc) * L + pi)[ok], wv[ok])
        self._mono = mono.view(L * L, L)
        log(f"Three-body monopole: {L} x {L} density entries, {mono.numel() * 8 / 1e9:.2f} GB on {dev}")

    def monopole_contract(self, rho):
        """V3_ij = sum_abcd rho_ab rho_cd Vmon3(a c i; b d j) (numpy rho and result)."""
        if self._mono is None:
            self.build_monopole()
        lay = self._density_layout()
        rv = config.to_device(self._density_vector(rho))
        v = (torch.outer(rv, rv).reshape(-1) @ self._mono).cpu().numpy()
        N = self.ms.norbits
        V = np.zeros((N, N))
        for o, n, off in zip(lay["orbs"], lay["n"], lay["ofs"]):
            V[np.ix_(o, o)] = v[off:off + n * n].reshape(n, n)
        return V

    # ------------------------------------------------------------------ NO2B two-body part
    def _compute_no2b(self, rho):
        """Fill the cache with V3NO for every two-body channel (pn basis, normalized, on the device).

        V3NO^J_(pq),(p'q') = sum_ab rho_ab V(p q a; p' q' b; J) / (2J+1), with |rho_ab| < 1e-8 skipped as in
        HartreeFock::GetNormalOrderedH.  For each (J, parity), W^(T3,tc)[(A B T12), (A' B' T45)] =
        sum_cc' rho^tc_cc' M[(A B c T12), (A' B' c' T45)] is accumulated over the NO2B channels, then
        projected on the pn two-body channels with the isospin Clebsch-Gordan coefficients.
        """
        ms = self.ms
        N = self.norb
        ti, dev = config.to_index, config.device
        pn = ti(self._pn_table())
        j = self.orbs[:, 2]
        cg = self._iso_cg_table()
        rho_t = config.to_device(np.where(np.abs(rho) < 1e-8, 0.0, rho))
        iso = np.array([self.nlj2idx.get((int(ms.n[x]), int(ms.l[x]), int(ms.j2[x])), -1) for x in range(ms.norbits)])
        groups = {}
        for ich, info in enumerate(self.channels):
            groups.setdefault((info["J2"], info["P2"]), []).append(ich)
        self._no2b_cache = {}
        for (J, P), chans in groups.items():
            keys = np.unique(np.concatenate([(self.channels[i]["a"] * N + self.channels[i]["b"]) * 2
                                             + self.channels[i]["T"] for i in chans]))
            W = {}
            for ich in chans:
                info = self.channels[ich]
                # W = sum over the c, c' of each pair block (A B T) x (A' B' T') of M * rho_cc'
                upl, pl = np.unique((info["a"] * N + info["b"]) * 2 + info["T"], return_inverse=True)
                perm = ti(np.argsort(pl, kind="stable"))
                ids = ti(np.sort(pl))
                M = self._matrix_on_device(ich).index_select(0, perm).index_select(1, perm)
                c = ti(info["c"])[perm]
                gl = ti(np.searchsorted(keys, upl))
                for t in (0, 1):
                    pc = pn[c, t]
                    rc = rho_t.index_select(0, pc).index_select(1, pc)
                    if not bool(rc.any()):
                        continue
                    rows = torch.zeros((len(upl), len(c)), dtype=config.DTYPE, device=dev).index_add_(0, ids, M * rc)
                    Wl = torch.zeros((len(upl), len(upl)), dtype=config.DTYPE, device=dev).index_add_(1, ids, rows)
                    key = ((info["T3"] - 1) // 2, t)
                    if key not in W:
                        W[key] = torch.zeros((len(keys), len(keys)), dtype=config.DTYPE, device=dev)
                    W[key].index_put_((gl[:, None], gl[None, :]), Wl, accumulate=True)
            for ch in ms.sorted_channels:
                tbc = ms.channels[ch]
                if tbc.J != J or tbc.parity != P:
                    continue
                p, q = tbc.p, tbc.q
                ip, iq = iso[p], iso[q]
                lo, hi = np.minimum(ip, iq), np.maximum(ip, iq)
                tp, tq = (ms.tz2[p] + 1) // 2, (ms.tz2[q] + 1) // 2
                pos, fac = {}, {}
                for T in (0, 1):
                    k = (lo * N + hi) * 2 + T
                    i = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
                    ok = (keys[i] == k) & (ip >= 0) & (iq >= 0)
                    swap = np.where(ip > iq, 1 - 2 * (((j[lo] + j[hi]) // 2 + J + T) % 2), 1)
                    pos[T], fac[T] = ti(np.where(ok, i, 0)), np.where(ok, swap, 0.0)
                V = torch.zeros((tbc.nkets, tbc.nkets), dtype=config.DTYPE, device=dev)
                for (T3, t), Wm in W.items():
                    for T12 in (0, 1):
                        cb = cg[tp, tq, t, T12, T3] * fac[T12]
                        if not cb.any():
                            continue
                        for T45 in (0, 1):
                            ck = cg[tp, tq, t, T45, T3] * fac[T45]
                            if ck.any():
                                V += (torch.outer(config.to_device(cb), config.to_device(ck))
                                      * Wm.index_select(0, pos[T12]).index_select(1, pos[T45]))
                norm = config.to_device(np.where(p == q, math.sqrt(2.0), 1.0))
                self._no2b_cache[ch] = V / (2 * J + 1) / (norm[:, None] * norm[None, :])

    def no2b_channel(self, tbc, rho):
        key = (rho.shape, float(np.sum(rho)), float(np.sum(rho * np.arange(rho.size).reshape(rho.shape))))
        if key != self._rho_key:
            self._compute_no2b(rho)
            self._rho_key = key
        if tbc.index in self._no2b_cache:
            return self._no2b_cache[tbc.index]
        return torch.zeros((tbc.nkets, tbc.nkets), dtype=config.DTYPE, device=config.device)
