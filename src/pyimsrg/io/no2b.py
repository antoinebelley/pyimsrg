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


def _file_iterator(orbs, Emax, E2max, E3max, emax_ms):
    """Yield, in file order, arrays (i1..i6, J, T12, T45, T3) for blocks of the file (chunked over i1, i2)."""
    N = len(orbs)
    n, l, j, e = orbs[:, 0], orbs[:, 1], orbs[:, 2], orbs[:, 3]
    partners = [np.nonzero((j == j[i3]) & (l == l[i3]))[0] for i3 in range(N)]
    for i1 in range(N):
        if e[i1] > emax_ms or e[i1] > Emax:
            continue
        # (i4, i5) pairs with i4 <= i1, i5 <= i4, lexicographic
        i4s, i5s = np.tril_indices(i1 + 1)
        ok = (e[i4s] <= Emax) & (e[i5s] <= Emax) & (e[i4s] + e[i5s] <= E2max)
        i4s, i5s = i4s[ok], i5s[ok]
        for i2 in range(i1 + 1):
            if e[i2] > Emax or e[i1] + e[i2] > E2max:
                continue
            blocks = []
            for i3 in range(N):
                if (e[i3] > Emax or e[i2] + e[i3] > E2max or e[i1] + e[i3] > E2max
                        or e[i1] + e[i2] + e[i3] > E3max):
                    continue
                p6 = partners[i3]
                p6 = p6[e[p6] <= Emax]
                if len(p6) == 0 or len(i4s) == 0:
                    continue
                I4 = np.repeat(i4s, len(p6))
                I5 = np.repeat(i5s, len(p6))
                I6 = np.tile(p6, len(i4s))
                ok = ((e[I4] + e[I6] <= E2max) & (e[I5] + e[I6] <= E2max) & (e[I4] + e[I5] + e[I6] <= E3max)
                      & ((l[i1] + l[i2] + l[i3]) % 2 == (l[I4] + l[I5] + l[I6]) % 2))
                if not ok.any():
                    continue
                I4, I5, I6 = I4[ok], I5[ok], I6[ok]
                blocks.append((np.full(len(I4), i3), I4, I5, I6))
            if not blocks:
                continue
            I3 = np.concatenate([b[0] for b in blocks])
            I4 = np.concatenate([b[1] for b in blocks])
            I5 = np.concatenate([b[2] for b in blocks])
            I6 = np.concatenate([b[3] for b in blocks])
            Jmin = np.maximum(np.abs(j[i1] - j[i2]), np.abs(j[I4] - j[I5])) // 2
            Jmax = np.minimum(j[i1] + j[i2], j[I4] + j[I5]) // 2
            nJ = np.maximum(Jmax - Jmin + 1, 0)
            sel = nJ > 0
            I3, I4, I5, I6, Jmin, nJ = I3[sel], I4[sel], I5[sel], I6[sel], Jmin[sel], nJ[sel]
            if len(I3) == 0:
                continue
            rep = nJ * 5
            R3, R4, R5, R6 = (np.repeat(x, rep) for x in (I3, I4, I5, I6))
            pos = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep)
            J = np.repeat(Jmin, rep) + pos // 5
            iso = pos % 5
            yield i1, i2, R3, R4, R5, R6, J, iso


def count_me(orbs, Emax, E2max, E3max, emax_ms):
    """Number of elements to read (ThreeBodyStorage_no2b::CountME)."""
    N = len(orbs)
    l, j, e = orbs[:, 1], orbs[:, 2], orbs[:, 3]
    partners = [np.nonzero((j == j[i3]) & (l == l[i3]))[0] for i3 in range(N)]
    total = 0
    for i1 in range(N):
        if e[i1] > emax_ms or e[i1] > Emax:
            continue
        i4s, i5s = np.tril_indices(i1 + 1)
        ok = (e[i4s] <= Emax) & (e[i5s] <= Emax) & (e[i4s] + e[i5s] <= E2max)
        i4s, i5s = i4s[ok], i5s[ok]
        e45, l45 = e[i4s] + e[i5s], l[i4s] + l[i5s]
        for i2 in range(i1 + 1):
            if e[i2] > Emax or e[i1] + e[i2] > E2max:
                continue
            nJ45 = (np.minimum(j[i1] + j[i2], j[i4s] + j[i5s])
                    - np.maximum(abs(j[i1] - j[i2]), np.abs(j[i4s] - j[i5s]))) // 2 + 1
            nJ45 = np.maximum(nJ45, 0)
            for i3 in range(N):
                if (e[i3] > Emax or e[i2] + e[i3] > E2max or e[i1] + e[i3] > E2max
                        or e[i1] + e[i2] + e[i3] > E3max):
                    continue
                p6 = partners[i3]
                p6 = p6[e[p6] <= Emax]
                if len(p6) == 0:
                    continue
                e6 = e[p6][None, :]
                ok = ((e[i4s][:, None] + e6 <= E2max) & (e[i5s][:, None] + e6 <= E2max) & (e45[:, None] + e6 <= E3max)
                      & (((l[i1] + l[i2] + l[i3]) % 2) == ((l45[:, None] + l[p6][None, :]) % 2)))
                total += int(np.sum(nJ45[:, None] * ok)) * 5
    return total


class _ValueReader:
    """Sequential access to the matrix elements of a NO2B file."""

    def __init__(self, filename, mode, dtype, n_total):
        self.mode = mode
        self.dtype = dtype
        self.pos = 0
        self.n_total = n_total
        if mode == "bin":
            nfile = os.path.getsize(filename) // np.dtype(dtype).itemsize
            self.n_total = min(n_total, nfile)
            self.mm = np.memmap(filename, dtype=dtype, mode="r", shape=(nfile,))
        else:
            opener = gzip.open if mode == "gz" else open
            self.f = opener(filename, "rt")
            self.f.readline()
            self.buf = np.zeros(0)

    def take(self, n):
        if self.mode == "bin":
            out = np.zeros(n)
            m = max(0, min(n, self.n_total - self.pos))
            out[:m] = self.mm[self.pos:self.pos + m]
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
        keys, idxs, phs = [], [], []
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
                            st = np.arange(nd)
                            # lookup keys for both orderings (a,b) and (b,a)
                            for (x, y, phase) in ((info["a"], info["b"], np.ones(nd, dtype=np.int64)), (info["b"], info["a"], info["ph"])):
                                k = ((((ch * N + x) * N + y) * N + info["c"]) * 2 + info["T"])
                                keys.append(k); idxs.append(st); phs.append(phase)
                            off += nd * (nd + 1) // 2
        keys = np.concatenate(keys)
        idxs = np.concatenate(idxs)
        phs = np.concatenate(phs)
        order = np.argsort(keys, kind="stable")
        keys, idxs, phs = keys[order], idxs[order], phs[order]
        # (a,a) appears twice with the same key: keep unique
        uniq = np.concatenate([[True], keys[1:] != keys[:-1]])
        nchan = len(channels)
        # dense channel lookup [J2, P2, J1idx, P1, T3idx]
        chan_tab = -np.ones((J2max + 1, 2, lmax + 1, 2, 2), dtype=np.int64)
        for (J2, P2, J1, P1, T3), ch in chan_index.items():
            chan_tab[J2, P2, (J1 - 1) // 2, P1, (T3 - 1) // 2] = ch
        log(f"NO2B storage: {nchan} channels, {off} elements ({off * np.dtype(self.dtype).itemsize / 1e9:.3f} GB)")
        return dict(channels=channels, chan_index=chan_index, size=off,
                    _keys=keys[uniq], _idx=idxs[uniq], _ph=phs[uniq], _chan_tab=chan_tab, _J2max=J2max,
                    _offsets=np.array([c["offset"] for c in channels] + [off], dtype=np.int64))

    def _state_lookup(self, ch, a, b, c, T):
        """Vectorized (state index, phase, found) for states (a,b,c,T) in channels ch."""
        N = self.norb
        k = ((((ch * N + a) * N + b) * N + c) * 2 + T)
        pos = np.searchsorted(self._keys, k)
        pos = np.minimum(pos, len(self._keys) - 1)
        found = (self._keys[pos] == k) & (ch >= 0)
        return np.where(found, self._idx[pos], 0), np.where(found, self._ph[pos], 0), found

    def _channel_of(self, J2, a, b, c, T3):
        l, j = self.orbs[:, 1], self.orbs[:, 2]
        J2c = np.minimum(J2, self._J2max)
        ch = self._chan_tab[J2c, (l[a] + l[b]) % 2, (j[c] - 1) // 2, l[c] % 2, (T3 - 1) // 2]
        return np.where(J2 <= self._J2max, ch, -1)

    # ------------------------------------------------------------------ reading
    def read_file(self, filename, file_emax, file_e2max, file_e3max, file_lmax=None):
        """Set the elements found in a NO2B file (ThreeBodyStorage_no2b::ReadFile); the others are kept."""
        if not os.path.exists(filename):
            raise IOError(f"No such file: {filename}")
        if file_e2max is None or file_e2max < 0:
            raise ValueError("file3e2max must be given for no2b files (it has no default in imsrg++ either)")
        self.filename = filename
        Emax, E2max, E3max = file_emax, file_e2max, file_e3max
        Lmax = file_emax if file_lmax is None else file_lmax
        file_orbs = iso_orbits(Emax, Lmax)
        n_to_read = count_me(file_orbs, Emax, E2max, E3max, self.emax)
        mode = "bin" if "stream.bin" in filename else ("gz" if filename.endswith(".gz") else "me3j")
        log(f"ThreeBodyNO2B::read {filename} (mode {mode}, {8 * np.dtype(self.dtype).itemsize}-bit), reading {n_to_read} elements")
        reader = _ValueReader(filename, mode, self.dtype, n_to_read)
        # map file orbits to storage orbits
        fo = file_orbs
        remap = np.array([self.nlj2idx.get((int(o[0]), int(o[1]), int(o[2])), -1) for o in fo], dtype=np.int64)
        e = fo[:, 3]
        counter = 0
        nstored = 0
        for (i1, i2, I3, I4, I5, I6, J, iso) in _file_iterator(fo, Emax, E2max, E3max, self.emax):
            nrec = len(J)
            v = reader.take(nrec)
            counter += nrec
            em, e2, e3 = self.emax, self.e2max, self.e3max
            ok = ((e[i1] <= em) & (e[i2] <= em) & (e[I3] <= em) & (e[I4] <= em) & (e[I5] <= em) & (e[I6] <= em)
                  & (e[i1] + e[i2] <= e2) & (e[i1] + e[I3] <= e2) & (e[i2] + e[I3] <= e2)
                  & (e[I4] + e[I5] <= e2) & (e[I4] + e[I6] <= e2) & (e[I5] + e[I6] <= e2)
                  & (e[i1] + e[i2] + e[I3] <= e3) & (e[I4] + e[I5] + e[I6] <= e3) & (np.abs(v) > 1e-8))
            if not ok.any():
                continue
            a = np.full(ok.sum(), remap[i1]); b = np.full(ok.sum(), remap[i2])
            c, d, ee, f = remap[I3[ok]], remap[I4[ok]], remap[I5[ok]], remap[I6[ok]]
            Jk, isok, vk = J[ok], iso[ok], v[ok]
            T12 = np.array([x[0] for x in ISO_COMBOS])[isok]
            T45 = np.array([x[1] for x in ISO_COMBOS])[isok]
            T3 = np.array([x[2] for x in ISO_COMBOS])[isok]
            ch = self._channel_of(Jk, a, b, c, T3)
            ib, pb, fb = self._state_lookup(ch, a, b, c, T12)
            ik, pk, fk = self._state_lookup(ch, d, ee, f, T45)
            good = fb & fk
            if not good.all():
                bad = ~good & (np.abs(vk) > 1e-6)
                if bad.any():
                    log(f"Warning: {bad.sum()} NO2B elements could not be stored (should be zero)")
            ch, ib, ik, pb, pk, vk = ch[good], ib[good], ik[good], pb[good], pk[good], vk[good]
            hi = np.maximum(ib, ik) + 1
            lo = np.minimum(ib, ik) + 1
            idx = self._offsets[ch] + hi * (hi - 1) // 2 + lo - 1
            self.data[idx] = (vk * pb * pk).astype(self.data.dtype)
            nstored += len(idx)
        self._invalidate()
        log(f"Done reading NO2B: {counter} elements read, {nstored} stored")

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

    # ------------------------------------------------------------------ HF monopole
    def build_monopole(self):
        """Vmon3(a c i; b d j)/(2j_i+1) of HartreeFock::BuildMonopoleV3, as a dense L^2 x L matrix.

        a~b, c~d and i~j are in the same pn one-body channels.  Row (a b, c d) and column (i j) index the
        entries of the density blocks, so that V3 = (rho (x) rho) @ mono (see monopole_contract).  Only the
        elements between states whose pair orbits have the same (l, j) contribute; they are read from the
        packed storage, one channel at a time.
        """
        lay = self._density_layout()
        L, ofs, nk, kappa, rad, lam = lay["L"], lay["ofs"], lay["n"], lay["kappa"], lay["rad"], lay["lam"]
        cg = self._iso_cg_table()
        mono = np.zeros((L * L, L))
        flat_mono = mono.reshape(-1)
        for ich, info in enumerate(self.channels):
            st, A, B, C, TT, PH = self._expanded(ich)
            T3 = (info["T3"] - 1) // 2
            j2i = info["J1"] + 1.0
            # all pairs (r, r') of expanded states in the same class (l, j of A; l, j of B)
            cls = lam[A] * lay["nlam"] + lam[B]
            order = np.argsort(cls, kind="stable")
            cs = cls[order]
            starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            sizes = np.diff(np.r_[starts, len(cs)])
            msz = np.repeat(sizes, sizes)
            r = np.repeat(np.arange(len(cs)), msz)
            rp = np.repeat(np.repeat(starts, sizes) - (np.cumsum(msz) - msz), msz) + np.arange(len(r))
            r, rp = order[r], order[rp]
            v = self._elements(ich, st[r], st[rp]) * (PH[r] * PH[rp] / j2i)
            T, Tp = TT[r], TT[rp]
            # row and column parts for each isospin projection; -1 where an orbit is not in the model space
            part = {}
            for name, X in (("a", A), ("c", B), ("i", C)):
                for t in (0, 1):
                    k = kappa[X[r], t]
                    ok = (k >= 0) & (rad[X[r], t] >= 0) & (rad[X[rp], t] >= 0)
                    k = np.where(ok, k, 0)
                    part[name, t] = (np.where(ok, ofs[k] + rad[X[r], t] * nk[k] + rad[X[rp], t], -1))
            for ta, tb, tc in np.ndindex(2, 2, 2):
                wt = cg[ta, tb, tc, :, T3][:, None] * cg[ta, tb, tc, :, T3][None, :]
                if not wt.any():
                    continue
                pa, pc, pi = part["a", ta], part["c", tb], part["i", tc]
                wv = v * wt[T, Tp]
                ok = (wv != 0) & (pa >= 0) & (pc >= 0) & (pi >= 0)
                np.add.at(flat_mono, ((pa[ok] * L + pc[ok]) * L + pi[ok]), wv[ok])
        self._mono = mono
        log(f"Three-body monopole: {L} x {L} density entries, {mono.nbytes / 1e9:.2f} GB")

    def monopole_contract(self, rho):
        """V3_ij = sum_abcd rho_ab rho_cd Vmon3(a c i; b d j)."""
        if self._mono is None:
            self.build_monopole()
        lay = self._density_layout()
        rv = self._density_vector(rho)
        v = np.outer(rv, rv).ravel() @ self._mono
        N = self.ms.norbits
        V = np.zeros((N, N))
        for o, n, off in zip(lay["orbs"], lay["n"], lay["ofs"]):
            V[np.ix_(o, o)] = v[off:off + n * n].reshape(n, n)
        return V

    # ------------------------------------------------------------------ NO2B two-body part
    def _compute_no2b(self, rho):
        """Fill the cache with V3NO for every two-body channel (pn basis, normalized).

        V3NO^J_(pq),(p'q') = sum_ab rho_ab V(p q a; p' q' b; J) / (2J+1), with |rho_ab| < 1e-8 skipped as in
        HartreeFock::GetNormalOrderedH.  For each (J, parity), W^(T3,tc)[(A B T12), (A' B' T45)] =
        sum_cc' rho^tc_cc' M[(A B c T12), (A' B' c' T45)] is accumulated over the NO2B channels, then
        projected on the pn two-body channels with the isospin Clebsch-Gordan coefficients.
        """
        ms = self.ms
        N = self.norb
        pn = self._pn_table()
        j = self.orbs[:, 2]
        cg = self._iso_cg_table()
        rho = np.where(np.abs(rho) < 1e-8, 0.0, rho)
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
                # states sorted by pair (A B T): W = sum over the c, c' of each block of (M * rho_cc')
                upl, pl = np.unique((info["a"] * N + info["b"]) * 2 + info["T"], return_inverse=True)
                perm = np.argsort(pl, kind="stable")
                starts = np.flatnonzero(np.r_[True, np.diff(pl[perm]) != 0])
                M = self.channel_matrix(ich)[np.ix_(perm, perm)]
                c = info["c"][perm]
                gl = np.searchsorted(keys, upl)
                for t in (0, 1):
                    rc = rho[np.ix_(pn[c, t], pn[c, t])]
                    if not rc.any():
                        continue
                    Wl = np.add.reduceat(np.add.reduceat(M * rc, starts, axis=0), starts, axis=1)
                    key = ((info["T3"] - 1) // 2, t)
                    if key not in W:
                        W[key] = np.zeros((len(keys), len(keys)))
                    W[key][np.ix_(gl, gl)] += Wl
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
                    pos[T], fac[T] = np.where(ok, i, 0), np.where(ok, swap, 0.0)
                V = np.zeros((tbc.nkets, tbc.nkets))
                for (T3, t), Wm in W.items():
                    for T12 in (0, 1):
                        cb = cg[tp, tq, t, T12, T3] * fac[T12]
                        if not cb.any():
                            continue
                        for T45 in (0, 1):
                            ck = cg[tp, tq, t, T45, T3] * fac[T45]
                            if ck.any():
                                V += np.outer(cb, ck) * Wm[np.ix_(pos[T12], pos[T45])]
                V /= (2 * J + 1)
                norm = np.where(p == q, math.sqrt(2.0), 1.0)
                V /= norm[:, None] * norm[None, :]
                self._no2b_cache[ch] = V

    def no2b_channel(self, tbc, rho):
        key = (rho.shape, float(np.sum(rho)), float(np.sum(rho * np.arange(rho.size).reshape(rho.shape))))
        if key != self._rho_key:
            self._compute_no2b(rho)
            self._rho_key = key
        return self._no2b_cache.get(tbc.index, np.zeros((tbc.nkets, tbc.nkets)))
