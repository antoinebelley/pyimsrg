"""Reader for Darmstadt-format two-body matrix elements (.me2j, .me2j.gz, .me2j.bin).

Port of ReadWrite::ReadBareTBME_Darmstadt_from_stream.  The file loop order is

    for nlj1: for nlj2<=nlj1 (e1+e2<=E2max): for nlj3<=nlj1:
      for nlj4<= (nlj3==nlj1 ? nlj2 : nlj3) (e3+e4<=E2max): [skip odd l-sum]:
        for J: (T=0), (T=1,Tz=+1 nn), (T=1,Tz=0 pn), (T=1,Tz=-1 pp)

Orbits are isospin-free (n,l,j); proton index a, neutron index a+1.  Values are
unnormalized.  The enumeration is done with numpy (no per-element Python loop).
"""
import gzip
import math

import numpy as np

from .. import config

HEADERSIZE = 255


def _load_floats(filename, n_needed):
    """Read the first n_needed values (only the prefix needed for the model space is read)."""
    if filename.endswith(".bin"):
        return np.fromfile(filename, dtype=np.float32, count=n_needed, offset=HEADERSIZE)
    opener = gzip.open if filename.endswith(".gz") else open
    out = np.empty(n_needed, dtype=np.float32)
    got = 0
    with opener(filename, "rt") as f:
        f.readline()
        rest = ""
        while got < n_needed:
            chunk = f.read(1 << 22)
            if not chunk:
                toks = rest.split()
                rest = ""
            else:
                chunk = rest + chunk
                cut = max(chunk.rfind(" "), chunk.rfind("\n"))
                if cut < 0:
                    rest = chunk
                    continue
                toks = chunk[:cut].split()
                rest = chunk[cut:]
            m = min(len(toks), n_needed - got)
            if m:
                out[got:got + m] = np.array(toks[:m], dtype=np.float32)
                got += m
            if not chunk:
                break
    return out[:got]


def file_orbits(emax_file, lmax_file, emax_ms):
    """(n, l, j2, e) of the isospin-free orbits read from file (up to the model space emax)."""
    orbs = []
    for e in range(min(emax_file, emax_ms) + 1):
        for l in range(e % 2, min(e, lmax_file) + 1, 2):
            n = (e - l) // 2
            for j2 in range(abs(2 * l - 1), 2 * l + 2, 2):
                orbs.append((n, l, j2, e))
    return np.array(orbs, dtype=np.int64).reshape(-1, 4)


def enumerate_me2j(orbs, E2max):
    """All (nlj1..4, J) records in file order, as arrays."""
    nlj = len(orbs)
    e, l, j2 = orbs[:, 3], orbs[:, 1], orbs[:, 2]
    i1, i2 = np.tril_indices(nlj)                       # i2 <= i1, lexicographic in (i1, i2)
    ok12 = e[i1] + e[i2] <= E2max
    i1, i2 = i1[ok12], i2[ok12]
    rec = []
    # Build ket pairs (i3,i4) with i4 <= i3, e3+e4<=E2max, in lexicographic order
    k3, k4 = np.tril_indices(nlj)
    ok34 = e[k3] + e[k4] <= E2max
    k3, k4 = k3[ok34], k4[ok34]
    # For each bra (i1,i2) the allowed kets are (i3<=i1, i4<= (i3==i1 ? i2 : i3)).
    # Kets are ordered lexicographically so the allowed set is a prefix of (k3,k4):
    # all kets with k3 < i1 plus those with k3 == i1 and k4 <= i2.
    key34 = k3 * nlj + k4
    n_prefix = np.searchsorted(key34, i1 * nlj + i2, side="right")
    counts = n_prefix
    B1 = np.repeat(i1, counts)
    B2 = np.repeat(i2, counts)
    starts = np.zeros(len(counts), dtype=np.int64)
    pos = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    K3 = k3[pos]
    K4 = k4[pos]
    par_ok = (l[B1] + l[B2] + l[K3] + l[K4]) % 2 == 0
    B1, B2, K3, K4 = B1[par_ok], B2[par_ok], K3[par_ok], K4[par_ok]
    Jmin = np.maximum(np.abs(j2[B1] - j2[B2]), np.abs(j2[K3] - j2[K4])) // 2
    Jmax = np.minimum(j2[B1] + j2[B2], j2[K3] + j2[K4]) // 2
    nJ = np.maximum(Jmax - Jmin + 1, 0)
    R1, R2, R3, R4 = (np.repeat(x, nJ) for x in (B1, B2, K3, K4))
    J = np.repeat(Jmin, nJ) + (np.arange(nJ.sum()) - np.repeat(np.cumsum(nJ) - nJ, nJ))
    return R1, R2, R3, R4, J


def read_me2j(filename, H, file_emax, file_e2max=-1, file_lmax=-1):
    """Fill the two-body part of the (scalar, hermitian) operator H from a me2j file."""
    ms = H.ms
    emax = file_emax if file_emax >= 0 else ms.emax
    lmax = file_lmax if file_lmax > 0 else emax
    E2max = file_e2max if file_e2max > 0 else 2 * emax
    orbs = file_orbits(emax, lmax, ms.emax)
    # map isospin-free orbit -> proton orbit index in the model space
    remap = np.array([ms.get_orbit_index(int(n), int(l), int(j2), -1) if ms.get_orbit_index(int(n), int(l), int(j2), -1) is not None else 10**9
                      for n, l, j2, e in orbs], dtype=np.int64)
    R1, R2, R3, R4, J = enumerate_me2j(orbs, E2max)
    nrec = len(J)
    vals = _load_floats(filename, 4 * nrec)
    if len(vals) < 4 * nrec:
        raise IOError(f"{filename}: expected at least {4 * nrec} values, found {len(vals)}")
    vals = vals[:4 * nrec].reshape(nrec, 4).astype(np.float64)
    config.log(f"Read {4 * nrec} matrix elements from {filename}")
    a, b, c, d = remap[R1], remap[R2], remap[R3], remap[R4]
    keep = (a < ms.norbits) & (b < ms.norbits) & (c < ms.norbits) & (d < ms.norbits)
    a, b, c, d, J, vals = a[keep], b[keep], c[keep], d[keep], J[keep], vals[keep]
    t00, tnn, t10, tpp = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
    norm = np.where(a == b, 1 / math.sqrt(2), 1.0) * np.where(c == d, 1 / math.sqrt(2), 1.0)
    isodd = (J % 2) == 1
    sel1 = (norm > 0.9) | ~isodd
    sel0 = (norm > 0.9) | isodd

    data = np.zeros(H.layout.size)
    entries = _Accumulator(H.layout, data, H.herm)
    # pp: tz=-1 for all four (proton labels), nn: +1 on each label
    m = sel1
    entries.set(J[m], a[m], b[m], c[m], d[m], (tpp * norm)[m])
    entries.set(J[m], a[m] + 1, b[m] + 1, c[m] + 1, d[m] + 1, (tnn * norm)[m])
    _set_pn_from_iso(entries, J[m], 1, a[m], b[m], c[m], d[m], (t10 * norm)[m])
    m = sel0
    _set_pn_from_iso(entries, J[m], 0, a[m], b[m], c[m], d[m], (t00 * norm)[m])
    entries.flush()
    H.two.data = config.to_device(data)
    return H


def _set_pn_from_iso(entries, J, T, a, b, c, d, tbme):
    """TwoBodyME::Set_pn_TBME_from_iso (vectorized). a,b,c,d are proton labels."""
    iso_phase = 2 * T - 1
    t = 0.5 * tbme * np.where(a == b, math.sqrt(2), 1.0) * np.where(c == d, math.sqrt(2), 1.0)
    entries.add(J, a, b + 1, c, d + 1, t)
    m = c != d
    entries.add(J[m], a[m], b[m] + 1, c[m] + 1, d[m], t[m] * iso_phase)
    m = (a != b) & (c != d)
    entries.add(J[m], a[m] + 1, b[m], c[m] + 1, d[m], t[m])
    m = (a != b) & ((a != c) | (b != d))
    entries.add(J[m], a[m] + 1, b[m], c[m], d[m] + 1, t[m] * iso_phase)


class _Accumulator:
    """Emulates SetTBME / AddToTBME (with hermitian mirroring) for vectors of elements."""

    def __init__(self, layout, data, herm):
        from ..kernels import block_id_table
        self.layout = layout
        self.ms = layout.ms
        self.data = data
        self.herm = herm
        self.bid, self.offsets, self.ncols = block_id_table(layout)

    def _locate(self, J, a, b, c, d):
        ms = self.ms
        lb = ms.ket_local[J, a, b]
        lk = ms.ket_local[J, c, d]
        valid = (lb >= 0) & (lk >= 0)
        chb = ms.pair_channel(J, a, b)
        chk = ms.pair_channel(J, c, d)
        ph = ms.pair_phase(J, a, b) * ms.pair_phase(J, c, d)
        ib = self.bid[chb, chk]
        valid &= ib >= 0
        return lb, lk, ib, ph, valid

    def set(self, J, a, b, c, d, v):
        self._write(J, a, b, c, d, v, add=False)

    def add(self, J, a, b, c, d, v):
        self._write(J, a, b, c, d, v, add=True)

    def _write(self, J, a, b, c, d, v, add):
        lb, lk, ib, ph, valid = self._locate(J, a, b, c, d)
        lb, lk, ib, ph, v = lb[valid], lk[valid], ib[valid], ph[valid], v[valid]
        off = self.offsets[ib]
        nc = self.ncols[ib]
        f1 = off + lb * nc + lk
        f2 = off + lk * nc + lb
        val = ph * v
        if add:
            np.add.at(self.data, f1, val)
            mirror = lb != lk
            np.add.at(self.data, f2[mirror], self.herm * val[mirror])
        else:
            self.data[f1] = val
            self.data[f2] = self.herm * val

    def flush(self):
        pass
