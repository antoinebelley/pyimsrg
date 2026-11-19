"""Reader for Takayuki Miyagi's (NuHamil) operator files, port of ReadWrite::ReadOperator2b_Miyagi.

File layout (gzipped text): a comment line, a header line ``J P Tz emax e2max ...``,
the zero-body part, then

    one-body:  for nlj1, nlj2 (all, parity and Triangle(j1,j2,J) allowed): pp nn np pn
    two-body:  for nlj1: for nlj2<=nlj1 (e1+e2<=e2max): for nlj3: for nlj4<=nlj3 (e3+e4<=e2max)
               [parity]: for Jij: for Jkl [Triangle(Jij,Jkl,J)]:
               pppp pppn ppnp ppnn pnpn pnnp pnnn npnp npnn nnnn

Values are single precision, rounded once from the decimal text as ``>> float`` (strtof) does.
The two-body loop stops (as in imsrg++) at the first nlj1 beyond the model-space emax, so only
that prefix of the file is read, chunk by chunk.
Subnormal floats (|x| < 1.2e-38, present in some NuHamil files) are read as numbers, as
libstdc++ does; an imsrg++ built against libc++ (clang/macOS) stops parsing at the first one
and silently keeps the previous values for the rest of the file.
"""
import gzip
import re
import warnings
from fractions import Fraction

import numpy as np

from .. import config
from ..kernels import block_id_table
from ..operator import Operator

CHUNK_CHARS = 1 << 22
# order in which ReadOperator2b_Miyagi calls SetTBME_J: (column in the record, isospin of a, b, c, d)
SET_ORDER = [(0, (0, 0, 0, 0)), (9, (1, 1, 1, 1)), (4, (0, 1, 0, 1)), (5, (0, 1, 1, 0)), (7, (1, 0, 1, 0)),
             (1, (0, 0, 0, 1)), (2, (0, 0, 1, 0)), (6, (0, 1, 1, 1)), (8, (1, 0, 1, 1)), (3, (0, 0, 1, 1))]


class _FloatStream:
    """Whitespace-separated single-precision numbers from a text stream, parsed on demand."""

    def __init__(self, f, rest=""):
        self.f = f
        self.rest = rest
        self.buf = np.empty(0, dtype=np.float32)
        self.pos = 0
        self.eof = False

    def _fill(self):
        chunk = self.f.read(CHUNK_CHARS)
        text = self.rest + chunk
        self.eof = not chunk
        cut = len(text) if self.eof else max(text.rfind(" "), text.rfind("\n"), 0)
        body, self.rest = text[:cut], text[cut:]
        self.pos = 0
        if not body.strip():  # np.fromstring returns [-1.] for whitespace-only input
            self.buf = np.empty(0, dtype=np.float32)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)  # numpy's signal for an unparsable token
            warnings.simplefilter("ignore", RuntimeWarning)  # |x| > FLT_MAX -> inf
            try:
                d = np.fromstring(body, dtype=np.float64, sep=" ")
            except DeprecationWarning:
                raise ValueError("Miyagi file contains a token that is not a number") from None
            f = d.astype(np.float32)
            # decimal -> double -> float differs from strtof only where the double is a float32 midpoint
            r = f.astype(np.float64)
            nb = np.nextafter(f, np.where(d > r, np.float32(np.inf), np.float32(-np.inf))).astype(np.float64)
            mid = np.flatnonzero((d != r) & ((r + nb) * 0.5 == d))
        if len(mid):
            toks = body.split()
            if len(toks) != len(d):
                raise ValueError("Miyagi file: inconsistent tokenization")
            for k in mid:
                f[k] = _strtof(toks[k])
        self.buf = f

    def take(self, n):
        out = np.empty(n, dtype=np.float32)
        got = 0
        while got < n:
            if self.pos == len(self.buf):
                if self.eof:
                    raise EOFError(f"Miyagi file ended after {got} of {n} requested values")
                self._fill()
                continue
            m = min(n - got, len(self.buf) - self.pos)
            out[got:got + m] = self.buf[self.pos:self.pos + m]
            self.pos += m
            got += m
        return out


def _strtof(tok):
    """Decimal token -> float32 with a single round-to-nearest-even (strtof), by exact rational arithmetic."""
    x = Fraction(tok)
    f = np.float32(float(x))
    cands = [c for c in (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))) if np.isfinite(c)]
    return min(cands, key=lambda c: (abs(Fraction(float(c)) - x), int(np.float32(c).view(np.uint32)) & 1))


_C_SPACE = " \t\n\v\f\r"
_C_INT = re.compile(r"[+-]?[0-9]*")


def cpp_read_ints(text, values):
    """``std::istringstream(text) >> v0 >> v1 ...`` (C locale) starting from ``values``.

    Each extraction skips whitespace and reads ``[+-][0-9]*``: no digit stores 0 and fails the stream, overflow
    stores INT_MAX/INT_MIN and fails it, end of input leaves the value unchanged; after a failure the remaining
    values are left unchanged.
    """
    vals, pos = list(values), 0
    text = text.split("\0")[0]  # istringstream(line.c_str())
    for k in range(len(vals)):
        while pos < len(text) and text[pos] in _C_SPACE:
            pos += 1
        if pos == len(text):
            break
        m = _C_INT.match(text, pos)
        if m.group() in ("", "+", "-"):
            vals[k] = 0
            break
        v = int(m.group())
        vals[k] = min(max(v, -2 ** 31), 2 ** 31 - 1)
        pos = m.end()
        if vals[k] != v:
            break
    return vals


def _open_text(filename):
    with open(filename, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return gzip.open(filename, "rt") if gz else open(filename, "rt")


def file_orbits(emax):
    """(n, l, j2, e) of the isospin-free orbits in file order (orbits_remap loop)."""
    orbs = [((e - l) // 2, l, j2, e) for e in range(emax + 1) for l in range(e % 2, e + 1, 2)
            for j2 in range(abs(2 * l - 1), 2 * l + 2, 2)]
    return np.array(orbs, dtype=np.int64).reshape(-1, 4)


def _parse_header(line, ms):
    """``tmp >> J >> P >> Z >> emax >> e2max`` with the defaults used by ReadOperator2b_Miyagi."""
    return cpp_read_ints(line, [0, 0, 0, ms.emax, ms.e2max])


def read_operator2b_miyagi(filename, ms):
    """ReadWrite::ReadOperator2b_Miyagi: returns a new (hermitian) Operator with the ranks given in the header."""
    with _open_text(filename) as f:
        f.readline()
        J, P, Z, emax_f, e2max_f = _parse_header(f.readline(), ms)
        config.log(f"{J} {Z} {(1 - P) // 2} {emax_f} {e2max_f}")
        op = Operator(ms, J, Z, (1 - P) // 2, 2)
        line = ""
        while not line.split():
            line = f.readline()
            if not line:
                raise EOFError(f"{filename}: no zero-body term")
        toks = line.split()
        op.zero = float(toks[0])
        stream = _FloatStream(f, " " + " ".join(toks[1:]) + " ")
        orbs = file_orbits(emax_f)
        imap = np.array([[ms.orbit_lookup.get((n, l, j2, tz), -1) for n, l, j2, _ in orbs.tolist()]
                         for tz in (-1, 1)], dtype=np.int64)  # isospin-free file orbit -> (proton, neutron) index
        inms = (orbs[:, 3] <= ms.emax) & (imap[0] >= 0) & (imap[1] >= 0)
        _read_one_body(op, stream, orbs, imap, inms)
        _read_two_body(op, stream, orbs, imap, inms, e2max_f)
    return op


def _read_one_body(op, stream, orbs, imap, inms):
    l, j2 = orbs[:, 1], orbs[:, 2]
    i1, i2 = (x.ravel() for x in np.meshgrid(np.arange(len(orbs)), np.arange(len(orbs)), indexing="ij"))
    ok = ((l[i1] + l[i2] + op.parity) % 2 == 0) & (j2[i1] + j2[i2] >= 2 * op.rank_J) & (np.abs(j2[i1] - j2[i2]) <= 2 * op.rank_J)
    i1, i2 = i1[ok], i2[ok]
    vals = stream.take(4 * len(i1)).reshape(-1, 4).astype(np.float64)
    keep = inms[i1] & inms[i2]
    i1, i2, vals = i1[keep], i2[keep], vals[keep]
    one = np.zeros((op.ms.norbits, op.ms.norbits))
    for col, (ta, tb) in enumerate([(0, 0), (1, 1), (1, 0), (0, 1)]):  # pp nn np pn
        one[imap[ta, i1], imap[tb, i2]] = vals[:, col]
    op.one = config.to_device(one)


class _Setter:
    """Vectorized TwoBodyME::SetTBME_J for a hermitian operator, with sequential (last write wins) semantics."""

    def __init__(self, op):
        self.ms = op.ms
        self.bid, self.offsets, self.ncols = block_id_table(op.layout)

    def targets(self, Jb, Jk, a, b, c, d):
        """Flat positions (direct, hermitian mirror or -1) and phases of SetTBME_J(Jb,Jk,a,b,c,d)."""
        ms = self.ms
        okJ = (Jb <= ms.Jmax) & (Jk <= ms.Jmax) & (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        Jb, Jk = np.where(okJ, Jb, 0), np.where(okJ, Jk, 0)
        a, b, c, d = (np.where(okJ, x, 0) for x in (a, b, c, d))
        lb, lk = ms.ket_local[Jb, a, b], ms.ket_local[Jk, c, d]
        chb, chk = ms.pair_channel(Jb, a, b), ms.pair_channel(Jk, c, d)
        swap = chb > chk
        ib = self.bid[np.minimum(chb, chk), np.maximum(chb, chk)]
        valid = okJ & (lb >= 0) & (lk >= 0) & (ib >= 0)
        row, col = np.where(swap, lk, lb), np.where(swap, lb, lk)
        ib = np.where(valid, ib, -1)
        off, nc = self.offsets[ib], self.ncols[ib]
        flat = np.where(valid, off + row * nc + col, -1)
        mirror = np.where(valid & (chb == chk), off + col * nc + row, -1)
        phase = ms.pair_phase(Jb, a, b) * ms.pair_phase(Jk, c, d)
        phase = np.where(swap & ((Jb - Jk) % 2 == 1), -phase, phase)
        return flat, mirror, phase


def _read_two_body(op, stream, orbs, imap, inms, e2max_f):
    ms = op.ms
    l, j2, e = orbs[:, 1], orbs[:, 2], orbs[:, 3]
    k3, k4 = np.tril_indices(len(orbs))  # nlj4 <= nlj3, file order
    ok = e[k3] + e[k4] <= e2max_f
    k3, k4 = k3[ok], k4[ok]
    Jgrid = np.arange((j2[k3] + j2[k4]).max() // 2 + 1)
    Jok = (Jgrid >= np.abs(j2[k3] - j2[k4])[:, None] // 2) & (Jgrid <= (j2[k3] + j2[k4])[:, None] // 2)
    ket_in = inms[k3] & inms[k4]
    cols = np.array([c for c, _ in SET_ORDER])
    iso = np.array([t for _, t in SET_ORDER]).T
    setter = _Setter(op)
    data = np.zeros(op.layout.size)
    nread = ndropped = 0
    for i1 in range(len(orbs)):
        if e[i1] > ms.emax:
            break
        for i2 in range(i1 + 1):
            if e[i1] + e[i2] > e2max_f:
                continue
            Jij = np.arange(abs(j2[i1] - j2[i2]) // 2, (j2[i1] + j2[i2]) // 2 + 1)
            tri = (Jgrid[None, :] >= np.abs(Jij[:, None] - op.rank_J)) & (Jgrid[None, :] <= Jij[:, None] + op.rank_J)
            par = (l[i1] + l[i2] + l[k3] + l[k4] + op.parity) % 2 == 0
            kk, ja, jk = np.nonzero(par[:, None, None] & Jok[:, None, :] & tri[None, :, :])
            if len(kk) == 0:
                continue
            vals = stream.take(10 * len(kk)).reshape(-1, 10)
            nread += vals.size
            use = ket_in[kk] & inms[i1] & inms[i2]
            if not use.any():
                continue
            kk, Jb, Jk = kk[use], Jij[ja[use]][:, None], Jgrid[jk[use]][:, None]
            v = vals[use][:, cols].astype(np.float64)
            a, b = imap[iso[0], i1][None, :], imap[iso[1], i2][None, :]
            c, d = imap[iso[2][None, :], k3[kk][:, None]], imap[iso[3][None, :], k4[kk][:, None]]
            a, b, Jb, Jk = (np.broadcast_to(x, c.shape) for x in (a, b, Jb, Jk))
            flat, mirror, phase = setter.targets(Jb, Jk, a, b, c, d)
            nz = np.abs(v) > 1e-10
            ndropped += int(np.count_nonzero(nz & (flat < 0)))
            T = np.stack([flat, mirror], axis=-1)
            keep = nz[..., None] & (T >= 0)
            t = T[keep][::-1]
            x = np.broadcast_to((phase * v)[..., None], T.shape)[keep][::-1]
            t, first = np.unique(t, return_index=True)  # last SetTBME_J call wins
            data[t] = x[first]
    config.log(f"Read {nread} two-body values (Miyagi format)")
    if ndropped:
        config.log(f"WARNING: {ndropped} nonzero two-body values outside the allowed channels were ignored")
    op.two.data = config.to_device(data)
