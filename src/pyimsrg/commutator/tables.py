"""Device-resident lookup tables used by the commutator kernels.

Everything that the C++ code obtains through hash maps or per-element function
calls (ket indices, channel indices, exchange phases, 6j symbols) is stored here
as dense tensors, so that index arithmetic can run on the GPU.
"""
import numpy as np
import torch

from .. import config
from ..angmom.wigner import sixj_array


class DeviceTables:
    def __init__(self, ms):
        self.ms = ms
        N = ms.norbits
        Jmax = ms.Jmax
        ti = config.to_index
        self.j2 = ti(ms.j2)
        self.l = ti(ms.l)
        self.tz2 = ti(ms.tz2)
        self.jidx = ti((ms.j2 - 1) // 2)
        self.ket_local = ti(ms.ket_local)
        self.cc_local = ti(ms.cc_local)
        J = np.arange(Jmax + 1)[:, None, None]
        p = np.arange(N)[None, :, None]
        q = np.arange(N)[None, None, :]
        self.chan = ti(ms.pair_channel(J, p, q))
        self.cc_chan = ti(ms.cc_pair_channel(J, p, q))
        ph = np.where(((ms.j2[p] + ms.j2[q]) // 2 + 1 + J) % 2 == 0, 1.0, -1.0)
        self.pair_phase = config.to_device(np.where(p > q, ph, 1.0) * np.ones((Jmax + 1, N, N)))
        self.cc_nkets = ti(np.array([c.nkets for c in ms.cc_channels]))
        self._sixj = None
        self._sixj_w = None

    @property
    def sixj(self):
        """t[ia, ib, J1, ic, id, J2] = {ja jb J1; jc jd J2}, entries with |6j|<1e-8 set to 0 (as in imsrg++)."""
        if self._sixj is None:
            ms = self.ms
            nj = (ms.one_body_jmax + 1) // 2
            j2 = 2 * np.arange(nj) + 1
            J2 = 2 * np.arange(ms.Jmax + 1)
            a, b, J1, c, d, J2g = np.meshgrid(j2, j2, J2, j2, j2, J2, indexing="ij")
            t = sixj_array(a, b, J1, c, d, J2g)
            t[np.abs(t) < 1e-8] = 0.0
            self._sixj = config.to_device(t)
        return self._sixj

    @property
    def sixj_w(self):
        """Flat (2 J2 + 1) * sixj, the weight of the Pandya recouplings."""
        if self._sixj_w is None:
            nJ = self.ms.Jmax + 1
            self._sixj_w = (self.sixj * (2 * torch.arange(nJ, device=config.device) + 1)).reshape(-1)
        return self._sixj_w


def gather(t, idx):
    """t[idx] for a 1-D t (index_select is 2-3x faster than advanced indexing on CPU)."""
    return t.index_select(0, idx)


def expand(lo, count):
    """Element index and value lo + 0..count-1 for every element (count >= 0)."""
    ei = torch.repeat_interleave(torch.arange(len(count), device=config.device), count)
    first = torch.cumsum(count, 0) - count
    return ei, gather(lo - first, ei) + torch.arange(len(ei), device=config.device)


def weighted_chunks(weights, size):
    """[(start, end)] of consecutive elements whose weights sum to at most ``size`` (at least one each)."""
    cum = np.cumsum(np.asarray(weights, dtype=np.int64))
    bounds, start = [], 0
    while start < len(cum):
        base = cum[start - 1] if start else 0
        end = max(int(np.searchsorted(cum, base + size, side="right")), start + 1)
        bounds.append((start, end))
        start = end
    return bounds


def get_tables(ms):
    if "devtables" not in ms.cache:
        ms.cache["devtables"] = DeviceTables(ms)
    return ms.cache["devtables"]


class LayoutTables:
    """Device version of a BlockLayout's block lookup (bid[ch_bra, ch_ket], offsets, ncols)."""

    def __init__(self, layout):
        nch = layout.ms.n_channels
        bid = -np.ones((nch, nch), dtype=np.int64)
        for ib, (chb, chk) in enumerate(layout.blocks):
            bid[chb, chk] = ib
        self.bid = config.to_index(bid)
        self.offsets = config.to_index(np.array(layout.offsets + [0], dtype=np.int64))
        self.ncols = config.to_index(np.array([s[1] for s in layout.shapes] + [0], dtype=np.int64))


def get_layout_tables(layout):
    key = ("laytab", layout.rank_J, layout.rank_T, layout.parity)
    ms = layout.ms
    if key not in ms.cache:
        ms.cache[key] = LayoutTables(layout)
    return ms.cache[key]


def scalar_tbme_gather(tab, lt, J, a, b, c, d):
    """Flat indices and phase factors for normalized <ab J|O|cd J> of a scalar (channel-diagonal) operator.

    a, b, c, d: int64 tensors (broadcastable). J: python int.
    Returns (flat, factor) with factor=0 where the element does not exist.
    """
    lb = tab.ket_local[J][a, b]
    lk = tab.ket_local[J][c, d]
    chb = tab.chan[J][a, b]
    chk = tab.chan[J][c, d]
    valid = (lb >= 0) & (lk >= 0) & (chb == chk)
    ib = lt.bid[chb, chb]
    valid = valid & (ib >= 0)
    ibc = torch.where(valid, ib, torch.zeros_like(ib))
    flat = lt.offsets[ibc] + torch.where(valid, lb, 0) * lt.ncols[ibc] + torch.where(valid, lk, 0)
    factor = tab.pair_phase[J][a, b] * tab.pair_phase[J][c, d]
    factor = torch.where(valid, factor, torch.zeros_like(factor))
    return flat, factor
