"""Vectorized building blocks shared by normal ordering, Hartree-Fock and commutators.

The central kernel is the one-body/two-body contraction

    Z_ij = sum_ab M_ab  sum_J (2J+1)/(2j_i+1)  Y^J(ia, jb)          (Y unnormalized)

for a two-body operator Y that is a scalar under rotations (it may change parity
or Tz).  It appears in the Fock matrix (M = density), in normal ordering
(M = occupations), in comm121 (M = X1 times occupation factors) and in the
one-body part of comm221 (Y = Mpp/Mhh, M = diag(n)).

Instead of hash lookups per element, we precompute once per model space the
list of (i,j,a,b,J) entries and their flat positions in the block storage.
Applying the kernel is then a gather + two index_add's on the compute device.
"""
import math

import numpy as np
import torch

from . import config


def block_id_table(layout):
    """Dense (nch x nch) table of block ids (-1 if absent) plus offsets / ncols arrays."""
    nch = layout.ms.n_channels
    bid = -np.ones((nch, nch), dtype=np.int64)
    for ib, (chb, chk) in enumerate(layout.blocks):
        bid[chb, chk] = ib
    offsets = np.array(layout.offsets + [0], dtype=np.int64)
    ncols = np.array([s[1] for s in layout.shapes] + [0], dtype=np.int64)
    return bid, offsets, ncols


def tbme_flat_index(layout, Jb, Jk, a, b, c, d):
    """Vectorized position of <ab Jb| O |cd Jk> in the flat storage.

    Returns (flat, factor, transposed, valid): the normalized matrix element is
    factor * data[flat] (times herm if transposed), unnormalized needs an extra
    sqrt2 for a==b and c==d (included in ``factor`` if ``unnormalized``).
    """
    ms = layout.ms
    bid, offsets, ncols = block_id_table(layout)
    a, b, c, d = (np.asarray(x, dtype=np.int64) for x in (a, b, c, d))
    Jb = np.broadcast_to(np.asarray(Jb, dtype=np.int64), a.shape)
    Jk = np.broadcast_to(np.asarray(Jk, dtype=np.int64), a.shape)
    okJ = (Jb <= ms.Jmax) & (Jk <= ms.Jmax) & (Jb >= 0) & (Jk >= 0)
    Jbc = np.where(okJ, Jb, 0)
    Jkc = np.where(okJ, Jk, 0)
    lb = ms.ket_local[Jbc, a, b]
    lk = ms.ket_local[Jkc, c, d]
    valid = okJ & (lb >= 0) & (lk >= 0)
    chb = ms.pair_channel(Jbc, a, b)
    chk = ms.pair_channel(Jkc, c, d)
    direct = bid[chb, chk]
    trans = bid[chk, chb]
    use_direct = valid & (direct >= 0) & (chb <= chk)
    use_trans = valid & ~use_direct & (trans >= 0) & (chb > chk)
    valid = use_direct | use_trans
    ib = np.where(use_direct, direct, np.where(use_trans, trans, -1))
    row = np.where(use_direct, lb, lk)
    col = np.where(use_direct, lk, lb)
    flat = np.where(valid, offsets[ib] + row * ncols[ib] + col, 0)
    factor = ms.pair_phase(Jbc, a, b) * ms.pair_phase(Jkc, c, d)
    factor = np.where(use_trans, factor * np.where((Jbc - Jkc) % 2 == 0, 1.0, -1.0), factor)
    factor = np.where(valid, factor, 0.0)
    return flat, factor, use_trans, valid


class Contraction12:
    """Precomputed index lists for Z_ij = sum_ab M_ab sum_J (2J+1)/(2j_i+1) Y^J(ia,jb).

    Parameters
    ----------
    y_layout : BlockLayout of Y (rank_J must be 0)
    z_mask, m_mask : boolean norb x norb masks of the (i,j) and (a,b) elements to consider.
    """
    CHUNK = 1 << 26                  # entries per chunk when the lists or Y live on a storage device

    def __init__(self, y_layout, z_mask, m_mask):
        ms = y_layout.ms
        assert y_layout.rank_J == 0
        self.ms = ms
        norb = ms.norbits
        zi, zj = np.nonzero(z_mask)
        ma, mb = np.nonzero(m_mask)
        nz, nm = len(zi), len(ma)
        I = np.repeat(zi, nm)
        Jo = np.repeat(zj, nm)
        A = np.tile(ma, nz)
        B = np.tile(mb, nz)
        l, tz2, j2 = ms.l, ms.tz2, ms.j2
        keep = ((l[I] + l[A] + l[Jo] + l[B] + y_layout.parity) % 2 == 0)
        keep &= np.abs((tz2[I] + tz2[A]) - (tz2[Jo] + tz2[B])) == 2 * y_layout.rank_T
        I, Jo, A, B = I[keep], Jo[keep], A[keep], B[keep]
        nquad = len(I)
        quad = np.arange(nquad)
        Jmin = np.maximum(np.abs(j2[I] - j2[A]), np.abs(j2[Jo] - j2[B])) // 2
        Jmax = np.minimum(j2[I] + j2[A], j2[Jo] + j2[B]) // 2
        sq2 = math.sqrt(2.0)
        ent_q, ent_flat, ent_coeff, ent_trans = [], [], [], []
        for J in range(0, int(Jmax.max(initial=-1)) + 1):
            sel = (Jmin <= J) & (J <= Jmax)
            if not sel.any():
                continue
            i, jj, a, b = I[sel], Jo[sel], A[sel], B[sel]
            flat, fac, trans, valid = tbme_flat_index(y_layout, J, J, i, a, jj, b)
            norm = np.where(i == a, sq2, 1.0) * np.where(jj == b, sq2, 1.0)
            coeff = fac * norm * (2 * J + 1) / (j2[i] + 1.0)
            v = valid & (coeff != 0)
            ent_q.append(quad[sel][v])
            ent_flat.append(flat[v])
            ent_coeff.append(coeff[v])
            ent_trans.append(trans[v])
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
        # entry lists in the storage pool of devices.py (several GB at emax 16), applied chunk by chunk
        from . import devices as dv
        self.ent_q = dv.from_numpy(cat(ent_q, np.int64), torch.int64)
        self.ent_flat = dv.from_numpy(cat(ent_flat, np.int64), torch.int64)
        self.ent_coeff = dv.from_numpy(cat(ent_coeff, np.float64), config.DTYPE)
        trans = cat(ent_trans, bool)
        self.has_trans = bool(trans.any())
        self.ent_trans = dv.from_numpy(trans, torch.bool)
        self.nquad = nquad
        self.z_idx = config.to_index(I * norb + Jo)
        self.m_idx = config.to_index(A * norb + B)
        self.norb = norb

    def reduce_y(self, y_data, herm_y=1):
        """W_q = sum_J coeff * Y  for each quadruple (i,j,a,b)."""
        from . import devices as dv
        W = torch.zeros(self.nquad, dtype=config.DTYPE, device=config.device)
        n = self.ent_q.numel()
        on_compute = self.ent_q.device == config.device and y_data.device == config.device
        step = n if on_compute else self.CHUNK
        for s in range(0, n, max(step, 1)):
            e = min(s + step, n)
            coeff = dv.here(self.ent_coeff[s:e])
            if self.has_trans and herm_y != 1:
                coeff = torch.where(dv.here(self.ent_trans[s:e]), coeff * herm_y, coeff)
            W.index_add_(0, dv.here(self.ent_q[s:e]), coeff * dv.take(y_data, dv.here(self.ent_flat[s:e])))
        return W

    def apply_w(self, W, M):
        Z = torch.zeros(self.norb * self.norb, dtype=config.DTYPE, device=W.device)
        Z.index_add_(0, self.z_idx, W * M.reshape(-1)[self.m_idx])
        return Z.view(self.norb, self.norb)

    def __call__(self, y_data, M, herm_y=1):
        return self.apply_w(self.reduce_y(y_data, herm_y), M)


def get_contraction12(y_layout, z_struct, m_struct):
    """Cached Contraction12; z_struct/m_struct are (rank_T, parity) or 'diag' for M diagonal."""
    ms = y_layout.ms
    key = ("c12", y_layout.rank_J, y_layout.rank_T, y_layout.parity, z_struct, m_struct)
    if key not in ms.cache:
        def mask(s):
            if s == "diag":
                return np.eye(ms.norbits, dtype=bool)
            return ms.one_body_mask(0, s[0], s[1])
        ms.cache[key] = Contraction12(y_layout, mask(z_struct), mask(m_struct))
    return ms.cache[key]


def diag_ket_entries(layout):
    """Flat indices of the diagonal elements <pq|O|pq> of all diagonal blocks, with J and orbits."""
    ms = layout.ms
    key = ("diagkets", layout.rank_J, layout.rank_T, layout.parity)
    if key not in ms.cache:
        flat, Js, ps, qs = [], [], [], []
        for ib, (chb, chk) in enumerate(layout.blocks):
            if chb != chk:
                continue
            tbc = ms.channels[chb]
            n = tbc.nkets
            flat.append(layout.offsets[ib] + np.arange(n) * (n + 1))
            Js.append(np.full(n, tbc.J))
            ps.append(tbc.p)
            qs.append(tbc.q)
        cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64))
        ms.cache[key] = (cat(flat), cat(Js), cat(ps), cat(qs))
    return ms.cache[key]
