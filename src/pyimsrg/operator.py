"""Operators with zero-, one- and two-body parts.

Port of imsrg++ Operator.cc / TwoBodyME.cc.  Storage conventions are the same
as in imsrg++:

* ``one`` is a dense norb x norb matrix.
* The two-body part is a set of dense blocks keyed by (ch_bra, ch_ket) with
  ch_bra <= ch_ket, allocated when Triangle(J_bra, J_ket, rank_J),
  |Tz_bra - Tz_ket| == rank_T and the parities match.  Matrix elements are
  normalized and antisymmetrized.  For ch_bra > ch_ket the element is obtained
  from the stored block by transposition with phase (-1)^(J_bra-J_ket) * herm.
* Non-scalar operators (rank_J > 0, rank_T > 0 or parity odd) are stored as
  reduced matrix elements by default (``reduced=True``).

All blocks live in a single flat float64 tensor (``TwoBodyME.data``) so that
axpy/norm operations are single kernels; ``block(i)`` returns a matrix view.
"""
import math

import numpy as np
import torch

from . import config
from .config import DTYPE
from .modelspace import ModelSpace

SQRT2 = math.sqrt(2.0)


def _triangle_int(a, b, c):
    return abs(a - b) <= c <= a + b


class BlockLayout:
    """Block structure of the two-body part for a given (rank_J, rank_T, parity)."""

    def __init__(self, ms: ModelSpace, rank_J, rank_T, parity):
        self.ms = ms
        self.rank_J, self.rank_T, self.parity = rank_J, rank_T, parity
        self.blocks = []
        self.offsets = []
        self.shapes = []
        self.index = {}
        off = 0
        for chb in range(ms.n_channels):
            tb = ms.channels[chb]
            for chk in range(chb, ms.n_channels):
                tk = ms.channels[chk]
                if not _triangle_int(tb.J, tk.J, rank_J):
                    continue
                if abs(tb.Tz - tk.Tz) != rank_T:
                    continue
                if (tb.parity + tk.parity + parity) % 2:
                    continue
                if tb.nkets == 0 or tk.nkets == 0:
                    continue
                self.index[(chb, chk)] = len(self.blocks)
                self.blocks.append((chb, chk))
                self.offsets.append(off)
                self.shapes.append((tb.nkets, tk.nkets))
                off += tb.nkets * tk.nkets
        self.size = off
        self.is_scalar_layout = (rank_J == 0 and rank_T == 0 and parity == 0)
        # degeneracy weights for the norm, see TwoBodyME::Norm
        self._norm_weights = {}

    def norm_weight_vector(self, reduced):
        """Per-element weight w such that ||X_2||^2 = sum(w * x^2) (TwoBodyME::Norm)."""
        if reduced in self._norm_weights:
            return self._norm_weights[reduced]
        w = np.empty(self.size)
        for (chb, chk), off, (nr, nc) in zip(self.blocks, self.offsets, self.shapes):
            Jk = self.ms.channels[chk].J
            deg = 1.0 / (2 * self.rank_J + 1) if reduced else (2 * Jk + 1)
            w[off:off + nr * nc] = deg * deg * (1.0 if chb == chk else 2.0)
        t = config.to_device(w)
        self._norm_weights[reduced] = t
        return t


def get_layout(ms, rank_J=0, rank_T=0, parity=0):
    key = ("layout", rank_J, rank_T, parity)
    if key not in ms.cache:
        ms.cache[key] = BlockLayout(ms, rank_J, rank_T, parity)
    return ms.cache[key]


class TwoBodyME:
    """Flat storage of all two-body blocks."""

    def __init__(self, layout: BlockLayout, data=None):
        self.layout = layout
        if data is None:
            data = torch.zeros(layout.size, dtype=DTYPE, device=config.device)
        self.data = data

    def block(self, ib):
        off = self.layout.offsets[ib]
        nr, nc = self.layout.shapes[ib]
        return self.data[off:off + nr * nc].view(nr, nc)

    def get_block(self, chb, chk):
        ib = self.layout.index.get((chb, chk))
        return None if ib is None else self.block(ib)

    def blocks(self):
        for ib, (chb, chk) in enumerate(self.layout.blocks):
            yield chb, chk, self.block(ib)

    def copy(self):
        return TwoBodyME(self.layout, self.data.clone())


class Operator:
    """An operator  O = O0 + sum_ij O1_ij a+_i a_j + 1/4 sum O2_ijkl a+a+aa  (normal ordered or not).

    ``herm`` is +1 (hermitian), -1 (anti-hermitian) or 0 (non-hermitian).
    """

    def __init__(self, ms: ModelSpace, rank_J=0, rank_T=0, parity=0, particle_rank=2, herm=1, reduced=None):
        self.ms = ms
        self.rank_J, self.rank_T, self.parity = rank_J, rank_T, parity
        self.particle_rank = particle_rank
        self.herm = herm
        self.reduced = (rank_J > 0 or rank_T > 0 or parity > 0) if reduced is None else reduced
        self.zero = 0.0
        self.one = torch.zeros((ms.norbits, ms.norbits), dtype=DTYPE, device=config.device)
        self.layout = get_layout(ms, rank_J, rank_T, parity)
        self.two = TwoBodyME(self.layout)
        self.three = None          # threebody.ThreeBodyME when the three-body part is allocated (IMSRG(3))

    # ------------------------------------------------------------ three-body part
    @property
    def herm(self):
        return self._herm

    @herm.setter
    def herm(self, h):
        self._herm = h
        three = self.__dict__.get("three")
        if three is not None:
            three.herm = h

    def allocate_three(self):
        """Allocate a zero three-body part (pn storage of the model space's three-body space) and return it."""
        from .threebody import ThreeBodyME, get_space
        if self.three is None:
            self.three = ThreeBodyME(get_space(self.ms), self.rank_J, self.rank_T, self.parity, self.herm)
        self.particle_rank = max(self.particle_rank, 3)
        return self.three

    # ------------------------------------------------------------ properties
    @property
    def is_scalar(self):
        return self.rank_J == 0 and self.rank_T == 0 and self.parity == 0

    def is_hermitian(self):
        return self.herm == 1

    def is_antihermitian(self):
        return self.herm == -1

    def same_kind(self, rank_J=None, rank_T=None, parity=None, herm=None):
        """Zero operator with the same symmetries (optionally overriding some)."""
        return Operator(self.ms, self.rank_J if rank_J is None else rank_J, self.rank_T if rank_T is None else rank_T,
                        self.parity if parity is None else parity, self.particle_rank,
                        self.herm if herm is None else herm, reduced=self.reduced)

    @property
    def device(self):
        """Device of the two-body data (operators may be parked on a storage device, see devices.py)."""
        return self.two.data.device

    def to(self, device):
        """The operator on ``device``: self if it is already there, else a copy (three-body part included)."""
        device = torch.device(device)
        if self.two.data.device == device and self.one.device == device:
            return self
        new = Operator.__new__(Operator)
        new.__dict__.update(self.__dict__)
        new.one = self.one.to(device)
        new.two = TwoBodyME(self.layout, self.two.data.to(device))
        if self.three is not None:
            new.three = self.three.copy()
            new.three.data = new.three.data.to(device)
        return new

    def copy(self):
        new = Operator.__new__(Operator)
        new.__dict__.update(self.__dict__)
        new.one = self.one.clone()
        new.two = self.two.copy()
        if self.three is not None:
            new.three = self.three.copy()
        return new

    # ------------------------------------------------------------ arithmetic
    def _check_compatible(self, other):
        if other.layout is not self.layout:
            if (other.rank_J, other.rank_T, other.parity) != (self.rank_J, self.rank_T, self.parity) or other.ms is not self.ms:
                raise ValueError("Adding operators with different symmetries/model spaces")
        if other.reduced != self.reduced:
            raise ValueError("Adding operators that aren't both reduced")

    def __iadd__(self, other):
        if isinstance(other, (int, float)):
            self.zero += other
            return self
        return self._add_scaled(1.0, other)

    def _add_scaled(self, a, other):
        """+= / -= (as axpy, and the particle rank of the result is the larger one)."""
        self._check_compatible(other)
        self.zero += a * other.zero
        self._axpy_data(a, other)
        self._add_three(a, other)
        self.particle_rank = max(self.particle_rank, other.particle_rank)
        return self

    def _axpy_data(self, a, other):
        """one += a other.one, two += a other.two for operators on any devices (chunked copies)."""
        self.one.add_(other.one if other.one.device == self.one.device else other.one.to(self.one.device), alpha=a)
        dst, src = self.two.data, other.two.data
        if src.device == dst.device:
            dst.add_(src, alpha=a)
        else:
            step = 1 << 26
            for s0 in range(0, src.numel(), step):
                dst[s0:s0 + step].add_(src[s0:s0 + step].to(dst.device), alpha=a)

    def _add_three(self, a, other):
        if getattr(other, "three", None) is None:
            return
        three = self.allocate_three()
        o = other.three.data
        three.data.add_(o if o.device == three.data.device else o.to(three.data.device), alpha=a)

    def __isub__(self, other):
        if isinstance(other, (int, float)):
            self.zero -= other
            return self
        return self._add_scaled(-1.0, other)

    def __imul__(self, x):
        self.zero *= x
        self.one *= x
        self.two.data *= x
        if self.three is not None:
            self.three.data *= x
        return self

    def __itruediv__(self, x):
        return self.__imul__(1.0 / x)

    def __add__(self, other):
        out = self.copy()
        out += other
        return out

    def __sub__(self, other):
        out = self.copy()
        out -= other
        return out

    def __mul__(self, x):
        out = self.copy()
        out *= x
        return out

    __rmul__ = __mul__

    def __truediv__(self, x):
        return self * (1.0 / x)

    def __neg__(self):
        return self * -1.0

    def axpy(self, a, other):
        """self += a * other (in place, no temporaries; other may live on another device)."""
        self._check_compatible(other)
        self.zero += a * other.zero
        self._axpy_data(a, other)
        self._add_three(a, other)
        return self

    def erase(self):
        self.zero = 0.0
        self.one.zero_()
        self.two.data.zero_()
        if self.three is not None:
            self.three.erase()
        return self

    def scale_zero_body(self, x):
        self.zero *= x

    def scale_one_body(self, x):
        self.one *= x

    def scale_two_body(self, x):
        self.two.data *= x

    # ------------------------------------------------------------ norms
    def one_body_norm(self):
        w = one_body_norm_weights(self.ms, self.rank_J, self.rank_T, self.parity)
        if w.device != self.one.device:
            w = w.to(self.one.device)
        return math.sqrt(float(torch.sum(w * self.one * self.one)))

    def two_body_norm(self):
        if self.particle_rank < 2 or self.layout.size == 0:
            return 0.0
        w = self.layout.norm_weight_vector(self.reduced)
        d = self.two.data
        if w.device == d.device:
            return math.sqrt(float(torch.dot(w, d * d)))
        step, tot = 1 << 26, 0.0                       # parked operator: weights moved chunk by chunk
        for s0 in range(0, d.numel(), step):
            x = d[s0:s0 + step]
            tot += float(torch.dot(w[s0:s0 + step].to(d.device), x * x))
        return math.sqrt(tot)

    def three_body_norm(self):
        """ThreeBodyStorage_pn::Norm (zero when the three-body part is not allocated)."""
        return self.three.norm() if self.three is not None else 0.0

    def norm(self):
        n1 = self.one_body_norm()
        n2 = self.two_body_norm()
        n3 = self.three_body_norm()
        return math.sqrt(n1 * n1 + n2 * n2 + n3 * n3)

    # ------------------------------------------------------------ reduced <-> not reduced
    def make_reduced(self):
        """Multiply by sqrt(2j+1) (one-body rows) and sqrt(2J_bra+1) (two-body blocks). Only for rank_J = 0."""
        if self.reduced:
            return self
        if self.rank_J > 0:
            raise ValueError("Trying to reduce an operator with J rank > 0")
        self._scale_reduced(+1)
        self.reduced = True
        return self

    def make_not_reduced(self):
        if not self.reduced:
            return self
        if self.rank_J > 0:
            raise ValueError("Trying to un-reduce an operator with J rank > 0")
        self._scale_reduced(-1)
        self.reduced = False
        return self

    def _scale_reduced(self, power):
        ms = self.ms
        f1 = config.to_device(np.sqrt(ms.j2 + 1.0) ** power).to(self.one.device)
        self.one *= f1[:, None]
        for ib, (chb, chk) in enumerate(self.layout.blocks):
            self.two.block(ib).mul_(math.sqrt(2 * ms.channels[chb].J + 1) ** power)

    # ------------------------------------------------------------ element access (host side, slow)
    def get_tbme_norm(self, J_bra, J_ket, a, b, c, d):
        """Normalized <ab J_bra| O |cd J_ket> (TwoBodyME::GetTBME_J_norm)."""
        ms = self.ms
        chb = int(ms.pair_channel(J_bra, a, b))
        chk = int(ms.pair_channel(J_ket, c, d))
        if J_bra > ms.Jmax or J_ket > ms.Jmax:
            return 0.0
        ib = int(ms.ket_local[J_bra, a, b])
        ik = int(ms.ket_local[J_ket, c, d])
        if ib < 0 or ik < 0:
            return 0.0
        ph = float(ms.pair_phase(J_bra, a, b)) * float(ms.pair_phase(J_ket, c, d))
        if chb <= chk:
            M = self.two.get_block(chb, chk)
            return 0.0 if M is None else ph * float(M[ib, ik])
        M = self.two.get_block(chk, chb)
        if M is None:
            return 0.0
        ph *= (-1) ** (J_bra - J_ket) * (1 if self.herm == 1 else -1)
        return ph * float(M[ik, ib])

    def get_tbme(self, J_bra, J_ket, a, b, c, d):
        """Unnormalized element: sqrt((1+d_ab)(1+d_cd)) * normalized."""
        f = (SQRT2 if a == b else 1.0) * (SQRT2 if c == d else 1.0)
        return f * self.get_tbme_norm(J_bra, J_ket, a, b, c, d)

    # ------------------------------------------------------------ misc
    def to_numpy(self):
        return self.zero, self.one.cpu().numpy(), self.two.data.cpu().numpy()

    def one_body_flip_phase(self):
        """F[a,b] such that O1[b,a] = F[a,b] * O1[a,b] (herm, times (-1)^(ja-jb) for tensors)."""
        key = ("ob_flip", self.rank_J > 0)
        if key not in self.ms.cache:
            j2 = self.ms.j2
            ph = np.where(((j2[:, None] - j2[None, :]) // 2) % 2 == 0, 1.0, -1.0) if self.rank_J > 0 else np.ones((len(j2), len(j2)))
            self.ms.cache[key] = config.to_device(ph)
        return self.herm * self.ms.cache[key].to(self.one.device)

    def symmetrize_one_body(self):
        """Impose (anti)hermiticity on the one-body part using its upper triangle."""
        if self.herm == 0:
            return
        U = torch.triu(self.one, diagonal=1)
        D = torch.diag(torch.diagonal(self.one)) if self.herm == 1 else torch.zeros_like(self.one)
        self.one = U + D + (U * self.one_body_flip_phase()).T

    def __repr__(self):
        return (f"Operator(rank_J={self.rank_J}, rank_T={self.rank_T}, parity={self.parity}, herm={self.herm}, "
                f"reduced={self.reduced}, zero={self.zero:.6f}, |1b|={self.one_body_norm():.6f}, |2b|={self.two_body_norm():.6f})")


def one_body_norm_weights(ms, rank_J, rank_T, parity):
    """Weights reproducing Operator::OneBodyNorm, including its integer arithmetic."""
    key = ("ob_norm_w", rank_J, rank_T, parity)
    if key not in ms.cache:
        W = np.zeros((ms.norbits, ms.norbits))
        for p, partners in enumerate(ms.one_body_structure(rank_J, rank_T, parity)):
            jp = int(ms.j2[p])
            for q in partners:
                jq = int(ms.j2[q])
                num = min(jq, jp + rank_J) - max(-jq, jp - rank_J)
                W[p, q] = (jp + 1) * (int(num / 2) + 1)  # C++ integer division truncates toward zero
        ms.cache[key] = config.to_device(W)
    return ms.cache[key]
