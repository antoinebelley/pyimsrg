"""Global settings: compute device, dtype, logging and a simple profiler.

All two-body operator data live on ``config.device`` as ``torch.float64``.
Setup work (file I/O, angular momentum tables, Hartree-Fock on 3N data)
is done in numpy on the host.
"""
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager

import torch

DTYPE = torch.float64
# Make float64 the default so that tensors created from python scalars
# (e.g. torch.where(mask, 1.4142, 1.0)) are never silently float32.
torch.set_default_dtype(DTYPE)
device = torch.device("cpu")


def set_device(name="auto"):
    """Select the compute device: 'auto' (cuda if available), 'cpu', 'cuda', 'cuda:1', ..."""
    global device
    if name in (None, "", "auto"):
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    return device


set_device(os.environ.get("PYIMSRG_DEVICE", "cpu"))


def to_device(x):
    """numpy array (or tensor) -> float64 tensor on the compute device."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=DTYPE)
    return torch.as_tensor(x, dtype=DTYPE, device=device)


def to_index(x):
    """numpy integer array -> int64 tensor on the compute device."""
    return torch.as_tensor(x, dtype=torch.int64, device=device)


VERBOSE = True


def log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)
        sys.stdout.flush()


class Profiler:
    """Accumulates wall-clock time per label (like IMSRGProfiler)."""

    def __init__(self):
        self.timer = defaultdict(float)
        self.counter = defaultdict(int)
        self.t0 = time.time()

    @contextmanager
    def time(self, label):
        t = time.time()
        try:
            yield
        finally:
            if device.type == "cuda":
                torch.cuda.synchronize()
            self.timer[label] += time.time() - t

    def reset(self):
        """Start afresh (each run of the driver is a new imsrg++ process)."""
        self.timer.clear()
        self.counter.clear()
        self.t0 = time.time()

    def report(self):
        total = time.time() - self.t0
        lines = ["===================== COUNTERS ====================="]
        for k in sorted(self.counter):
            lines.append(f"{k:<40s} {self.counter[k]:>10d}")
        lines.append("====================== TIMES (s) ====================")
        for k in sorted(self.timer):
            lines.append(f"{k:<40s} {self.timer[k]:12.5f} ({100 * self.timer[k] / max(total, 1e-12):5.1f}%)")
        lines.append(f"{'real':<40s} {total:12.5f}")
        return "\n".join(lines)


profiler = Profiler()
