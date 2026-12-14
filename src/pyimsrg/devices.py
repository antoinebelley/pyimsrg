"""Large intermediates on several devices: a storage pool, with the computation on config.device.

The factorized double commutators of the IMSRG(3f2) build cross-coupled and doubled two-body intermediates that
at large emax exceed the memory of one GPU (scalar: ~6 GB per buffer at emax 12, tensor ~3x that).  ``zeros(n)``
allocates such a buffer in the pool:

* with storage devices (the other GPUs of the job, or "cpu"), on the one with the most free memory, so that the
  compute GPU keeps its memory for the operators, the arithmetic and its temporaries;
* otherwise (or when they are full) on the compute device.

Reads go through ``here`` (a block or slice copied to the compute device) and ``take`` (an indexed gather), writes
through ``put`` (indexed), ``store`` / ``acc`` (block copy / add) and ``add_into`` (a whole buffer, chunked).  When
everything lives on the compute device these are plain operations; between the GPUs of a node the copies go over
NVLink and are cheap next to the arithmetic.

Configure with ``set_storage("auto")`` (all visible GPUs but the compute one), ``set_storage("cuda:1,cuda:2")``,
``set_storage("cpu")`` (host memory) or ``set_storage("none")``.  Until it is called, the pool is set up at the first
allocation from the environment variable PYIMSRG_STORAGE (default "auto": a single-GPU or CPU run has no storage
devices and behaves exactly as before).  ``force_storage = True`` (tests) puts every pooled buffer on the first
storage device.
"""
import os

import torch

from . import config

storage = []                    # torch.device list
_configured_for = None          # compute device for which the pool was set up
force_storage = False
reserve = 8 * 2**30             # bytes left free on the compute device when it is used as a fallback
stash_reserve_fraction = 0.4    # stash(): fraction of the compute device kept free for the computation
margin = 1 * 2**30              # bytes left free on a storage device
ADD_CHUNK = 1 << 26


def set_storage(spec):
    """Storage devices: 'auto', 'none', or a comma-separated list ('cuda:1,cuda:2', 'cpu')."""
    global storage, _configured_for
    _configured_for = config.device
    spec = (spec or "none").strip()
    if spec in ("none", ""):
        storage = []
    elif spec == "auto":
        storage = []
        if config.device.type == "cuda":
            n = torch.cuda.device_count()
            cur = config.device.index if config.device.index is not None else torch.cuda.current_device()
            storage = [torch.device("cuda", i) for i in range(n) if i != cur]
    else:
        storage = [torch.device(s.strip()) for s in spec.split(",") if s.strip()]
        storage = [d for d in storage if d != config.device]
    if storage:
        config.log(f"storage devices for large intermediates: {', '.join(str(d) for d in storage)}")
    return storage


def _free(dev):
    if dev.type == "cuda":
        free, _ = torch.cuda.mem_get_info(dev)
        return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    if dev.type == "cpu":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            return 1 << 50
    return 0


def _ensure():
    global force_storage
    if _configured_for != config.device:
        set_storage(os.environ.get("PYIMSRG_STORAGE", "auto"))
        if os.environ.get("PYIMSRG_FORCE_STORAGE", "") not in ("", "0"):
            force_storage = True             # tests: everything pooled or parked on the first storage device


def pick(nbytes):
    """Device for a new pooled buffer of nbytes."""
    _ensure()
    if not storage:
        return config.device
    if force_storage:
        return storage[0]
    best = max(storage, key=_free)
    if _free(best) >= nbytes + margin:
        return best
    if _free(config.device) >= nbytes + reserve:
        return config.device
    return best


def zeros(n, dtype=None):
    """A pooled 1-D buffer of n zeros."""
    dtype = dtype or config.DTYPE
    item = torch.tensor([], dtype=dtype).element_size()
    return torch.zeros(n, dtype=dtype, device=pick(n * item))


def from_numpy(arr, dtype):
    """A pooled tensor with the values of a numpy array (cached index lists)."""
    t = torch.as_tensor(arr, dtype=dtype)
    return t.to(pick(t.numel() * t.element_size()))


def zeros_like(t):
    return zeros(t.numel(), t.dtype).view(t.shape)


def here(t):
    """t on the compute device (a copy if it lives elsewhere)."""
    return t if t.device == config.device else t.to(config.device)


def take(src, idx):
    """src[idx] for a 1-D src on any device; idx and the result on the compute device."""
    if src.device == idx.device:
        return src.index_select(0, idx)
    return src.index_select(0, idx.to(src.device)).to(idx.device)


def put(dst, idx, vals):
    """dst[idx] = vals, dst on any device."""
    if dst.device != idx.device:
        idx, vals = idx.to(dst.device), vals.to(dst.device)
    dst[idx] = vals


def store(view, val):
    """view[...] = val (cross-device copy)."""
    view.copy_(val)


def acc(view, val):
    """view += val, view on any device."""
    view.add_(val if val.device == view.device else val.to(view.device))


def axpy_into(dst, src, alpha=1.0):
    """dst += alpha src for 1-D buffers on any devices (chunked when they differ)."""
    if dst.device == src.device:
        dst.add_(src, alpha=alpha)
        return
    for s in range(0, src.numel(), ADD_CHUNK):
        e = min(s + ADD_CHUNK, src.numel())
        dst[s:e].add_(src[s:e].to(dst.device), alpha=alpha)


def add_into(dst, src):
    """dst += src for 1-D buffers on any devices (chunked when they differ)."""
    if dst.device == src.device:
        dst.add_(src)
        return
    for s in range(0, src.numel(), ADD_CHUNK):
        e = min(s + ADD_CHUNK, src.numel())
        dst[s:e].add_(src[s:e].to(dst.device))


# ----------------------------------------------------------------------------- parked operators

def parking():
    """True when operators can be parked (storage devices configured)."""
    _ensure()
    return bool(storage)


def compute(op):
    """op on the compute device: op itself, or a copy when it is parked elsewhere."""
    if op is None or (op.two.data.device == config.device and op.one.device == config.device):
        return op
    return op.to(config.device)


def unpark(op):
    """Move op (in place) back to the compute device, for operators that are written into (the generator)."""
    if op is not None and (op.two.data.device != config.device or op.one.device != config.device):
        op.one = op.one.to(config.device)
        op.two.data = op.two.data.to(config.device)
    return op


def _total(dev):
    return torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else 0


def stash(op):
    """Move op (in place) where it can wait until it is used again: a storage device with room, else the compute
    device if more than ``stash_reserve_fraction`` of it stays free (the factorized commutators need that much
    headroom), else host memory (GPU runs; nothing happens on a CPU run or for a three-body operator)."""
    if op is None or op.three is not None or config.device.type == "cpu":
        return op
    _ensure()
    nbytes = op.two.data.numel() * op.two.data.element_size()
    best = max(storage, key=_free) if storage else None
    if best is not None and (force_storage or _free(best) >= nbytes + margin):
        dev = best
    elif _free(config.device) >= nbytes + max(reserve, stash_reserve_fraction * _total(config.device)):
        dev = config.device
    else:
        dev = torch.device("cpu")
    if op.two.data.device != dev or op.one.device != dev:
        op.one = op.one.to(dev)
        op.two.data = op.two.data.to(dev)
    return op


def park(op):
    """Move op (in place) to a storage device; nothing happens without storage or for a three-body operator."""
    if not parking() or op.three is not None:
        return op
    dev = pick(op.two.data.numel() * op.two.data.element_size())
    if op.two.data.device != dev:
        op.one = op.one.to(dev)
        op.two.data = op.two.data.to(dev)
    return op


def park_copy(op):
    """A copy of op on a storage device (a plain copy without storage or for a three-body operator)."""
    if not parking() or op.three is not None:
        return op.copy()
    dev = pick(op.two.data.numel() * op.two.data.element_size())
    return op.to(dev) if op.two.data.device != dev else op.copy()


def report():
    """Free memory of the compute and storage devices (GB), for logs."""
    _ensure()
    devs = [config.device] + storage
    return ", ".join(f"{d}: {_free(d) / 2**30:.1f} GB free" for d in devs if d.type in ("cuda", "cpu"))
