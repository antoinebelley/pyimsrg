#!/usr/bin/env python
"""Where does the GPU memory of an IMSRG(2) step go?  Records every CUDA allocation with its Python stack
(torch.cuda.memory._record_memory_history), replays the trace to find the peak, and prints the memory alive at
the peak grouped by the innermost pyimsrg source line, split into "cached" (allocated before the measured phase
and still alive) and "transient".

    python scripts/profile_memory.py --emax 12 --mode scalar      # one Magnus step (generator, BCH product, transform)
    python scripts/profile_memory.py --emax 12 --mode tensor --op GamowTeller   # bch_transform of a tensor operator
"""
import argparse
import collections
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import random_hamiltonian, random_operator  # noqa: E402

from pyimsrg import config  # noqa: E402
from pyimsrg.commutator import commutator  # noqa: E402
from pyimsrg.modelspace import ModelSpace  # noqa: E402
from pyimsrg.observables.registry import operator_from_string  # noqa: E402
from pyimsrg.solver.bch import bch_product, bch_transform  # noqa: E402
from pyimsrg.solver.generator import Generator  # noqa: E402


def site(frames):
    for f in frames:
        fn = f.get("filename", "")
        if "pyimsrg" in fn and "profile_memory" not in fn:
            return f"{fn.split('pyimsrg/')[-1]}:{f.get('line')} {f.get('name')}"
    return "(other)"


def live_blocks(snap):
    """{address: (size, site)} of the allocated blocks of a snapshot (device of the computation)."""
    dev = config.device.index or 0
    out = {}
    for seg in snap["segments"]:
        if seg.get("device", dev) != dev:
            continue
        addr = seg["address"]
        for b in seg["blocks"]:
            if b["state"] == "active_allocated":
                out[addr] = (b["size"], site(b.get("frames", [])))
            addr += b["size"]
    return out


def analyse(cached, trace, top=25):
    """Replay the trace of the measured phase on top of the cached blocks; live set at the peak by site."""
    def replay(stop=None):
        live = {a: (s, w, True) for a, (s, w) in cached.items()}
        cur = sum(s for s, _, _ in live.values())
        peak, peak_i = cur, -1
        for i, ev in enumerate(trace):
            if stop is not None and i > stop:
                break
            if ev["action"] == "alloc":
                live[ev["addr"]] = (ev["size"], site(ev.get("frames", [])), False)
                cur += ev["size"]
                if cur > peak:
                    peak, peak_i = cur, i
            elif ev["action"] == "free_completed" and ev["addr"] in live:
                cur -= live.pop(ev["addr"])[0]
        return live, peak, peak_i
    _, peak, peak_i = replay()
    live, _, _ = replay(peak_i)
    groups = collections.defaultdict(lambda: [0, 0, 0])
    for size, where, was_cached in live.values():
        g = groups[where]
        g[0 if was_cached else 1] += size
        g[2] += 1
    print(f"peak: {peak / 2**30:.2f} GB (cached before the phase {sum(s for s, _ in cached.values()) / 2**30:.2f} GB; "
          f"event {peak_i} of {len(trace)})")
    print(f"{'site':<84s} {'cached GB':>10s} {'transient GB':>13s} {'#':>6s}")
    for where, (c, t, n) in sorted(groups.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:top]:
        print(f"{where[:84]:<84s} {c / 2**30:10.2f} {t / 2**30:13.2f} {n:6d}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emax", type=int, required=True)
    ap.add_argument("--mode", choices=("scalar", "tensor"), default="scalar")
    ap.add_argument("--op", default="GamowTeller")
    ap.add_argument("--reference", default="O16")
    ap.add_argument("--valence", default=None)
    a = ap.parse_args(argv)
    config.set_device("cuda")
    torch.manual_seed(0)
    ms = ModelSpace(a.emax, a.reference, a.valence or a.reference)
    ms.hbar_omega = 16.0
    H = random_hamiltonian(ms)
    omega = random_operator(ms, -1, 0.2)
    torch.cuda.memory._record_memory_history(max_entries=4_000_000)
    t0 = time.time()

    def mark():
        """Cached blocks after the warm-up; restart the trace for the measured phase."""
        torch.cuda.synchronize()
        live = live_blocks(torch.cuda.memory._snapshot())
        torch.cuda.memory._record_memory_history(enabled=None)
        torch.cuda.memory._record_memory_history(max_entries=4_000_000)
        return live
    if a.mode == "scalar":
        commutator(omega, H)                      # caches
        cached = mark()
        eta = H.same_kind(herm=-1)
        g = Generator("white")
        g.update(H, eta)
        eta *= 0.1
        omega = bch_product(eta, omega)
        Hs = bch_transform(H, omega)
        what = f"Magnus step, ||H(s)|| = {Hs.norm():.4f}"
    else:
        X = operator_from_string(ms, a.op)
        X.two.data = 0.01 * torch.randn_like(X.two.data)
        commutator(omega, X)
        cached = mark()
        Xs = bch_transform(X, omega)
        what = f"bch_transform of {a.op}, ||X(s)|| = {Xs.norm():.4f}"
    torch.cuda.synchronize()
    snap = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    op_gb = H.two.data.numel() * 8 / 2**30
    print(f"emax {a.emax} {a.mode}: {what} in {time.time() - t0:.1f} s; one scalar 2b operator {op_gb:.2f} GB; "
          f"max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    analyse(cached, snap["device_traces"][config.device.index or 0])


if __name__ == "__main__":
    main()
