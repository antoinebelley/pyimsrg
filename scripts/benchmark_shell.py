#!/usr/bin/env python
"""Time the shell model (pyimsrg.shellmodel) on cpu or cuda.

Examples
--------
    python scripts/benchmark_shell.py --snt gxpf1a.snt --nucleus Ti48 --states 0+1 --device cuda
    python scripts/benchmark_shell.py --snt jun45.snt --nucleus Ge76 --states 0+1 --device cuda --store-device cpu

Reported: M-scheme dimension and blocks, the setup of the Hamiltonian plan (species maps and index tensors,
first application), the mean time of one H application, of one J^2 application and of one J projection, the
diagonalization (time, number of H applications) with its energies, and the peak memory
(CUDA: torch.cuda.max_memory_allocated; CPU: maximum resident set size).
"""
import argparse
import resource
import sys
import time

import torch

from pyimsrg.shellmodel import ShellModel, parse_states
from pyimsrg.shellmodel.lanczos import random_start


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snt", required=True)
    ap.add_argument("--nucleus", required=True)
    ap.add_argument("--states", default="0+1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--store-device", default=None, help="where the Lanczos vectors live (default: --device)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-solve", action="store_true", help="only time the operator applications")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    sm = ShellModel(a.snt, device=dev, store_device=a.store_device, verbose=True)
    Zv, Nv = sm.valence(a.nucleus)
    J2, par, n = parse_states(a.states)[0]
    M2 = J2 if J2 is not None else (Zv + Nv) % 2
    t = time.time()
    b = sm.basis(Zv, Nv, M2, par)
    print(f"{a.nucleus} ({Zv} p, {Nv} n valence) 2M={M2} parity {'+-'[par]}: dim {b.dim:,}, {len(b.blocks)} blocks, "
          f"basis {time.time() - t:.1f} s", flush=True)
    x = random_start(b.dim, dev)
    t = time.time()
    sm.apply_H(b, x)
    _sync(dev)
    print(f"H plan setup + first application: {time.time() - t:.1f} s", flush=True)
    t = time.time()
    for _ in range(a.repeat):
        sm.apply_H(b, x)
    _sync(dev)
    tH = (time.time() - t) / a.repeat
    sm.apply_J2(b, x)
    _sync(dev)
    t = time.time()
    for _ in range(a.repeat):
        sm.apply_J2(b, x)
    _sync(dev)
    tJ = (time.time() - t) / a.repeat
    msg = f"H: {tH:.3f} s   J^2: {tJ:.3f} s"
    if J2 is not None:
        P = sm.projector(b, J2)
        t = time.time()
        P(x)
        _sync(dev)
        msg += f"   J projection (2Jmax={sm.max_M2(Zv, Nv)}): {time.time() - t:.3f} s"
    print(msg, flush=True)
    if not a.no_solve:
        t = time.time()
        st = sm.solve(a.nucleus, a.states)
        _sync(dev)
        print(f"solve {a.states}: {time.time() - t:.1f} s", flush=True)
        for s in st:
            print(f"   {s.label:8s} E = {s.E:.8f}  (eigenvalue {s.eigenvalue:.8f})")
    if dev.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GB")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = rss / 2**30 if sys.platform == "darwin" else rss / 2**20
    print(f"peak host memory (max RSS) {rss:.2f} GB")


if __name__ == "__main__":
    main()
