#!/usr/bin/env python
"""Time one IMSRG(2) commutator and one Magnus step at a given emax, on cpu or cuda.

Examples
--------
    python scripts/benchmark.py --emax 4 --device cpu
    python scripts/benchmark.py --emax 12 --device cuda --repeat 3
    python scripts/benchmark.py --emax 6 --2bme H.me2j.gz --file2e1max 18 --file2e2max 36 --file2lmax 18

Without ``--2bme`` the Hamiltonian is a random hermitian scalar operator with HO-like single-particle
energies and the Omega of the Magnus step is a random anti-hermitian operator of norm
``--omega-norm`` (0.2 by default, i.e. close to a typical omega_norm_max=0.25), so that the BCH
transform needs a realistic number of nested commutators.  The numbers are only meant for timing.

Reported: setup time of the first commutator (device tables, index lists), mean time per commutator,
time of one Magnus step (generator + BCH product + BCH transform) with its number of commutators,
the size of one two-body operator and the peak memory (CUDA: torch.cuda.max_memory_allocated;
CPU: maximum resident set size of the process).
"""
import argparse
import resource
import sys
import time

import torch

from pyimsrg import config
from pyimsrg.commutator import commutator
from pyimsrg.modelspace import ModelSpace
from pyimsrg.operator import Operator
from pyimsrg.solver.bch import bch_product, bch_transform
from pyimsrg.solver.generator import Generator


def sync():
    if config.device.type == "cuda":
        torch.cuda.synchronize()


def random_operator(ms, herm, norm):
    """Random scalar operator with the symmetries of imsrg++ storage, scaled to the given norm."""
    op = Operator(ms, herm=herm)
    mask = config.to_device(ms.one_body_mask().astype(float))
    op.one = torch.randn(ms.norbits, ms.norbits, dtype=config.DTYPE, device=config.device) * mask
    op.symmetrize_one_body()
    op.two.data = torch.randn(op.layout.size, dtype=config.DTYPE, device=config.device)
    for ib in range(len(op.layout.blocks)):
        B = op.two.block(ib)
        B.copy_(0.5 * (B + herm * B.T))
    op *= norm / op.norm()
    return op


def random_hamiltonian(ms):
    H = random_operator(ms, 1, 50.0)
    e_ho = config.to_device(ms.hbar_omega * (2 * ms.n + ms.l + 1.5) - 30.0 * ms.occ)
    H.one = H.one + torch.diag(e_ho)
    return H


def hamiltonian_from_file(ms, a):
    from pyimsrg.hartreefock import HartreeFock
    from pyimsrg.io.me2j import read_me2j
    from pyimsrg.observables.basic import trel_op
    H = Operator(ms)
    read_me2j(a.twobme, H, a.file2e1max, a.file2e2max, a.file2lmax)
    H += trel_op(ms)
    hf = HartreeFock(H)
    hf.solve()
    return hf.get_normal_ordered_H()


def peak_memory_gb():
    if config.device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if sys.platform == "darwin" else 1e6)  # bytes on macOS, kB on Linux


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emax", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    ap.add_argument("--reference", default="O16")
    ap.add_argument("--valence", default=None, help="valence space (default: same as reference)")
    ap.add_argument("--hw", type=float, default=16.0)
    ap.add_argument("--repeat", type=int, default=3, help="number of timed commutators")
    ap.add_argument("--omega-norm", type=float, default=0.2)
    ap.add_argument("--ds", type=float, default=0.5, help="dsmax of the Magnus step")
    ap.add_argument("--generator", default="atan")
    ap.add_argument("--skip-magnus", action="store_true")
    ap.add_argument("--profile", action="store_true", help="print the pyimsrg profiler report")
    ap.add_argument("--2bme", dest="twobme", default=None, help="me2j file (default: random Hamiltonian)")
    ap.add_argument("--file2e1max", type=int, default=12)
    ap.add_argument("--file2e2max", type=int, default=24)
    ap.add_argument("--file2lmax", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (default: torch's choice)")
    a = ap.parse_args(argv)

    if a.threads > 0:
        torch.set_num_threads(a.threads)

    config.set_device(a.device)
    config.VERBOSE = False
    torch.manual_seed(a.seed)
    print(f"torch {torch.__version__}  device {config.device}  threads {torch.get_num_threads()}"
          + (f"  ({torch.cuda.get_device_name(config.device)})" if config.device.type == "cuda" else ""))

    t = time.time()
    ms = ModelSpace(a.emax, a.reference, a.valence or a.reference)
    ms.hbar_omega = a.hw
    n_ch = sum(1 for c in ms.channels if c.nkets > 0)
    print(f"model space emax={a.emax}: {ms.norbits} orbits, {n_ch} two-body channels  ({time.time() - t:.2f} s)")

    t = time.time()
    H = hamiltonian_from_file(ms, a) if a.twobme else random_hamiltonian(ms)
    sync()
    print(f"one 2b operator: {H.layout.size:,} elements = {H.layout.size * 8 / 1e9:.3f} GB  "
          f"(Hamiltonian ready in {time.time() - t:.2f} s)")

    gen = Generator(a.generator)
    eta = H.same_kind(herm=-1)
    t = time.time()
    gen.update(H, eta)
    sync()
    print(f"generator ({a.generator}) update: {time.time() - t:.3f} s")

    t = time.time()
    commutator(eta, H)
    sync()
    t_first = time.time() - t
    t = time.time()
    for _ in range(a.repeat):
        commutator(eta, H)
    sync()
    t_comm = (time.time() - t) / max(a.repeat, 1)
    print(f"commutator [eta, H]: first call {t_first:.3f} s (includes table setup), "
          f"then {t_comm:.3f} s per commutator (mean of {a.repeat})")

    if not a.skip_magnus:
        omega = random_operator(ms, -1, a.omega_norm)
        n0 = config.profiler.counter["N_Commutators"]
        t = time.time()
        gen.update(H, eta)
        eta *= min(0.1 / max(eta.norm(), 1e-12), a.ds)   # adaptive step: ||eta ds|| <= domega = 0.1
        omega = bch_product(eta, omega)
        Hs = bch_transform(H, omega)
        sync()
        t_step = time.time() - t
        ncomm = config.profiler.counter["N_Commutators"] - n0
        print(f"Magnus step (generator + BCH product + BCH transform): {t_step:.3f} s, {ncomm} commutators, "
              f"E0 = {Hs.zero:.6f}")

    print(f"peak memory: {peak_memory_gb():.2f} GB")
    if a.profile:
        print(config.profiler.report())


if __name__ == "__main__":
    main()
