#!/usr/bin/env python
"""VS-IMSRG(3f2) of a nucleus and its operators, with the settings of imsrg_3f2.py, and the
factorized correction also for tensor and isospin-changing operators.

The flow is that of imsrg_3f2.py: hunter-gatherer, omega_norm_max = 0.1, eta_criterion 0.1, denominator delta 30
on all orbits, BetaCM 3, BCH factorized correction with one-body intermediates during the flow (atan core
decoupling with smax 100, shell-model-atan valence decoupling with smax 200), both intermediates for the final
transformation of H (the perturbative triples, which only shift E0, are not computed).  Each operator is then
transformed twice with the same Omega:

* ``3f2``:   with the factorized correction (both intermediates), for scalars and tensors alike (pyimsrg's
             tensor factorized double commutators, commutator/factorized_tensor.py);
* ``2tens``: as the toolkit does for rank_J > 0 operators (factorized correction off), i.e. the IMSRG(2)
             transformation with the IMSRG(3f2) Omega.

The difference of the two files is the effect of the tensor factorized terms.  Output: <base>.snt (H, normal
ordered w.r.t. the core) and <base>_<op>_3f2.snt / <base>_<op>_2tens.snt, plus a timing summary.

    python scripts/imsrg3f2_operators.py --emax 6 --ops GamowTeller --out results/ --device cuda \\
        --2bme ...me2j.gz --3bme ...stream.bin
"""
import argparse
import json
import os
import time

from pyimsrg import config
from pyimsrg.commutator import factorized
from pyimsrg.config import log
from pyimsrg.driver import build_modelspace
from pyimsrg.hartreefock import HartreeFock
from pyimsrg.io.me2j import read_me2j
from pyimsrg.io.shellmodel import write_tensor_tokyo, write_tokyo
from pyimsrg.normal_ordering import do_normal_ordering, do_normal_ordering_core, undo_normal_ordering
from pyimsrg.observables.basic import trel_op
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.operator import Operator
from pyimsrg.parameters import Parameters
from pyimsrg.solver import bch
from pyimsrg.solver.magnus import IMSRGSolver, mp2_energy


def _needs_red(op):
    return op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emax", type=int, required=True)
    ap.add_argument("--e3max", type=int, default=None, help="default min(3 emax, 24)")
    ap.add_argument("--hw", type=float, default=16.0)
    ap.add_argument("--reference", default="Ca48")
    ap.add_argument("--valence", default="fp-shell")
    ap.add_argument("--A", type=int, default=48)
    ap.add_argument("--2bme", dest="f2", required=True)
    ap.add_argument("--3bme", dest="f3", default="none")
    ap.add_argument("--file2", default="18,36,18", help="file2e1max,file2e2max,file2lmax")
    ap.add_argument("--file3", default="18,36,24", help="file3e1max,file3e2max,file3e3max")
    ap.add_argument("--ops", default="GamowTeller", help="comma-separated OperatorFromString names")
    ap.add_argument("--core-generator", default="atan")
    ap.add_argument("--valence-generator", default="shell-model-atan")
    ap.add_argument("--smax", type=float, default=100.0, help="core decoupling; the valence decoupling uses 2 smax")
    ap.add_argument("--dsmax", type=float, default=0.5)
    ap.add_argument("--omega-norm-max", type=float, default=0.1)
    ap.add_argument("--eta-criterion", type=float, default=0.1)
    ap.add_argument("--denominator-delta", type=float, default=30.0, help="on all orbits")
    ap.add_argument("--betacm", type=float, default=3.0)
    ap.add_argument("--scratch", default="")
    ap.add_argument("--out", default=".")
    ap.add_argument("--label", default="EM1820")
    ap.add_argument("--device", default=os.environ.get("PYIMSRG_DEVICE", "auto"))
    ap.add_argument("--storage", default=os.environ.get("PYIMSRG_STORAGE", "auto"),
                    help="devices for the large 3f2 intermediates: auto (the other GPUs), none, cpu, cuda:1,...")
    ap.add_argument("--force-storage", action="store_true", help="test: every pooled buffer on the first storage device")
    a = ap.parse_args(argv)
    if a.e3max is None:
        a.e3max = min(3 * a.emax, 24)
    config.set_device(a.device)
    from pyimsrg import devices
    devices.set_storage(a.storage)
    devices.force_storage = a.force_storage
    t0 = time.time()
    times = {}

    import torch
    cuda = config.device.type == "cuda"
    peaks = {}

    def lap(name, t):
        times[name] = time.time() - t
        msg = f"##### {name}: {times[name]:.1f} s"
        if cuda:
            peaks[name] = [torch.cuda.max_memory_allocated(d) / 2**30 for d in [config.device] + devices.storage
                           if d.type == "cuda"]
            msg += "   (peak GPU memory " + " / ".join(f"{x:.1f}" for x in peaks[name]) + " GB)"
            for d in [config.device] + devices.storage:
                if d.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(d)
        log(msg)

    e1, e2, l2 = (int(x) for x in a.file2.split(","))
    t1, t2, t3 = (int(x) for x in a.file3.split(","))
    p = Parameters([f"emax={a.emax}", f"e3max={a.e3max}", f"hw={a.hw}", f"reference={a.reference}",
                    f"valence_space={a.valence}", f"A={a.A}"])
    ms = build_modelspace(p)
    log(repr(ms))
    base = os.path.join(a.out, f"{a.valence}_{a.reference}_{a.label}_hw{a.hw:g}_e{a.emax}_E{a.e3max}_imsrg3f2")
    os.makedirs(a.out, exist_ok=True)

    t = time.time()
    Hbare = Operator(ms, 0, 0, 0, 2)
    read_me2j(a.f2, Hbare, e1, e2, l2)
    threebody = None
    if a.f3 != "none":
        from pyimsrg.io.no2b import ThreeBodyNO2B
        threebody = ThreeBodyNO2B(ms, a.f3, t1, t2, t3, precision="single")
    Hbare += trel_op(ms)
    if a.betacm:
        Hbare += a.betacm * operator_from_string(ms, "HCM")
    lap("interaction files", t)

    t = time.time()
    hf = HartreeFock(Hbare, threebody)
    hf.solve()
    HNO = hf.get_normal_ordered_H(2)
    HNO -= a.betacm * 1.5 * a.hw
    log(f"EHF = {hf.EHF:.8f}   EMP2 = {mp2_energy(HNO):.8f}")
    ops = {}
    for name in a.ops.split(","):
        op = operator_from_string(ms, name)
        if _needs_red(op):
            op.make_not_reduced()
        op = do_normal_ordering(hf.transform_to_hf_basis(op))
        if _needs_red(op):
            op.make_reduced()
        ops[name] = op
    lap("Hartree-Fock", t)

    s = IMSRGSolver(HNO)
    s.method = "magnus"
    s.eta_criterion = a.eta_criterion
    s.generator.denominator_delta = a.denominator_delta
    s.generator.denominator_delta_index = -12345          # all orbits
    s.hunter_gatherer = True
    s.omega_norm_max = a.omega_norm_max
    s.smax = a.smax
    s.set_ds(a.dsmax)
    s.set_dsmax(a.dsmax)
    s.scratch = a.scratch
    s.set_flowfile(base + ".flow")
    bch.set_use_factorized_correction(True)
    factorized.use_1b_intermediates, factorized.use_2b_intermediates = True, False
    t = time.time()
    s.set_generator(a.core_generator)
    s.solve()
    lap("flow: core decoupling", t)
    t = time.time()
    s.smax = 2 * a.smax
    s.set_generator(a.valence_generator)
    s.solve()
    lap("flow: valence-space decoupling", t)

    factorized.use_1b_intermediates = factorized.use_2b_intermediates = True
    t = time.time()
    Hs = s.transform(HNO)                      # as the toolkit: H(s) again with both intermediates
    lap("H transformation (3f2, both intermediates)", t)
    E0 = Hs.zero
    Hc = do_normal_ordering_core(undo_normal_ordering(Hs))
    write_tokyo(Hc, base + ".snt", "", a.f2, a.f3)
    results = {"emax": a.emax, "E0_reference": E0, "EHF": hf.EHF, "files": [base + ".snt"], "operators": {}}
    del Hs, Hc                                  # only the Omegas are needed from here on
    s.H_s = s.H_saved = None
    if cuda:
        torch.cuda.empty_cache()

    for name, op in ops.items():
        for tag, fact in (("3f2", True), ("2tens", False)):
            factorized.use_1b_intermediates = factorized.use_2b_intermediates = fact
            t = time.time()
            X = s.transform(op)
            lap(f"{name} transformation ({tag})", t)
            Xc = do_normal_ordering_core(undo_normal_ordering(X))
            if _needs_red(Xc) and not Xc.reduced:
                Xc.make_reduced()
            fn = f"{base}_{name}_{tag}.snt"
            if Xc.rank_J == 0 and Xc.rank_T == 0 and Xc.parity == 0:
                write_tokyo(Xc, fn, "op", a.f2, a.f3)
            else:
                write_tensor_tokyo(fn, Xc, a.f2, a.f3)
            results["files"].append(fn)
            results["operators"][f"{name}_{tag}"] = {"zero": X.zero, "norm1": Xc.one_body_norm(),
                                                    "norm2": Xc.two_body_norm()}
            log(f"   {name} ({tag}): ||1b|| = {Xc.one_body_norm():.8f}  ||2b|| = {Xc.two_body_norm():.8f}")
            del X, Xc
            if cuda:
                torch.cuda.empty_cache()
    s.cleanup_scratch()
    times["total"] = time.time() - t0
    results["times"] = times
    results["peak_gpu_memory_GB"] = peaks
    with open(base + "_summary.json", "w") as f:
        json.dump(results, f, indent=1)
    log(config.profiler.report())
    log(f"##### total: {times['total']:.1f} s")
    log("IMSRG3F2-DONE")


if __name__ == "__main__":
    main()
