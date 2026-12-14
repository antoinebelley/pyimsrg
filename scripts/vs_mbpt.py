#!/usr/bin/env python
"""Valence-space MBPT to 4th order in the perturbative Magnus expansion (solver/mbpt.py), and optionally the
VS-IMSRG(2) from the same Hartree-Fock Hamiltonian for comparison.

The VS-MBPT part is the VS-MBPT.py script for the imsrg++ Python bindings (approx = imsrg2), on pyimsrg's
native API: same steps, same .snt files ({valence}_{ref}_{LECs}_hw{hw}_e{emax}_e3b{emax}_PT{n}_imsrg2.snt
for H, ..._PT{n}_imsrg2_{op}.snt for the operators), normal ordered w.r.t. the core.  With --imsrg the
Magnus VS-IMSRG(2) of imsrg_toolkit (atan core decoupling then shell-model-atan valence decoupling,
Epstein-Nesbet denominators, omega_norm_max 0.25) is run as well and its H and operators are written as
IMSRG_*.snt.  The stage times, energies and peak memory go to <outdir>/results.json.

Example (the defaults of VS-MBPT.py, with the interaction files of the Interactions folder):

    python scripts/vs_mbpt.py --emax 4 --ref Ca48 --valence 0hw-shell \\
        --2bme TwBME-HO_NN-only_N3LO_EM500_srg1.8_hw16_emax14_e2max28_wocoul.me2j.gz 14 28 14 \\
        --3bme NO2B_ThBME_EM1.8_2.0_3NFJmax15_IS_hw16_ms18_36_24.stream.bin 18 36 24 \\
        --hw 16 --lecs EM1820 --operators Rp2 --imsrg --device cuda
"""
import argparse
import json
import os
import resource
import sys
import time

import torch

from pyimsrg import config
from pyimsrg.config import log
from pyimsrg.hartreefock import HartreeFock
from pyimsrg.io.me2j import read_me2j
from pyimsrg.io.shellmodel import write_tensor_tokyo, write_tokyo
from pyimsrg.modelspace import ModelSpace
from pyimsrg.normal_ordering import do_normal_ordering, renormal_order_core
from pyimsrg.observables.basic import trel_op
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.operator import Operator
from pyimsrg.solver.magnus import IMSRGSolver, mp2_energy
from pyimsrg.solver.mbpt import VSMBPT


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--emax", type=int, default=4)
    a.add_argument("--ref", default="Ca48")
    a.add_argument("--valence", default="0hw-shell")
    a.add_argument("--2bme", dest="f2b", nargs=4, metavar=("FILE", "E1MAX", "E2MAX", "LMAX"), required=True)
    a.add_argument("--3bme", dest="f3b", nargs=4, metavar=("FILE", "E1MAX", "E2MAX", "E3MAX"), default=None)
    a.add_argument("--no2b-precision", default="single", choices=("single", "half"))
    a.add_argument("--e3max", type=int, default=None, help="default: min(3 emax, file e3max), as VS-MBPT.py")
    a.add_argument("--hw", type=float, default=16)
    a.add_argument("--lecs", default="EM1820", help="label in the output file names")
    a.add_argument("--order", type=int, default=4, choices=(1, 2, 3, 4))
    a.add_argument("--generator", default="shell-model")
    a.add_argument("--partitioning", default="Moller-Plesset")
    a.add_argument("--freeze-occupations", action="store_true", help="VS-MBPT.py unfreezes them")
    a.add_argument("--operators", default="", help="comma-separated operator names (Rp2,E2,GamowTeller,...)")
    a.add_argument("--imsrg", action="store_true", help="also run the VS-IMSRG(2) for comparison")
    a.add_argument("--outdir", default="output")
    a.add_argument("--scratch", default="", help="scratch directory for the IMSRG Omega files")
    a.add_argument("--device", default=os.environ.get("PYIMSRG_DEVICE", "cpu"))
    a.add_argument("--isospin-average-ops", action="store_true",
                   help="write scalar operators as VS-MBPT.py / imsrg++ (WriteTokyo mode 'op': each proton-neutron "
                        "element averaged with its charge-exchanged partner); default: the elements as computed")
    return a.parse_args(argv)


class Clock:
    def __init__(self):
        self.t0 = time.time()
        self.last = self.t0
        self.times = {}

    def __call__(self, name):
        if config.device.type == "cuda":
            torch.cuda.synchronize()
        now = time.time()
        self.times[name] = round(now - self.last, 2)
        self.last = now
        log(f"##### {name}: {self.times[name]:.1f} s (total {now - self.t0:.1f} s)")


def prepare_operator(ms, hf, name):
    """The operator in the HF basis, normal ordered w.r.t. the reference (as the driver does)."""
    op = operator_from_string(ms, name)
    if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0):
        op.make_not_reduced()
    op = do_normal_ordering(hf.transform_to_hf_basis(op))
    if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0):
        op.make_reduced()
    return op


def write_operator(op, filename, f2, f3, isospin_average=False):
    """Scalar operators: the proton-neutron elements as computed, or (isospin_average, the "op" mode of VS-MBPT.py /
    imsrg++) each averaged with its charge-exchanged partner, which changes charge-asymmetric operators (Rp2)."""
    if op.rank_J == 0 and op.rank_T == 0 and op.parity == 0:
        write_tokyo(op, filename, "op" if isospin_average else "", f2, f3)
    else:
        write_tensor_tokyo(filename, op, f2, f3)


def main(argv=None):
    args = parse_args(argv)
    config.set_device(args.device)
    os.makedirs(args.outdir, exist_ok=True)
    clock = Clock()
    f2, f3 = args.f2b[0], (args.f3b[0] if args.f3b else "none")
    e3max = args.e3max if args.e3max is not None else min(3 * args.emax, int(args.f3b[3]) if args.f3b else 3 * args.emax)
    tag = f"{args.valence}_{args.ref}_{args.lecs}_hw{args.hw:g}_e{args.emax}_e3b{args.emax}"
    out = {"emax": args.emax, "ref": args.ref, "valence": args.valence, "device": str(config.device), "times": clock.times}

    ms = ModelSpace(args.emax, args.ref, args.valence, e3max=e3max, hw=args.hw)
    log(repr(ms))
    H = Operator(ms)
    read_me2j(f2, H, int(args.f2b[1]), int(args.f2b[2]), int(args.f2b[3]))
    clock("read 2N")
    threebody = None
    if args.f3b:
        from pyimsrg.io.no2b import ThreeBodyNO2B
        threebody = ThreeBodyNO2B(ms, f3, int(args.f3b[1]), int(args.f3b[2]), int(args.f3b[3]),
                                  precision=args.no2b_precision)
        clock("read 3N")
    H += trel_op(ms)
    hf = HartreeFock(H, threebody)
    hf.freeze_occupations = args.freeze_occupations
    hf.solve()
    hf.print_spe()
    HNO = hf.get_normal_ordered_H(2)
    del H, threebody
    clock("HF + normal ordering")
    out["EHF"] = HNO.zero
    out["EMP2"] = mp2_energy(HNO)
    ops = [name for name in args.operators.split(",") if name]
    bare_ops = {name: prepare_operator(ms, hf, name) for name in ops}

    # ------------------------------------------------------------------ VS-MBPT
    n0 = config.profiler.counter["N_Commutators"]
    mbpt = VSMBPT(HNO, order=args.order, generator=args.generator, partitioning=args.partitioning)
    mbpt.solve()
    out["mbpt_commutators_H"] = config.profiler.counter["N_Commutators"] - n0
    clock("VS-MBPT H")
    out["mbpt_E0_core"] = {}
    for n, Hn in enumerate(mbpt.iter_hamiltonians(release=True), start=1):
        Hc = renormal_order_core(Hn)
        out["mbpt_E0_core"][f"PT{n}"] = Hc.zero
        write_tokyo(Hc, f"{args.outdir}/{tag}_PT{n}_imsrg2.snt", "", f2, f3)
        del Hn, Hc                    # free them before the next order is formed
    clock("VS-MBPT H written")
    if not args.imsrg:                # HNO is needed again only by the VS-IMSRG
        mbpt.HNO = None
        del HNO
    for name, X0 in bare_ops.items():
        out[f"mbpt_{name}"] = {}
        for n, Xn in enumerate(mbpt.iter_transform(X0)):
            Xc = renormal_order_core(Xn)
            out[f"mbpt_{name}"][f"PT{n}"] = Xc.zero
            write_operator(Xc, f"{args.outdir}/{tag}_PT{n}_imsrg2_{name}.snt", f2, f3, args.isospin_average_ops)
            del Xn, Xc
        clock(f"VS-MBPT {name}")
    out["mbpt_order_times"] = mbpt.times
    del mbpt
    if config.device.type == "cuda":
        out["mbpt_peak_gpu_GB"] = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------ VS-IMSRG(2) for comparison
    if args.imsrg:
        n0 = config.profiler.counter["N_Commutators"]
        solver = IMSRGSolver(HNO)
        solver.scratch = args.scratch
        solver.set_denominator_partitioning("Epstein_Nesbet")
        solver.eta_criterion = 1e-6
        solver.smax = 500
        solver.set_dsmax(0.5)
        solver.set_ds(0.5)
        solver.norm_domega = 0.2
        solver.omega_norm_max = 0.25
        solver.set_generator("atan")
        solver.solve()
        clock("VS-IMSRG core decoupling")
        if ms.valence:
            solver.smax = 1000
            solver.set_generator("shell-model-atan")
            solver.solve()
            clock("VS-IMSRG valence decoupling")
        out["imsrg_commutators_H"] = config.profiler.counter["N_Commutators"] - n0
        out["imsrg_E0"] = solver.H_s.zero
        Hc = renormal_order_core(solver.H_s)
        out["imsrg_E0_core"] = Hc.zero
        write_tokyo(Hc, f"{args.outdir}/IMSRG_{tag}.snt", "", f2, f3)
        for name, X0 in bare_ops.items():
            Xc = renormal_order_core(solver.transform(X0))
            out[f"imsrg_{name}"] = Xc.zero
            write_operator(Xc, f"{args.outdir}/IMSRG_{tag}_{name}.snt", f2, f3, args.isospin_average_ops)
            clock(f"VS-IMSRG {name}")
        solver.cleanup_scratch()
        if config.device.type == "cuda":
            out["imsrg_peak_gpu_GB"] = torch.cuda.max_memory_allocated() / 1e9

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["peak_host_GB"] = rss / (1e9 if sys.platform == "darwin" else 1e6)
    json.dump(out, open(f"{args.outdir}/results.json", "w"), indent=1)
    log(json.dumps(out, indent=1))
    log(config.profiler.report())
    return out


if __name__ == "__main__":
    main()
