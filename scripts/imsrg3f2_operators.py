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

The difference of the two files is the effect of the tensor factorized terms.

``--omega-scheme split`` keeps every Omega instead (no hunter-gatherer, a new Omega whenever ||Omega|| exceeds
omega_norm_max) and adds the split-Omega cross terms [Omega_a, [Omega_b, F_b]_3b] (solver/bch.py) in the flow and
in every transformation; ``--cross-threshold`` skips the pairs with ||Omega_a|| ||Omega_b|| ||F_b|| below it.  Output: <base>.snt (H, normal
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
    ap.add_argument("--custom-valence", default="",
                    help="custom_valence_space (imsrg++ syntax, e.g. O16,p0d5,p0d3,...); --valence is then a label")
    ap.add_argument("--no2b-precision", choices=("single", "half"), default="single",
                    help="precision of the NO2B file (half: the NO2B_half_... files)")
    ap.add_argument("--domega", type=float, default=None,
                    help="norm_domega of the Magnus step (imsrg++ domega; default: the solver's 0.1)")
    ap.add_argument("--sm-nucleus", default="",
                    help="after the run: shell-model expectation values of the scalar operators (pyimsrg.shellmodel)")
    ap.add_argument("--sm-states", default="0+1", help="states of --sm-nucleus (KSHELL syntax)")
    ap.add_argument("--isospin-average-ops", action="store_true",
                    help="write scalar operators as imsrg++ (WriteTokyo mode 'op': each proton-neutron element "
                         "averaged with its charge-exchanged partner); default: the elements as computed")
    ap.add_argument("--omega-scheme", choices=("hunter-gatherer", "split"), default="hunter-gatherer",
                    help="hunter-gatherer (imsrg_3f2.py) or split Omegas with the cross terms")
    ap.add_argument("--cross-terms", choices=("auto", "on", "off"), default="auto",
                    help="split-Omega cross terms [Omega_a, [Omega_b, F_b]_3b]; auto: on for the split scheme only")
    ap.add_argument("--cross-threshold", type=float, default=0.0,
                    help="skip the cross terms with ||Omega_a|| ||Omega_b|| ||F_b|| below this (0: all)")
    a = ap.parse_args(argv)
    cross = a.cross_terms == "on" or (a.cross_terms == "auto" and a.omega_scheme == "split")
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
                    f"valence_space={a.valence}", f"A={a.A}"]
                   + ([f"custom_valence_space={a.custom_valence}"] if a.custom_valence else []))
    ms = build_modelspace(p)
    log(repr(ms))
    scheme = "" if a.omega_scheme == "hunter-gatherer" else ("_split" if cross else "_split_nocross")
    base = os.path.join(a.out, f"{a.valence}_{a.reference}_{a.label}_hw{a.hw:g}_e{a.emax}_E{a.e3max}_imsrg3f2{scheme}")
    os.makedirs(a.out, exist_ok=True)

    t = time.time()
    Hbare = Operator(ms, 0, 0, 0, 2)
    read_me2j(a.f2, Hbare, e1, e2, l2)
    threebody = None
    if a.f3 != "none":
        from pyimsrg.io.no2b import ThreeBodyNO2B
        threebody = ThreeBodyNO2B(ms, a.f3, t1, t2, t3, precision=a.no2b_precision)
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
    s.hunter_gatherer = a.omega_scheme == "hunter-gatherer"
    s.omega_norm_max = a.omega_norm_max
    s.smax = a.smax
    s.set_ds(a.dsmax)
    s.set_dsmax(a.dsmax)
    s.scratch = a.scratch
    if a.domega is not None:
        s.norm_domega = a.domega
    s.set_flowfile(base + ".flow")
    bch.set_use_factorized_correction(True)
    bch.set_use_cross_terms(cross, a.cross_threshold)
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
    s.cross_pairs, s._F_last = [], None        # the flow's (Omega, F) pairs: each transformation builds its own
    if cuda:
        torch.cuda.empty_cache()
    t = time.time()
    Hs = s.transform(HNO)                      # as the toolkit: H(s) again with both intermediates
    lap("H transformation (3f2, both intermediates)", t)
    E0 = Hs.zero
    Hc = do_normal_ordering_core(undo_normal_ordering(Hs))
    write_tokyo(Hc, base + ".snt", "", a.f2, a.f3)
    results = {"emax": a.emax, "E0_reference": E0, "EHF": hf.EHF, "files": [base + ".snt"], "operators": {}}
    results["omega_scheme"] = a.omega_scheme
    results["n_omegas"] = len(s.omegas) + s.n_omega_written
    results["cross_terms"] = {"on": cross, "threshold": a.cross_threshold, **bch.cross_term_counts}
    del Hs, Hc                                  # only the Omegas are needed from here on
    s.H_s = s.H_saved = None
    if cuda:
        torch.cuda.empty_cache()

    scalar_files = []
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
                write_tokyo(Xc, fn, "op" if a.isospin_average_ops else "", a.f2, a.f3)
                scalar_files.append(fn)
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
    results["cross_terms"]["computed_total"] = bch.cross_term_counts["computed"]
    results["cross_terms"]["skipped_total"] = bch.cross_term_counts["skipped"]
    if a.sm_nucleus:
        del s, hf, HNO, ops
        if cuda:
            torch.cuda.empty_cache()
        t = time.time()
        results["shell_model"] = shell_model(base, scalar_files, a.sm_nucleus, a.sm_states)
        lap("shell model", t)
    times["total"] = time.time() - t0
    results["times"] = times
    results["peak_gpu_memory_GB"] = peaks
    with open(base + "_summary.json", "w") as f:
        json.dump(results, f, indent=1)
    log(config.profiler.report())
    log(f"##### total: {times['total']:.1f} s")
    log("IMSRG3F2-DONE")


def shell_model(base, op_files, nucl, states):
    """Expectation values of the scalar operator files in the states of nucl with pyimsrg.shellmodel; for Rp2
    also the point-proton and charge radii (corrections as the driver)."""
    from pyimsrg.physconst import DARWIN_FOLDY, NEUTRON_RCH2, PROTON_RCH2
    from pyimsrg.shellmodel import ShellModel, Snt
    from pyimsrg.shellmodel.model import parse_nucleus
    from pyimsrg.shellmodel.toolkit import evaluate
    sm = ShellModel(base + ".snt", device=config.device)
    st = sm.solve(nucl, states)
    Z, A = parse_nucleus(nucl)
    out = {"nucleus": nucl, "states": {s.label: s.E for s in st}, "operators": {}}
    for s_ in st:
        log(f"   {nucl} {s_.label:8s} E = {s_.E:16.8f}   (dim {s_.basis.dim})")
    for fn in op_files:
        op = Snt(fn, rank_J=0, parity=1, rank_Z=0)
        vals = {}
        for r in evaluate(op, st, st, sm, nucl, nucl):
            if (r[0], r[1], r[2]) != (r[4], r[5], r[6]):
                continue
            v = r[8] + r[9] + r[10]
            label = f"{r[0]}{r[1]}{r[2]}"
            vals[label] = {"zero": r[8], "one": r[9], "two": r[10], "total": v}
            msg = f"   <{nucl} {label}| {os.path.basename(fn)} |{nucl} {label}> = {v:.8f}  (0b {r[8]:.6f} 1b {r[9]:.6f} 2b {r[10]:.6f})"
            if "_Rp2_" in os.path.basename(fn) and v > 0:
                rch2 = v + PROTON_RCH2 + NEUTRON_RCH2 * (A - Z) / Z + DARWIN_FOLDY
                vals[label].update(Rp=v ** 0.5, Rch=rch2 ** 0.5)
                msg += f"   Rp = {v ** 0.5:.5f} fm   Rch = {rch2 ** 0.5:.5f} fm"
            log(msg)
        out["operators"][os.path.basename(fn)] = vals
    return out


if __name__ == "__main__":
    main()
