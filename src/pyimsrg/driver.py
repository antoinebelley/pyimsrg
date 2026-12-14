"""Main program flow, ported from imsrg++.cc.

``run(params)`` performs: model space -> read interaction -> HF -> normal ordering
-> Magnus IMSRG(2) (core, then valence decoupling) -> re-normal-ordering w.r.t.
the core -> output of the effective interaction -> transformation and output of
the requested operators.
"""
import os
import time
from collections import namedtuple

from . import config
from .config import log
from .hartreefock import HartreeFock
from .io.me2j import read_me2j
from .io.miyagi import cpp_read_ints, read_operator2b_miyagi
from .io.shellmodel import write_nushellx_int, write_nushellx_sps, write_tensor_tokyo, write_tokyo
from .modelspace import ModelSpace
from .normal_ordering import do_normal_ordering, do_normal_ordering_core, undo_normal_ordering
from .observables.basic import trel_op
from .operator import Operator
from .parameters import Parameters
from .physconst import DARWIN_FOLDY, NEUTRON_RCH2, PROTON_RCH2
from .solver.magnus import IMSRGSolver, mp2_energy

UNSUPPORTED_FLAGS = ["imsrg3_at_end", "use_brueckner_bch", "goose_tank",
                     "only_2b_omega", "relativistic_correction"]


def _check_supported(p):
    for f in UNSUPPORTED_FLAGS:
        if p.flag(f):
            raise NotImplementedError(f"Option {f}=true is not supported by pyimsrg (yet)")
    if p.flag("IMSRG3") and p.flag("imsrg3_no_qqq"):      # only acts on the IMSRG(3) terms
        raise NotImplementedError("Option imsrg3_no_qqq=true is not supported by pyimsrg (yet)")
    if p.s["method"] not in ("magnus", "NSmagnus", "HF"):
        raise NotImplementedError(f"method={p.s['method']} is not supported by pyimsrg (supported: magnus, NSmagnus, HF)")
    if p.s["fmt2"] != "me2j":
        raise NotImplementedError("Only fmt2=me2j is supported")
    if p.s["basis"] not in ("HF", "oscillator"):
        raise NotImplementedError("Only basis=HF and basis=oscillator are supported")
    if any(p.i[k] != -1 for k in ("emax_imsrg", "e2max_imsrg", "e3max_imsrg", "emax_3body_imsrg")):
        raise NotImplementedError("emax_imsrg/e2max_imsrg/e3max_imsrg truncations are not supported")
    if p.s["3bme"] != "none" and p.s["3bme_type"] != "no2b":
        raise NotImplementedError("Only 3bme_type=no2b is supported for three-body forces")
    if p.v["OperatorsFromFile"] and p.s["input_op_fmt"] != "miyagi":
        raise NotImplementedError(f"input_op_fmt={p.s['input_op_fmt']} is not supported for OperatorsFromFile "
                                  "(only miyagi)")
    # options that change the result or the output files of imsrg++.cc on otherwise supported paths
    for k in ("OperatorsPT1", "OperatorsRPA", "OperatorsTDA", "SPWF"):
        if p.v[k]:
            raise NotImplementedError(f"{k} is not supported by pyimsrg (yet)")
    unsupported = {"write_omega": p.flag("write_omega"), "occ_file": p.s["occ_file"] not in ("none", ""),
                   "physical_system=atomic": p.s["physical_system"] == "atomic",
                   "valence_file_format=antoine": p.s["valence_file_format"] == "antoine",
                   "OccNat3Cut > 0 (natural orbitals)": p.d["OccNat3Cut"] > 0,
                   "store_3bme_pn": p.flag("store_3bme_pn") and p.s["3bme"] != "none",
                   "hw_trap": p.d["hw_trap"] >= 0, "scratch=/dev/null": "/dev/null" in p.s["scratch"]}
    for k, bad in unsupported.items():
        if bad:
            raise NotImplementedError(f"Option {k} is not supported by pyimsrg (yet)")
    if p.v["pv_interactions"] or p.v["pv_operators"]:
        from .pvflow import METHODS
        if p.s["pv_method"] not in METHODS:
            raise ValueError(f"pv_method={p.s['pv_method']}: expected one of {', '.join(METHODS)}")
        if p.s["pv_solver"] not in ("gmres", "euler"):
            raise ValueError("pv_solver must be gmres or euler")
        if p.s["pv_file_hermiticity"] not in ("anti", "herm"):
            raise ValueError("pv_file_hermiticity must be anti or herm")
        if not p.v["pv_interactions"]:
            raise ValueError("pv_operators needs pv_interactions (the parity-violating interactions)")
        if p.flag("IMSRG3"):
            raise NotImplementedError("The PV-IMSRG stage is only available with IMSRG(2) (IMSRG3=false)")
        if p.s["method"] == "HF":
            raise NotImplementedError("The PV-IMSRG stage needs method=magnus or NSmagnus")
        if p.s["pv_method"] != "split" and p.flag("hunter_gatherer"):
            raise NotImplementedError("pv_method=staged/coupled cannot use hunter_gatherer (as imsrg++)")


OpFromFile = namedtuple("OpFromFile", "opname j t p r file2name file3name")


def _getline_fields(s, delim, n):
    """n successive ``getline(ss, tmp, delim)`` into the same ``tmp``: once the stream is exhausted a call fails
    and leaves ``tmp`` unchanged, so missing fields repeat the last one."""
    out, tmp, pos, eof = [], "", 0, False
    for _ in range(n):
        if not eof:
            k = s.find(delim, pos)
            tmp, pos, eof = (s[pos:], len(s), True) if k < 0 else (s[pos:k], k + 1, False)
        out.append(tmp)
    return out


def parse_ops_from_file(tags):
    """Unpack OperatorsFromFile tags 'OpName^j_t_p_r^/path/to/2bfile^/path/to/3bfile' (imsrg++.cc main).

    A field without digits gives 0; an empty one leaves the uninitialized C++ value, taken as 0 here.
    """
    out = []
    for tag in tags:
        parts = tag.split("^")
        opname = parts[0]
        qn = _getline_fields(parts[1] if len(parts) > 1 else "", "_", 4)
        j, t, par, r = (cpp_read_ints(x, [0])[0] for x in qn)
        f2 = parts[2] if len(parts) > 2 else ""
        f3 = parts[3] if len(parts) > 3 else ""
        log(f"Parsed tag. opname = {opname}  {j} {t} {par} {r}   file2 = {f2}    file3 = {f3}")
        for f in (f2, f3) if f3 else (f2,):
            try:
                open(f, "rb").close()
            except OSError:
                raise FileNotFoundError(f"trouble reading {f} exiting. ") from None
        if r > 2:
            raise NotImplementedError(f"OperatorsFromFile {opname}: three-body operators are not supported")
        out.append(OpFromFile(opname, j, t, par, r, f2, f3))
    return out


def operator_from_file(ms, opff):
    """Operator of one OperatorsFromFile entry (imsrg++.cc magnus branch, input_op_fmt == "miyagi").

    As in imsrg++ only the two-body part of the file is used (``op.TwoBody = optmp.TwoBody``).
    """
    log(f"reading {opff.opname} with {opff.j} {opff.t} {opff.p} {opff.r}  from file {opff.file2name}")
    op = Operator(ms, opff.j, opff.t, opff.p, opff.r)
    if opff.file2name:
        tmp = read_operator2b_miyagi(opff.file2name, ms)
        if (tmp.rank_J, tmp.rank_T, tmp.parity) != (op.rank_J, op.rank_T, op.parity):
            raise ValueError(f"{opff.file2name}: file ranks (J,T,P) = {(tmp.rank_J, tmp.rank_T, tmp.parity)} "
                             f"do not match the tag {opff.opname}^{opff.j}_{opff.t}_{opff.p}_{opff.r}")
        op.two = tmp.two
    return op


def _op_mode(p):
    """write_tokyo mode of the scalar operator files: "" (pn elements as computed) unless isospin_average_ops=true
    asks for the "op" mode of imsrg++.cc, which averages each pn element with its charge-exchanged partner."""
    return "op" if p.flag("isospin_average_ops") else ""


def build_modelspace(p):
    emax = p.i["emax"]
    valence = p.s["valence_space"]
    if p.s["custom_valence_space"]:
        valence = p.s["custom_valence_space"]
    ref = p.s["reference"]
    lmax = p.i["lmax"]
    emax_unocc = p.i["emax_unocc"] if p.i["emax_unocc"] > 0 else None
    if ref == "default":
        ms = ModelSpace(emax, valence, None, lmax=lmax, emax_unocc=emax_unocc)
    else:
        ms = ModelSpace(emax, ref, valence, lmax=lmax, emax_unocc=emax_unocc)
    ms.e3max = p.i["e3max"]
    ms.hbar_omega = p.d["hw"]
    if p.i["A"] > 0:
        ms.set_target_mass(p.i["A"])
    return ms


def run(params=None, **kwargs):
    """Run a calculation. ``params`` is a Parameters object or a list of 'key=value' strings."""
    if not isinstance(params, Parameters):
        params = Parameters(params or [], **kwargs)
    p = params
    config.VERBOSE = p.s["verbose"] != "false"
    config.set_device(p.s["device"])
    from . import devices
    devices.set_storage(p.s["storage_devices"])
    config.profiler.reset()
    log(f"######  pyimsrg  (device = {config.device})")
    log(p.dump())
    _check_supported(p)
    t_start = time.time()

    method = p.s["method"]
    omega_norm_max = p.d["omega_norm_max"]
    if method == "NSmagnus":
        omega_norm_max = 50000.0
        method = "magnus"
    if p.s["custom_valence_space"] and p.s["valence_space"] == "":
        p.s["valence_space"] = "custom"
        p.s["flowfile"] = p.default_flowfile()
        p.s["intfile"] = p.default_intfile()
    opnames = list(p.v["Operators"])
    opsfromfile = parse_ops_from_file(p.v["OperatorsFromFile"])
    scratch = p.s["scratch"]
    if method == "magnus" and scratch:
        os.makedirs(scratch, exist_ok=True)   # IMSRGSolver.new_omega writes there even without Operators

    ms = build_modelspace(p)
    log(repr(ms))
    nsteps = p.i["nsteps"]
    if nsteps < 0:
        nsteps = 2 if len(ms.valence) > 0 else 1

    # ------------------------------------------------------------------ Hamiltonian
    log("Reading interactions...")
    Hbare = Operator(ms, 0, 0, 0, 2)
    if p.s["2bme"] != "none":
        read_me2j(p.s["2bme"], Hbare, p.i["file2e1max"], p.i["file2e2max"], p.i["file2lmax"])
    threebody = None
    if p.s["3bme"] != "none":
        from .io.no2b import ThreeBodyNO2B
        threebody = ThreeBodyNO2B(ms, p.s["3bme"], p.i["file3e1max"], p.i["file3e2max"], p.i["file3e3max"],
                                  precision=p.s["no2b_precision"])
    if p.d["hw_trap"] < 0:
        Hbare += trel_op(ms)
    else:
        raise NotImplementedError("hw_trap is not supported")
    if p.flag("nucleon_mass_correction"):
        from .observables.registry import operator_from_string
        Hbare += operator_from_string(ms, "TrelMassCorrection")
    hwBetaCM = p.d["hwBetaCM"]
    if abs(p.d["BetaCM"]) > 1e-6:
        from .observables.registry import operator_from_string
        if hwBetaCM < 0:  # as imsrg++.cc: only a negative hwBetaCM means the basis frequency
            hwBetaCM = ms.hbar_omega
        Hbare += p.d["BetaCM"] * operator_from_string(ms, f"HCM_{hwBetaCM:g}")

    # ------------------------------------------------------------------ HF
    log("Creating HF")
    hf = HartreeFock(Hbare, threebody)
    hf.freeze_occupations = p.flag("freeze_occupations")
    hf.discard_no2b_from_3n = p.flag("discard_no2b_from_3n")
    if p.s["basis"] == "HF":
        hf.solve()
        log("HF Single particle energies and wave functions:")
        hf.print_spe()
    if method == "HF":
        log(config.profiler.report())
        return {"EHF": hf.EHF}

    if p.s["basis"] == "HF":
        HNO = hf.get_normal_ordered_H(2)
    else:
        HNO = hf.get_normal_ordered_H_oscillator()
    HNO -= p.d["BetaCM"] * 1.5 * hwBetaCM
    log(f"Hbare 0b = {HNO.zero:.8f}")
    emp2 = mp2_energy(HNO)
    log(f"EMP2 = {emp2:.8f}\nTo 2nd order, E = {HNO.zero + emp2:.8f}")
    devices.park(Hbare)        # (with storage devices) the bare H is not used on the compute device any more

    # ------------------------------------------------------------------ IMSRG
    from .commutator import imsrg3
    imsrg3.set_threebody_threshold(p.d["threebody_threshold"])
    if p.flag("IMSRG3"):
        nst = sum(c.nkets for c in imsrg3.get_space(ms).channels)
        log(f"You have chosen IMSRG3. good luck...  (E3max = {ms.e3max}, {nst} three-body states)")
        HNO.allocate_three()                 # zero three-body part in pn storage
    imsrg3.set_use_imsrg3(p.flag("IMSRG3"))
    imsrg3.set_use_imsrg3_n7(p.flag("imsrg3_n7"))
    imsrg3.set_use_imsrg3_mp4(p.flag("imsrg3_mp4"))
    if p.flag("IMSRG3"):
        log("Using IMSRG(3) commutators. This will probably be slow...")
    if p.flag("imsrg3_n7"):
        log("  only including IMSRG3 commutator terms that scale up to n7")
    if p.d["threebody_threshold"] > 1e-12:
        log(f"skipping IMSRG(3) commutator terms if norm of either operator is below {p.d['threebody_threshold']}")
    solver = IMSRGSolver(HNO)
    solver.method = method
    solver.set_denominator_partitioning(p.s["denominator_partitioning"])
    solver.eta_criterion = p.d["eta_criterion"]
    solver.hunter_gatherer = p.flag("hunter_gatherer")
    smax = p.d["smax"]
    solver.smax = smax
    solver.set_flowfile(p.s["flowfile"])
    ds_0, dsmax = p.d["ds_0"], p.d["dsmax"]
    solver.set_ds(ds_0)
    solver.set_dsmax(dsmax)
    solver.generator.denominator_delta = p.d["denominator_delta"]
    solver.norm_domega = p.d["domega"]
    solver.omega_norm_max = omega_norm_max
    solver.scratch = scratch
    if p.s["denominator_delta_orbit"] != "none":
        orb = p.s["denominator_delta_orbit"]
        solver.generator.denominator_delta_index = -12345 if orb == "all" else ms.get_orbit_index_from_string(orb)

    core_gen = p.s["core_generator"]
    val_gen = p.s["valence_generator"]
    solver.set_generator(core_gen)
    if ("imaginary" in core_gen or "wegner" in core_gen) and ds_0 > 1e-2:
        ds_0, dsmax = 1e-4, 1e-2
        solver.set_ds(ds_0)
        solver.set_dsmax(dsmax)
    solver.solve()
    if p.flag("IMSRG3"):
        log(f"Norm of 3-body = {solver.H_s.three_body_norm()}")
    dE_triples = None
    if p.flag("perturbative_triples") and method == "magnus":
        dE_triples = solver.calculate_perturbative_triples()
        log(f"Perturbative triples:  {dE_triples:16.8f} -> {solver.H_s.zero + dE_triples:.8f}")

    reference = p.s["reference"]
    valence_space = p.s["custom_valence_space"] or p.s["valence_space"]
    if nsteps > 1 and valence_space != reference:
        smax *= 2
        solver.set_generator(val_gen)
        log(f"Setting generator to {val_gen}")
        if ("imaginary" in val_gen or "wegner" in val_gen) and ds_0 > 1e-2:
            ds_0, dsmax = 1e-4, 1e-2
            solver.set_ds(ds_0)
            solver.set_dsmax(dsmax)
        solver.smax = smax
        solver.solve()

    # ------------------------------------------------------------------ re-normal-order w.r.t. the core
    renormal_order = False
    if len(ms.valence) > 0:
        renormal_order = len(ms.holes) != len(ms.core)
        if not renormal_order:
            for c in ms.core:
                if c not in ms.holes or abs(1 - ms.occ[c]) > 1e-6:
                    renormal_order = True
                    break

    # ------------------------------------------------------------------ parity-violating observables
    intfile = p.s["intfile"]
    pv_summary, pv_written, pv_partners = None, [], []
    if p.v["pv_interactions"]:
        from .pvflow import driver_stage
        log("PV-IMSRG: parity-violating interactions " + ", ".join(p.v["pv_interactions"])
            + f" (method {p.s['pv_method']}), observables " + ", ".join(p.v["pv_operators"]))
        pv_summary, pv_written, pv_partners = driver_stage(p, ms, hf, solver, HNO, renormal_order, intfile,
                                                           write_tensor_tokyo, write_tokyo)

    if renormal_order:
        log(f"Undoing NO wrt A={ms.Aref} Z={ms.Zref}")
        H = undo_normal_ordering(solver.H_s)
        H = do_normal_ordering_core(H)
        solver.H_s = H

    results = {"E0": solver.H_s.zero, "EHF": hf.EHF}
    if pv_summary is not None:
        results["pv"] = pv_summary
    if dE_triples is not None:
        results["E_triples"] = dE_triples
    if len(ms.valence) > 0:
        log(f"Writing files: {intfile}")
        if p.s["valence_file_format"] == "tokyo":
            write_tokyo(solver.H_s, intfile + ".snt", "", p.s["2bme"], p.s["3bme"])
        else:
            write_nushellx_int(solver.H_s, intfile + ".int", "int", p.s["2bme"], p.s["3bme"])
            write_nushellx_sps(solver.H_s, intfile + ".sp")
    else:
        log(f"Core Energy = {solver.H_s.zero:.6f}")
    devices.park(solver.H_s)   # (with storage devices) keep the compute device for the operator transformations

    # ------------------------------------------------------------------ operators
    written_ops = []            # (.snt file, rank_J, rank_T, parity 0/1) for the shell-model step
    opnames += [opff.opname + "_FROMFILE" for opff in opsfromfile]
    if opnames:
        from .observables.registry import operator_from_string
        log("transforming operators")
        results["operators"] = {}
        count_from_file = 0
        for i, opname in enumerate(opnames):
            log(f"{i}: {opname} ")
            if "_FROMFILE" in opname:
                opff = opsfromfile[count_from_file]
                op = operator_from_file(ms, opff)
                count_from_file += 1
                opname = opff.opname
            else:
                op = operator_from_string(ms, opname)
            if p.flag("write_HO_ops"):
                op = _write_tensor_debug(op, intfile + opnames[i] + "_HO", p)
            if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0):
                op.make_not_reduced()
            if p.s["basis"] == "HF" and opname != "OccRef":  # imsrg++.cc magnus branch keeps OccRef in the HO basis
                op = hf.transform_to_hf_basis(op)
            op = do_normal_ordering(op)
            log(f"   HF: {op.zero}")
            if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0):
                op.make_reduced()
            if p.flag("write_HF_ops"):
                op = _write_tensor_debug(op, intfile + opnames[i] + "_HF", p)
            op = solver.transform(devices.park(op))
            if renormal_order:
                op = do_normal_ordering_core(undo_normal_ordering(op))
            log(f"   IMSRG: {op.zero}")
            results["operators"][opname] = op.zero
            if opname == "Rp2" and op.zero > 0:
                Z, A = ms.target_Z, ms.target_mass
                log(f" IMSRG point proton radius = {op.zero ** 0.5}")
                log(f" IMSRG charge radius = {(op.zero + PROTON_RCH2 + NEUTRON_RCH2 * (A - Z) / Z + DARWIN_FOLDY) ** 0.5}")
            if op.rank_J + op.rank_T + op.parity < 1:
                if p.s["valence_file_format"] == "tokyo":
                    write_tokyo(op, intfile + opname + ".snt", _op_mode(p), p.s["2bme"], p.s["3bme"])
                    written_ops.append((intfile + opname + ".snt", 0, 0, 0))
                else:
                    write_nushellx_int(op, intfile + opname + ".int", "op", p.s["2bme"], p.s["3bme"])
            else:
                if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0) and not op.reduced:
                    op.make_reduced()
                if p.s["valence_file_format"] == "tokyo":
                    write_tensor_tokyo(intfile + opname + "_2b.snt", op, p.s["2bme"], p.s["3bme"])
                    written_ops.append((intfile + opname + "_2b.snt", op.rank_J, op.rank_T, op.parity))
                else:
                    raise NotImplementedError("Tensor operators in NuShellX format are not supported; use tokyo")
    if p.s["sm_states"]:
        if not (len(ms.valence) > 0 and p.s["valence_file_format"] == "tokyo"):
            raise ValueError("sm_states needs a valence space and valence_file_format=tokyo")
        results["shell_model"] = run_shell_model(p, intfile + ".snt", written_ops + pv_written, ms)
        if pv_partners:
            from .pvflow import shell_model_summary
            out = p.s["pv_output"] if p.s["pv_output"] != "default" else intfile + "_pv.csv"
            results["pv_shell_model"] = shell_model_summary(results["shell_model"], pv_partners, out)
    solver.cleanup_scratch()
    log(config.profiler.report())
    log(f"Total time: {time.time() - t_start:.2f} s")
    return results


def run_shell_model(p, fn_snt, ops, ms):
    """Diagonalize the valence-space Hamiltonian just written (pyimsrg.shellmodel, on the run's device) and
    evaluate the operators written by the run: rank_T = 0 ones within each nucleus, the others between the
    nucleus (ket) and the daughter (bra) when their proton numbers differ by rank_T.  Rows as
    kshell_toolkit.calc_op_exp_vals, also written to sm_output (default: <intfile>_shell_model.csv)."""
    from .shellmodel import ShellModel, Snt
    from .shellmodel.model import _ELEMENTS, parse_nucleus
    from .shellmodel.toolkit import _write_csv, evaluate
    nucl = p.s["sm_nucleus"]
    if nucl == "default":
        nucl = f"{_ELEMENTS[int(ms.target_Z)]}{int(ms.target_mass)}"
    dau = nucl if p.s["sm_daughter"] == "default" else p.s["sm_daughter"]
    spec = p.s["sm_states"]
    dspec = spec if p.s["sm_daughter_states"] == "default" else p.s["sm_daughter_states"]
    sdev = None if p.s["sm_store_device"] == "default" else p.s["sm_store_device"]
    out = p.s["sm_output"]
    if out == "default":
        out = p.s["intfile"] + "_shell_model.csv"
    t0 = time.time()
    hw = None if p.s["sm_hw_truncation"] == "none" else p.s["sm_hw_truncation"]
    ph = None if p.s["sm_ph_truncation"] == "none" else p.s["sm_ph_truncation"]
    sm = ShellModel(fn_snt, device=config.device, store_device=sdev, hw_truncation=hw, ph_truncation=ph)
    states = {nucl: sm.solve(nucl, spec)}
    if dau != nucl:
        states[dau] = sm.solve(dau, dspec)
    log(f"Shell model ({fn_snt}, {config.device}): {time.time() - t0:.1f} s")
    res = {"states": {}, "operators": {}}
    for name, st in states.items():
        for s in st:
            log(f"   {name} {s.label:8s} E = {s.E:16.8f}   (dim {s.basis.dim})")
            res["states"][(name, s.label)] = s.E
    Zn, Zd = parse_nucleus(nucl)[0], parse_nucleus(dau)[0]
    for path, rJ, rT, par in ops:
        op = Snt(path, rank_J=rJ, parity=-1 if par else 1, rank_Z=rT)
        pairs = [(n, n) for n in states] if rT == 0 else ([(dau, nucl)] if abs(Zd - Zn) == rT else [])
        for b, k in pairs:
            rows = evaluate(op, states[b], states[k], sm, b, k)
            res["operators"][(os.path.basename(path), b, k)] = rows
            for r in rows:
                log(f"   {os.path.basename(path)}  <{b} {r[0]}{r[1]}{r[2]}| |{k} {r[4]}{r[5]}{r[6]}>  "
                    f"zero {r[8]:.8f} one {r[9]:.8f} two {r[10]:.8f}")
            _write_csv(out, path, b, k, rows)
    log(f"Shell model done: {time.time() - t0:.1f} s, results in {out}")
    return res


def _write_tensor_debug(op, base, p):
    """write_HO_ops / write_HF_ops block of imsrg++.cc: write the operator normal ordered w.r.t. the core.

    imsrg++ discards the result of ``op.UndoNormalOrderingCore()``, so it goes on with the core-normal-ordered
    operator, which is returned.  ``MakeReduced()`` also reduces a scalar operator: it is written reduced, and
    imsrg++ later aborts ("Adding operators that aren't both reduced"); here the scalar is returned unchanged.
    """
    tmp = op.copy()
    if tmp.reduced and tmp.rank_J == 0:
        tmp.make_not_reduced()
    tmp = do_normal_ordering_core(tmp)
    if tmp.rank_J == 0:
        tmp.make_reduced()
    write_tensor_tokyo(base + "_2b.snt", tmp, p.s["2bme"], p.s["3bme"])
    if op.rank_J == 0 and op.rank_T == 0 and op.parity == 0:
        log("WARNING: imsrg++ aborts for a scalar operator with write_HO_ops/write_HF_ops; continuing with it unchanged")
        return op
    return tmp
