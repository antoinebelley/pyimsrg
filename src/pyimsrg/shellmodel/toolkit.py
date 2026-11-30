"""kshell_toolkit-compatible interface and the command line of the shell model.

calc_op_exp_vals(fn_snt, Nucl, states_list, fn_op=..., op_rankJ=..., op_rankZ=..., Nucl_daughter=...) returns the
same tuples as kshell_toolkit.calc_op_exp_vals (mode 'all') of mylib_python:
    (J bra, parity bra, n bra, E bra, J ket, parity ket, n ket, E ket, zero, one, two)
with E = eigenvalue + zero-body term of the Hamiltonian file, the plain matrix element for a scalar operator and
the reduced one otherwise; the ket states are those of Nucl, the bra states those of Nucl_daughter.  The
diagonalization runs on `device` (a GPU with device='cuda').

Command line (key=value, as pyimsrg):
    pyimsrg-shell snt=H.snt nucleus=Ca48 states=0+1 [daughter=Ti48 daughter_states=0+1]
                  [ops=GT.snt:0:2,F.snt:0:2 ...] [device=cuda] [output=results.csv]
                  [hw_truncation=2] [ph_truncation=o1_o2_min_max-...]
an operator is path[:rank_J[:rank_Z[:parity]]] (defaults 0, 0, +1).
"""
import csv
import os
import sys
import time

from .model import ShellModel, j_string
from .snt import Snt


def _pairs(sm_bra, sm_ket, Nucl_bra, Nucl_ket, bra_spec, ket_spec, cache):
    def states(sm, nucl, spec):
        key = (id(sm), nucl, spec)
        if key not in cache:
            cache[key] = sm.solve(nucl, spec)
        return cache[key]
    return states(sm_bra, Nucl_bra, bra_spec), states(sm_ket, Nucl_ket, ket_spec)


def evaluate(op, bra_states, ket_states, sm, Nucl_bra, Nucl_ket):
    """Rows (as calc_op_exp_vals) of `op` (a Snt) between all the bra and ket states allowed by its ranks."""
    rows = []
    for b in bra_states:
        for k in ket_states:
            if (1 if b.parity == k.parity else -1) != op.parity:
                continue
            if not (abs(b.J2 - k.J2) <= 2 * op.rank_J <= b.J2 + k.J2):
                continue
            z, o, t = sm.matrix_element(op, b, k)
            rows.append((j_string(b.J2), "+-"[b.parity], b.n, b.E, j_string(k.J2), "+-"[k.parity], k.n, k.E,
                         z, o, t))
    return rows


def calc_op_exp_vals(fn_snt, Nucl, states_list, fn_op=None, op=None, op_rankJ=0, op_rankP=1, op_rankZ=0,
                     Nucl_daughter=None, fn_snt_daughter=None, device="cpu", output_file=None, verbose=False,
                     shell_model=None, hw_truncation=None, ph_truncation=None, **_ignored):
    """Drop-in for kshell_toolkit.calc_op_exp_vals(kshl_dir, ...) without the KSHELL directory (mode 'all'),
    with the same hw_truncation / ph_truncation.

    Pass `shell_model` (a ShellModel of fn_snt, with its truncations) to reuse its bases and diagonalizations
    across calls."""
    if Nucl_daughter is None:
        Nucl_daughter = Nucl
    if op is None:
        op = Snt(fn_op, rank_J=op_rankJ, parity=op_rankP, rank_Z=op_rankZ)
    sm = shell_model or ShellModel(fn_snt, device=device, verbose=verbose, hw_truncation=hw_truncation,
                                   ph_truncation=ph_truncation)
    sm_d = sm if fn_snt_daughter in (None, fn_snt) else ShellModel(fn_snt_daughter, device=device, verbose=verbose)
    if sm_d is not sm:
        raise NotImplementedError("a different Hamiltonian for the daughter is not supported yet")
    cache = getattr(sm, "_state_cache", None)
    if cache is None:
        cache = sm._state_cache = {}
    rows = []
    for bra_spec, ket_spec in states_list:
        bs, ks = _pairs(sm, sm, Nucl_daughter, Nucl, bra_spec, ket_spec, cache)
        rows.extend(evaluate(op, bs, ks, sm, Nucl_daughter, Nucl))
    if output_file:
        _write_csv(output_file, fn_op or getattr(op, "filename", ""), Nucl_daughter, Nucl, rows)
    return rows


_HEADER = ["op_file", "Nucl bra", "J bra", "P bra", "n bra", "Energy bra", "Nucl ket", "J ket", "P ket", "n ket",
           "Energy ket", "Zero", "One", "Two"]


def _write_csv(path, fn_op, Nucl_bra, Nucl_ket, rows):
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(_HEADER)
        for r in rows:
            w.writerow([fn_op, Nucl_bra, *r[0:4], Nucl_ket, *r[4:]])


def _parse_op(item):
    parts = item.split(":")
    path = parts[0]
    rJ = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    rZ = int(parts[2]) if len(parts) > 2 and parts[2] else 0
    rP = parts[3] if len(parts) > 3 and parts[3] else "+"
    rP = -1 if rP in ("-", "-1") else 1
    return path, rJ, rZ, rP


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = {}
    for a in argv:
        if "=" not in a:
            raise SystemExit(f"arguments are key=value (got '{a}'); see the module docstring")
        k, v = a.split("=", 1)
        args[k] = v
    for need in ("snt", "nucleus", "states"):
        if need not in args:
            raise SystemExit(f"missing {need}=")
    device = args.get("device", "cpu")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    sm = ShellModel(args["snt"], device=device, verbose=args.get("verbose", "false").lower() == "true",
                    store_device=args.get("store_device"), hw_truncation=args.get("hw_truncation"),
                    ph_truncation=args.get("ph_truncation"))
    nuc, dau = args["nucleus"], args.get("daughter", args["nucleus"])
    ket_spec = args["states"]
    bra_spec = args.get("daughter_states", ket_spec)
    ket_states = sm.solve(nuc, ket_spec)
    bra_states = ket_states if (dau, bra_spec) == (nuc, ket_spec) else sm.solve(dau, bra_spec)
    print(f"# shell model {args['snt']} on {device}: {time.time() - t0:.1f} s")
    for name, st in ((nuc, ket_states),) + (((dau, bra_states),) if bra_states is not ket_states else ()):
        for s in st:
            print(f"{name:6s} {s.label:8s} E = {s.E:16.8f}  (eigenvalue {s.eigenvalue:16.8f}, dim {s.basis.dim})")
    out = args.get("output")
    for item in [x for x in args.get("ops", "").split(",") if x]:
        path, rJ, rZ, rP = _parse_op(item)
        op = Snt(path, rank_J=rJ, parity=rP, rank_Z=rZ)
        rows = evaluate(op, bra_states, ket_states, sm, dau, nuc)
        print(f"# {os.path.basename(path)} (rank J {rJ}, rank Z {rZ}, parity {'+' if rP > 0 else '-'})")
        print(f"#{'J bra':>6s}{'P':>3s}{'n':>3s}{'E bra':>14s}{'J ket':>7s}{'P':>3s}{'n':>3s}{'E ket':>14s}"
              f"{'zero':>16s}{'one':>16s}{'two':>16s}")
        for r in rows:
            print(f"{r[0]:>7s}{r[1]:>3s}{r[2]:3d}{r[3]:14.6f}{r[4]:>7s}{r[5]:>3s}{r[6]:3d}{r[7]:14.6f}"
                  f"{r[8]:16.8f}{r[9]:16.8f}{r[10]:16.8f}")
        if out:
            _write_csv(out, path, dau, nuc, rows)
    print(f"# total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
