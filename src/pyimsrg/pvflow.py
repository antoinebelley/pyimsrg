"""Parity-violating observables with the IMSRG: the anapole-moment flows of imsrg_toolkit (PvImsrg), for any
parity-violating interaction and any observable.

A parity-odd, rank-0 interaction V (e.g. the DDH or chiral PV potential of NuHamil, read from Miyagi files, or
the P- and T-violating pion exchange ``VPT_...``) is treated to first order.  The unitary transformation is
e^(Omega + Omega_PV), and an observable O (e.g. the anapole moment, parity odd) acquires a part of the opposite
parity, first order in V,

    O_PV = [Omega_PV, O(s)] + ...      (``Anapolepp`` = the parity-even anapole operator of the toolkit)

whose expectation value in the valence-space states (KSHELL or pyimsrg.shellmodel) is the PV observable.

Methods (``pv_method``):

* ``split`` (default; PvImsrg.run_anapole_staged_split): the ordinary IMSRG decouples H; each PV interaction is
  transformed with its Omega, V(s) = e^Omega V e^-Omega, and Omega_PV is found at fixed H(s), to first order:

      Omega_PV += ds * eta_PV(V_eff),   V_eff = V(s) + [Omega_PV, H(s)]

  until ||eta_PV|| < pv_eta_criterion (eta_PV from GeneratorPV, same generator family as the decoupling).  Then
  O_PV = [Omega_PV, O(s)] exactly to first order.  One IMSRG flow serves all the PV interactions, which can be
  split into couplings (h_pi^1, h_rho^0, ...) and recombined linearly.
* ``staged`` (PvImsrg.run_anapole with staged=True): after the ordinary IMSRG, the coupled PV-IMSRG
  (IMSRGSolverPV, core then valence generator) of the pair (H(s), V(s)); observables transformed as pairs.
* ``coupled`` (PvImsrg.run_anapole with staged=False): the coupled PV-IMSRG from the HF Hamiltonian.

Miyagi files are read as imsrg++ does (ReadOperator2b_Miyagi, hermitian) and then made anti-hermitian like the
toolkit (``VPNC.SetAntiHermitian()``), unless ``herm`` says otherwise; ``scale`` multiplies the interaction
(the toolkit uses 1e-7 for the files of the individual DDH couplings).
"""
import math
import os
import time

from .commutator import commutator
from .config import log
from .normal_ordering import do_normal_ordering, do_normal_ordering_core, undo_normal_ordering
from .solver.pv import GeneratorPV, IMSRGSolverPV, pv_partner

METHODS = ("split", "staged", "coupled")

# anapole coupling constant k_A from <J||A_pp||J> (kshell_utils.gen_expvals_script_anapole)
HBARC_TK = 197.327053                   # MeV fm
GF_TK = 1.1663787e-5 * 1e-6 * HBARC_TK ** 3   # G_F in MeV fm^3
ALPHA_TK = 1 / 137.035999084
MP_TK = 938.2720813
ANAPOLE_FACTOR = -2 * math.pi * HBARC_TK * ALPHA_TK / GF_TK * HBARC_TK / MP_TK


def kA_from_reduced(red, J):
    """k_A = -2 pi hbar c alpha / G_F (hbar c / m_p) <J J|A_pp,0|J J> from the reduced <J||A_pp||J> (toolkit)."""
    if J <= 0:
        return 0.0
    return ANAPOLE_FACTOR * J / math.sqrt(J * (J + 1) * (2 * J + 1)) * red


def stretched(red, J, L):
    """<J J|T^L_0|J J> = <J J L 0|J J> / sqrt(2J+1) <J||T^L||J> (Wigner-Eckart convention of imsrg++)."""
    from .angmom.wigner import cg
    if 2 * J < L:
        return 0.0
    return cg(J, J, L, 0, J, J) / math.sqrt(2 * J + 1) * red


# ---------------------------------------------------------------------------------- inputs
def _needs_red(op):
    return op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0)


def parse_interaction_spec(spec):
    """'label:source[:scale[:herm]]' or 'source' -> (label, source, scale, herm); herm in (None, 'anti', 'herm')."""
    parts = spec.split(":")
    if len(parts) == 1:
        src = parts[0]
        base = os.path.basename(src)
        for ext in (".gz", ".me2j", ".txt", ".dat"):
            if base.endswith(ext):
                base = base[: -len(ext)]
        return base, src, 1.0, None
    label, src = parts[0], parts[1]
    scale = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
    herm = parts[3] if len(parts) > 3 and parts[3] else None
    if herm not in (None, "anti", "herm"):
        raise ValueError(f"PV interaction '{spec}': hermiticity must be 'anti' or 'herm'")
    return label, src, scale, herm


def load_interaction(ms, source, scale=1.0, herm=None, file_herm="anti"):
    """The bare PV interaction: an OperatorFromString name (e.g. VPT_a0_a1_a2) or a Miyagi (NuHamil) file.

    Files are read like ReadOperator2b_Miyagi (as a hermitian operator) and then given the hermiticity ``herm``
    (default ``file_herm``, 'anti' as the toolkit); named operators keep theirs unless ``herm`` is given.
    """
    from .observables.registry import operator_from_string
    is_file = os.path.exists(source) or "/" in source or source.endswith((".gz", ".me2j"))
    if is_file:
        from .io.miyagi import read_operator2b_miyagi
        op = read_operator2b_miyagi(source, ms)
        herm = herm or file_herm
    else:
        op = operator_from_string(ms, source)
    if herm is not None:
        op.herm = -1 if herm == "anti" else 1
    if (op.rank_J, op.rank_T, op.parity) != (0, 0, 1):
        raise ValueError(f"PV interaction {source}: expected a rank-0, isoscalar-Tz, parity-odd operator, got "
                         f"(rank_J, rank_T, parity) = {(op.rank_J, op.rank_T, op.parity)}")
    if not op.reduced:
        op.make_reduced()
    if scale != 1.0:
        op *= scale
    return op


def to_hf_normal_ordered(op, hf, basis="HF"):
    """HF basis and normal ordering w.r.t. the reference (PvImsrg.op_HF_NO); parity-odd scalars stay reduced."""
    op = op.copy()
    red = _needs_red(op) and op.reduced
    if red:
        op.make_not_reduced()
    if basis == "HF":
        op = hf.transform_to_hf_basis(op)
    op = do_normal_ordering(op)
    if _needs_red(op):
        op.make_reduced()
    return op


def to_core_normal_ordered(op):
    """Undo the reference normal ordering and normal order w.r.t. the core (PvImsrg.__write_op_to_file__)."""
    op = op.copy()
    red = _needs_red(op)
    if red and op.reduced:
        op.make_not_reduced()
    op = do_normal_ordering_core(undo_normal_ordering(op))
    if red:
        op.make_reduced()
    return op


def partner_name(name, partner):
    """Name of the induced part of observable ``name``: <name>pp (parity even, as Anapolepp) or <name>pm."""
    return name + ("pp" if partner.parity == 0 else "pm")


# ---------------------------------------------------------------------------------- first-order decoupling
class PVLinearSystem:
    """The first-order PV decoupling at fixed H as a linear system.

    Omega_PV lives on the elements set by GeneratorPV (one-body (i, a) pairs, with Omega(a, i) = +-Omega(i, a),
    and the masked two-body elements), stored here as a vector x of their non-reduced values.  The decoupling
    condition eta(V + [Omega, H]) = 0 reads A x = b with

        b = eta(V),   A x = -eta([Omega(x), H]),

    where eta is the linearized generator (eta = g(D) X on those elements: g = 1/D for white, shell-model and the
    atan types, sign(D) for imaginary-time, D for wegner).  The solution does not depend on the generator: it is
    the Omega_PV whose V_eff = V + [Omega_PV, H] has no element in the decoupled classes.  The inner product
    weights make ||x|| the Operator.Norm() of the corresponding reduced operator, so ||b - A x|| = ||eta_PV(V_eff)||,
    the convergence measure of the toolkit loop.
    """

    def __init__(self, H, template, generator="shell-model", partitioning="Epstein_Nesbet"):
        import numpy as np
        import torch
        from . import config, devices
        H = devices.compute(H)
        from .operator import one_body_norm_weights
        self.H = H
        self.template = template
        gen = GeneratorPV(generator)
        gen.set_denominator_partitioning(partitioning)
        f, kind = gen._etafunc()
        gen._prepare(H)
        ms = H.ms
        ti = config.to_index
        self.herm = -1 if template.herm == 1 else 1      # hermiticity of Eta_PV / Omega_PV
        eps = 1e-20                                      # linearization of the eta function: f(eps X, D) / eps

        def lin(D):
            return f(torch.full_like(D, eps), D) / eps
        pairs = gen.pv_pairs(ms, kind)
        self.i1 = ti(np.array([p[0] for p in pairs], dtype=np.int64))
        self.a1 = ti(np.array([p[1] for p in pairs], dtype=np.int64))
        g1 = lin(gen.denom1b(self.i1, self.a1)) if pairs else torch.zeros(0, dtype=config.DTYPE, device=config.device)
        lay = template.layout
        idx, gs, wf = [], [], []
        for ib, M in gen.pv_masks(lay, kind):
            if not M.any():
                continue
            chb, chk = lay.blocks[ib]
            tb, tk = ms.channels[chb], ms.channels[chk]
            r, c = np.nonzero(M)
            nc = lay.shapes[ib][1]
            idx.append(lay.offsets[ib] + r * nc + c)
            D = gen.denom2b(ti(tb.p[r]), ti(tb.q[r]), ti(tk.p[c]), ti(tk.q[c]))
            gs.append(lin(D))
            wf.append(np.full(len(r), 2 * tb.J + 1.0))         # (sqrt(2J+1))^2: reduced / not reduced
        self.idx2 = ti(np.concatenate(idx)) if idx else ti(np.zeros(0, dtype=np.int64))
        g2 = torch.cat(gs) if gs else torch.zeros(0, dtype=config.DTYPE, device=config.device)
        self.g = torch.cat([g1, g2])
        self.n1 = len(pairs)
        # weights: ||Omega_reduced||^2 = sum W x^2
        sq = config.to_device(ms.j2 + 1.0)
        w1 = one_body_norm_weights(ms, template.rank_J, template.rank_T, template.parity)
        W1 = w1[self.i1, self.a1] * sq[self.i1] + w1[self.a1, self.i1] * sq[self.a1]
        w2 = lay.norm_weight_vector(True)[self.idx2] * config.to_device(np.concatenate(wf) if wf else np.zeros(0))
        self.W = torch.cat([W1, w2])
        self.size = len(self.W)

    def extract(self, X):
        """The decoupled-class elements of X (non-reduced values)."""
        import torch
        from . import devices
        X = devices.compute(X)
        Xn = X.copy().make_not_reduced() if X.reduced else X
        return torch.cat([Xn.one[self.i1, self.a1], Xn.two.data[self.idx2]])

    def expand(self, x):
        """Omega_PV (reduced) with the values x."""
        E = self.template.same_kind(herm=self.herm)
        E.erase()
        E.reduced = False
        E.one[self.i1, self.a1] = x[:self.n1]
        E.one[self.a1, self.i1] = self.herm * x[:self.n1]
        E.two.data[self.idx2] = x[self.n1:]
        E.make_reduced()
        return E

    def eta(self, X):
        return self.g * self.extract(X)

    def apply(self, x):
        return -self.eta(commutator(self.expand(x), self.H))

    def norm(self, x):
        import torch
        return float(torch.sqrt(torch.sum(self.W * x * x)))

    def dot(self, x, y):
        import torch
        return float(torch.sum(self.W * x * y))


def _gmres(system, b, tol, max_iter, restart=30, label=""):
    """Restarted GMRES (Arnoldi with twice-iterated Gram-Schmidt, Givens rotations) for system.apply(x) = b, x0 = 0,
    in the weighted inner product of the system.  Returns (x, applications, residual norm)."""
    import torch
    x = torch.zeros_like(b)
    r = b.clone()
    beta = system.norm(r)
    napply = 0
    t0 = time.time()
    while beta > tol and napply < max_iter:
        m = min(restart, max_iter - napply)
        Q = [r / beta]
        Hm = torch.zeros(m + 1, m, dtype=torch.float64)
        cs, sn = torch.zeros(m, dtype=torch.float64), torch.zeros(m, dtype=torch.float64)
        g = torch.zeros(m + 1, dtype=torch.float64)
        g[0] = beta
        k = 0
        for j in range(m):
            w = system.apply(Q[j])
            napply += 1
            for _ in range(2):
                for i in range(j + 1):
                    h = system.dot(w, Q[i])
                    Hm[i, j] += h
                    w = w - h * Q[i]
            hn = system.norm(w)
            Hm[j + 1, j] = hn
            for i in range(j):                          # previous rotations
                a, c = Hm[i, j].item(), Hm[i + 1, j].item()
                Hm[i, j] = cs[i] * a + sn[i] * c
                Hm[i + 1, j] = -sn[i] * a + cs[i] * c
            a, c = Hm[j, j].item(), Hm[j + 1, j].item()
            den = math.hypot(a, c)
            cs[j], sn[j] = (a / den, c / den) if den > 0 else (1.0, 0.0)
            Hm[j, j] = den
            Hm[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            k = j + 1
            res = abs(g[j + 1].item())
            if napply == 1 or napply % 10 == 0 or res < tol:
                log(f"   PV {label} GMRES {napply:4d}  ||eta_PV(V_eff)|| ~ {res:.3e}  ({time.time() - t0:.1f} s)")
            if res < tol or hn <= 1e-300:
                break
            Q.append(w / hn)
        y = torch.linalg.solve_triangular(Hm[:k, :k], g[:k].unsqueeze(1), upper=True).squeeze(1)
        for i in range(k):
            x = x + y[i].item() * Q[i]
        r = b - system.apply(x)
        napply += 1
        beta = system.norm(r)
    return x, napply, beta


def decouple_pv_linear(H, V, generator="shell-model", ds=0.5, eta_criterion=1e-12, max_iter=500,
                       partitioning="Epstein_Nesbet", label="", solver="gmres", restart=30):
    """Omega_PV decoupling V at fixed H, to first order in V.  Returns (Omega_PV, V_eff, iterations, ||eta_PV||).

    ``solver="euler"`` is the loop of PvImsrg.run_anapole_staged_split:

        repeat:  eta_PV = eta(V_eff) (GeneratorPV with the denominators of H);  Omega_PV += ds eta_PV;
                 V_eff = V + [Omega_PV, H];   until ||eta_PV|| < eta_criterion (at most max_iter times)

    It is a Richardson iteration for the linear system of PVLinearSystem and diverges when that system has
    eigenvalues of the wrong sign (near-degenerate valence/excluded configurations).  ``solver="gmres"`` (default)
    solves the same system by GMRES: the same Omega_PV when the loop converges, and a converged one when it does
    not.  Both stop on ||eta_PV(V_eff)|| < eta_criterion (absolute, as the toolkit); max_iter counts the
    commutators [Omega_PV, H].
    """
    t0 = time.time()
    from . import devices
    H, V = devices.compute(H), devices.compute(V)
    if solver == "gmres":
        system = PVLinearSystem(H, V, generator, partitioning)
        b = system.eta(V)
        x, nit, res = _gmres(system, b, eta_criterion, max_iter, restart, label)
        omega = system.expand(x)
        Veff = V + commutator(omega, H)
        if res >= eta_criterion:
            log(f"   WARNING: PV decoupling {label} (GMRES) not converged after {nit} commutators "
                f"(||eta_PV|| = {res:.3e})")
        log(f"   PV {label}: GMRES {nit} commutators, ||eta_PV(V_eff)|| = {res:.3e}, ||Omega_PV|| = {omega.norm():.3e}"
            f", ||V_eff|| = {Veff.norm():.3e} ({time.time() - t0:.1f} s)")
        return omega, Veff, nit, res
    if solver != "euler":
        raise ValueError(f"PV solver must be gmres or euler, not {solver}")
    gen = GeneratorPV(generator)
    gen.set_denominator_partitioning(partitioning)
    eta = H.same_kind(herm=-1)
    etapv = V.same_kind(herm=-1 if V.herm == 1 else 1)
    omega = etapv.copy()
    Veff = V
    n = math.inf
    it = 0
    for it in range(1, max_iter + 1):
        gen.update(H, Veff, eta, etapv)
        omega.axpy(ds, etapv)
        Veff = V + commutator(omega, H)
        n = etapv.norm()
        if it == 1 or it % 10 == 0 or n < eta_criterion:
            log(f"   PV {label} iteration {it:4d}  s = {it * ds:8.3f}  ||eta_PV|| = {n:.3e}  "
                f"||Omega_PV|| = {omega.norm():.3e}  ||V_eff|| = {Veff.norm():.3e}  ({time.time() - t0:.1f} s)")
        if n < eta_criterion:
            break
    else:
        log(f"   WARNING: PV decoupling {label} not converged after {max_iter} iterations (||eta_PV|| = {n:.3e})")
    return omega, Veff, it, n


# ---------------------------------------------------------------------------------- the three methods
def _pv_solver(H, V, settings, core_generator, valence_generator, valence):
    """IMSRGSolverPV with the settings of the ordinary flow: core decoupling, then the valence space
    (smax doubled, as PvImsrg.evolve_Hamiltonian_PV)."""
    s = IMSRGSolverPV(H, V)
    for k, v in settings.items():
        setattr(s, k, v)
    s.set_generator_pv(core_generator)
    s.solve()
    if valence:
        s.smax = 2 * settings.get("smax", s.smax)
        s.set_generator_pv(valence_generator)
        s.solve()
    return s


def run_pv(method, interactions, observables, H_s=None, solver=None, HNO=None, settings=None, generator=None,
           core_generator="white", valence_generator="shell-model", valence=True, ds=0.5, eta_criterion=1e-12,
           max_iter=500, partitioning="Epstein_Nesbet", linear_solver="gmres"):
    """The PV stage, for each interaction label.

    interactions: {label: V} in the HF basis, normal ordered w.r.t. the reference (to_hf_normal_ordered).
    observables:  {name: O} likewise.
    split/staged: ``solver`` is the ordinary IMSRGSolver after its flow and ``H_s`` its Hamiltonian (still normal
    ordered w.r.t. the reference); coupled: ``HNO`` is the HF Hamiltonian.  ``settings`` (attributes of the
    solver: smax, ds, ds_max, ...) configure the PV solvers of staged/coupled.

    Returns {label: {"H": H or None (split: the ordinary H(s)), "V": V_eff or V(s), "omega_pv": Omega_PV or None,
    "ops": {name: (O(s), O_PV)}, "iterations": n}}.
    """
    if method not in METHODS:
        raise ValueError(f"pv_method must be one of {METHODS}, not '{method}'")
    settings = dict(settings or {})
    out = {}
    if method in ("split", "staged"):
        if solver is None or H_s is None:
            raise ValueError(f"pv_method={method} needs the ordinary IMSRG solver and H(s)")
        O_s = {name: solver.transform(O) for name, O in observables.items()}
    for label, V in interactions.items():
        t0 = time.time()
        log(f"PV-IMSRG ({method}) for {label}: ||V|| = {V.norm():.6e}")
        res = {"H": None, "omega_pv": None, "iterations": 0}
        if method == "split":
            gen = generator or ("shell-model" if valence else "white")
            V_s = solver.transform(V)
            omega, Veff, nit, _ = decouple_pv_linear(H_s, V_s, gen, ds, eta_criterion, max_iter, partitioning, label,
                                                     solver=linear_solver)
            res.update(V=Veff, omega_pv=omega, iterations=nit)
            res["ops"] = {name: (O, pv_partner(O, omega.herm) + commutator(omega, O)) for name, O in O_s.items()}
        else:
            if method == "staged":
                H0, V0, ops0 = H_s, solver.transform(V), O_s
            else:
                if HNO is None:
                    raise ValueError("pv_method=coupled needs the HF Hamiltonian")
                H0, V0, ops0 = HNO, V, observables
            st = dict(settings)
            if st.get("scratch"):        # keep the Omega files apart from those of the ordinary solver
                st["scratch"] = os.path.join(st["scratch"], f"pv_{label}")
                os.makedirs(st["scratch"], exist_ok=True)
            s = _pv_solver(H0, V0, st, core_generator, generator or valence_generator, valence)
            res.update(H=s.H_s, V=s.V_s)
            res["ops"] = {name: s.transform(O) for name, O in ops0.items()}
            s.cleanup_scratch()
        for name, (O, P) in res["ops"].items():
            log(f"   {name}: ||O(s)|| = {O.norm():.6e}   ||{partner_name(name, P)}|| = {P.norm():.6e}")
        log(f"   {label} done in {time.time() - t0:.1f} s")
        out[label] = res
    return out


# ---------------------------------------------------------------------------------- driver glue
def driver_stage(p, ms, hf, solver, HNO, renormal_order, intfile, write_tensor_tokyo, write_tokyo):
    """Run the PV stage of a pyimsrg run (parameters pv_*) and write the .snt files.

    Files (imsrg++ naming, <intfile> + ...): VPV_<label>_2b.snt (V_eff), <O>_2b.snt (the observable, not
    reduced by PV), <O>pp_<label>_2b.snt / <O>pm_<label>_2b.snt (its PV-induced part); staged/coupled also
    H_<label>.snt.  Returns (results, [(file, rank_J, rank_T, parity)] for the shell model, partner info).
    """
    from .commutator import imsrg3
    from .observables.registry import operator_from_string
    if imsrg3.use_imsrg3:
        raise NotImplementedError("The PV stage is only available with IMSRG(2) (IMSRG3=false)")
    method = p.s["pv_method"]
    valence = len(ms.valence) > 0 and (p.s["custom_valence_space"] or p.s["valence_space"]) != p.s["reference"]
    interactions = {}
    for spec in p.v["pv_interactions"]:
        label, src, scale, herm = parse_interaction_spec(spec)
        V = load_interaction(ms, src, scale, herm, p.s["pv_file_hermiticity"])
        interactions[label] = to_hf_normal_ordered(V, hf, p.s["basis"])
    observables = {name: to_hf_normal_ordered(operator_from_string(ms, name), hf, p.s["basis"])
                   for name in p.v["pv_operators"]}
    ds = p.d["pv_ds"] if p.d["pv_ds"] > 0 else p.d["dsmax"]
    settings = dict(smax=p.d["smax"], ds=p.d["ds_0"], ds_0=p.d["ds_0"], ds_max=p.d["dsmax"],
                    norm_domega=p.d["domega"], omega_norm_max=p.d["omega_norm_max"],
                    eta_criterion=p.d["eta_criterion"], scratch=p.s["scratch"])
    gen = None if p.s["pv_generator"] == "default" else p.s["pv_generator"]
    res = run_pv(method, interactions, observables, H_s=solver.H_s, solver=solver, HNO=HNO, settings=settings,
                 generator=gen, core_generator=p.s["pv_core_generator"], valence_generator="shell-model",
                 valence=valence, ds=ds, eta_criterion=p.d["pv_eta_criterion"], max_iter=p.i["pv_max_iter"],
                 partitioning=p.s["denominator_partitioning"], linear_solver=p.s["pv_solver"])
    written, partners, summary = [], [], {}
    fmt = (p.s["2bme"], p.s["3bme"])

    def finish(op):
        return to_core_normal_ordered(op) if renormal_order else op

    def write(op, fn):
        if op.rank_J == 0 and op.rank_T == 0 and op.parity == 0:
            write_tokyo(op, fn, "op" if p.flag("isospin_average_ops") else "", *fmt)
        else:
            if _needs_red(op) and not op.reduced:
                op.make_reduced()
            write_tensor_tokyo(fn, op, *fmt)
        written.append((fn, op.rank_J, op.rank_T, op.parity))
        return fn

    first = True
    for label, r in res.items():
        write(finish(r["V"]), intfile + f"VPV_{label}_2b.snt")
        if r["H"] is not None:
            Hc = finish(r["H"])
            write_tokyo(Hc, intfile + f"H_{label}.snt", "", *fmt)
        for name, (O, P) in r["ops"].items():
            if first or r["H"] is not None:
                fn = intfile + (f"{name}_2b.snt" if r["H"] is None else f"{name}_{label}_2b.snt")
                write(finish(O), fn)
            pname = partner_name(name, P)
            fn = write(finish(P), intfile + f"{pname}_{label}_2b.snt")
            partners.append((fn, name, label, P.rank_J))
            summary[(label, name)] = {"norm_O": O.norm(), "norm_PV": P.norm(), "file": fn}
        summary[(label, "VPV")] = {"iterations": r["iterations"], "norm": r["V"].norm()}
        first = False
    return summary, written, partners


def shell_model_summary(sm_results, partners, out_csv=None):
    """PV observables in the shell-model states: for each induced operator and each state (diagonal), the reduced
    matrix element, the stretched value <J J|O_0|J J> and, for the anapole moment, k_A (as the toolkit)."""
    import csv
    rows = []
    ops = sm_results.get("operators", {})
    for fn, name, label, rank in partners:
        base = os.path.basename(fn)
        for (f, b, k), rr in ops.items():
            if f != base or b != k:
                continue
            for r in rr:
                if (r[0], r[1], r[2]) != (r[4], r[5], r[6]):
                    continue
                J = _jfloat(r[0])
                red = r[8] + r[9] + r[10]
                row = {"label": label, "operator": name, "file": base, "nucleus": b, "state": f"{r[0]}{r[1]}{r[2]}",
                       "E": r[3], "reduced": red, "stretched": stretched(red, J, rank)}
                if name == "Anapole":
                    row["kA"] = kA_from_reduced(red, J)
                rows.append(row)
                extra = f"  k_A = {row['kA']:.6e}" if "kA" in row else ""
                log(f"   PV {label:10s} {name}: {b} {row['state']}  <J||O_PV||J> = {red:.6e}  "
                    f"<JJ|O_PV|JJ> = {row['stretched']:.6e}{extra}")
    if out_csv and rows:
        keys = ["label", "operator", "file", "nucleus", "state", "E", "reduced", "stretched", "kA"]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in rows:
                w.writerow({k: row.get(k, "") for k in keys})
        log(f"PV observables written to {out_csv}")
    return rows


def _jfloat(s):
    if "/" in s:
        a, b = s.split("/")
        return int(a) / int(b)
    return float(s)


__all__ = ["run_pv", "decouple_pv_linear", "PVLinearSystem", "load_interaction", "parse_interaction_spec", "to_hf_normal_ordered",
           "to_core_normal_ordered", "partner_name", "kA_from_reduced", "stretched", "driver_stage",
           "shell_model_summary"]
