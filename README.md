# pyimsrg

`pyimsrg` is a pure-Python port of [imsrg++](https://github.com/ragnarstroberg/imsrg) (S. R. Stroberg),
written on top of PyTorch so that the same code runs on a laptop CPU or on a GPU (e.g. the H100 nodes of
the Alliance Canada cluster Fir).  It implements the in-medium similarity renormalization group at the
IMSRG(2) level with the Magnus formulation:

* Hartree-Fock with two-body (Darmstadt `.me2j`) and three-body (NO2B `.stream.bin` / `.me3j`) interactions,
* normal ordering, white / atan / imaginary-time / wegner generators (single reference and shell-model),
* Magnus IMSRG(2) with BCH transformations, Omega spilled to a scratch directory if requested,
* single-reference ground-state energies and valence-space (VS-IMSRG) effective interactions written
  in the Tokyo/KSHELL `.snt` or NuShellX `.int/.sp` formats,
* consistently evolved operators (`Operators=Rp2,E2,...`, see [What is supported](#what-is-supported)).

The port reproduces imsrg++ number for number (including its conventions and quirks): every piece is
tested against the C++ code through its Python bindings, and end-to-end runs reproduce the imsrg++
`.snt` files to 1e-10.  The storage and phase conventions are described in
[docs/conventions.md](docs/conventions.md), and [docs/porting_map.md](docs/porting_map.md) maps each
C++ function to its Python counterpart.

## Installation

Requirements: Python >= 3.9, `torch` >= 2.2, `numpy` >= 1.26, `scipy` >= 1.11.  `pytest` and `sympy` are
needed to run the tests (extra `[test]`).  pyimsrg is a standard pip package (wheel and sdist, see
[docs/release.md](docs/release.md)); it is not on PyPI yet.  Installing it gives the `pyimsrg` command (driver,
`pyimsrg --version`, `pyimsrg help`) and `pyimsrg-shell` (shell-model toolkit).

### With pip, without a clone

```bash
pip install "git+https://github.com/antoinebelley/pyimsrg.git"          # or a wheel built with `python -m build`
pip install "pyimsrg[test] @ git+https://github.com/antoinebelley/pyimsrg.git"   # with pytest, sympy
```

pip installs `torch` from PyPI if it is missing (CUDA builds on Linux); to choose a CUDA/ROCm build, install
torch first, pip then keeps it.

### Laptop / workstation (development)

```bash
git clone <this repository> pyimsrg && cd pyimsrg
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy scipy          # CPU or CUDA build of torch, see pytorch.org
pip install -e ".[test]"               # editable install + pytest, sympy
pyimsrg help                           # list all parameters and their defaults
```

### Alliance Canada clusters (Fir, Nibi, Rorqual, Narval, ...)

Use the Alliance wheelhouse (`--no-index`): its `torch` wheels are built with CUDA support and do not
need a separate CUDA module.

```bash
module load python/3.11                # 'module avail python' lists the versions
virtualenv --no-download $HOME/envs/pyimsrg
source $HOME/envs/pyimsrg/bin/activate
pip install --no-index --upgrade pip
pip install --no-index torch numpy scipy
pip install --no-index pytest sympy    # only to run the tests
cd $HOME/pyimsrg && pip install --no-deps -e .
```

Install on a login node, then activate the same environment in the job script (see
[scripts/slurm_fir.sh](scripts/slurm_fir.sh) and [docs/hpc.md](docs/hpc.md)).  Check that the GPU is
seen from a compute node with `python -c "import torch; print(torch.cuda.is_available())"`.

When a run needs more memory than one GPU (IMSRG(2) at emax 16, tensor operators at emax 14, the IMSRG(3f2)
corrections at emax 12), ask for several GPUs of the node (`--gpus-per-node=h100:2` to `h100:4` on Fir): with
the default `storage_devices=auto` the first GPU computes and the others hold the parked operators (H(0), H(s),
Omega, BCH results) and the large work arrays.  Nothing to change in the input; one GPU behaves as before
(docs/hpc.md, "Several GPUs").

## Command-line usage

The command line is the same as imsrg++: a list of `key=value` arguments with the same names, defaults
and parsing rules (`Parameters.hh`).  Output files (`output/BCH_*` flow file, `*.snt`, ...) get the same
default names.

```bash
pyimsrg 2bme=tests/data/N3LO_EMN500_srg2.0_eMax02_hwHO020.me2j file2e1max=2 file2e2max=4 file2lmax=2 \
        emax=2 hw=20 A=14 reference=N14 valence_space=p-shell method=magnus smax=50
# -> output/magnus_N14_p-shell_hw2e+01_e2_A14.snt  (matches imsrg++ to ~1e-13)

python -m pyimsrg.cli ...              # equivalent, without the console script
```

A typical production run with NN + 3N (NO2B) interactions:

```bash
pyimsrg 2bme=TwBME-HO_NN-only_N3LO_EM500_srg1.80_hw16_emax18_e2max36.me2j.gz \
        file2e1max=18 file2e2max=36 file2lmax=18 \
        3bme=NO2B_ThBME_EM1.8_2.0_3NFJmax15_IS_hw16_ms18_36_24.stream.bin 3bme_type=no2b \
        file3e1max=18 file3e2max=36 file3e3max=24 LECs=EM1.8_2.0 \
        emax=10 e3max=24 hw=16 A=14 reference=N14 valence_space=p-shell \
        method=magnus smax=500 dsmax=0.5 omega_norm_max=0.25 freeze_occupations=true \
        Operators=Rp2,E2 scratch=$SCRATCH/omega device=cuda
```

pyimsrg-only parameters:

| key       | default | meaning |
|-----------|---------|---------|
| `device`  | `$PYIMSRG_DEVICE`, else `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda`, `cuda:1`, ... |
| `verbose` | `true`  | `false` silences the log (the flow file is still written) |

The environment variable `PYIMSRG_DEVICE` sets the default device: for library use (default `cpu`)
and for runs (default `auto`).  The `device=` parameter of a run overrides it.

### Using the imsrg++ job scripts (goUniversal.py)

Scripts such as `imsrg/work/scripts/goUniversal.py` build a command line `exe key=value ...` and either
run it or submit it to the scheduler.  To use pyimsrg, point `exe` to the console script of the
virtual environment and add the device:

```python
exe = '/home/<user>/envs/pyimsrg/bin/pyimsrg'   # instead of .../imsrg/src/imsrg++
ARGS['device'] = 'cuda'                          # pyimsrg-only parameter ('auto' also works)
```

Everything else (`ARGS`, the file names, `call(cmd.split())`) works unchanged; values containing
several pairs such as `ARGS['file2e1max'] = '18 file2e2max=36 file2lmax=18'` are parsed as imsrg++ does.
For GPU jobs the batch header has to request a GPU (`#SBATCH --gpus-per-node=h100:1`) and a few CPUs
instead of 48 OpenMP threads; see [scripts/slurm_fir.sh](scripts/slurm_fir.sh).

## Python API

```python
from pyimsrg.driver import run
from pyimsrg.parameters import Parameters

res = run(Parameters(["2bme=tests/data/N3LO_EMN500_srg2.0_eMax02_hwHO020.me2j",
                      "file2e1max=2", "file2e2max=4", "file2lmax=2", "emax=2", "hw=20",
                      "A=16", "reference=O16", "valence_space=O16", "smax=50", "device=cpu"]))
print(res["EHF"], res["E0"])          # -135.3157045  -146.751359317
# keyword arguments work too: run(emax=2, reference="O16", **{"2bme": "..."})
```

The building blocks can be used directly:

```python
from pyimsrg.modelspace import ModelSpace
from pyimsrg.operator import Operator
from pyimsrg.io.me2j import read_me2j
from pyimsrg.observables.basic import trel_op
from pyimsrg.hartreefock import HartreeFock
from pyimsrg.solver.magnus import IMSRGSolver
from pyimsrg.observables.registry import operator_from_string

ms = ModelSpace(2, "O16", "O16")            # emax, reference, valence space (as in imsrg++)
ms.hbar_omega = 20.0
ms.set_target_mass(16)

H = Operator(ms)                              # scalar, hermitian, zero-, one- and two-body parts
read_me2j("tests/data/N3LO_EMN500_srg2.0_eMax02_hwHO020.me2j", H, 2, 4, 2)
H += trel_op(ms)

hf = HartreeFock(H)
hf.solve()
HNO = hf.get_normal_ordered_H()               # normal ordered w.r.t. the HF reference

solver = IMSRGSolver(HNO)
solver.set_generator("atan")
solver.set_ds(0.5)                            # the driver sets these from ds_0, dsmax, omega_norm_max;
solver.set_dsmax(0.5)                         # the solver's own defaults (omega_norm_max=2, as in the
solver.omega_norm_max = 0.25                  # IMSRGSolver constructor) give a different flow
solver.smax = 50.0
solver.solve()
print(solver.H_s.zero)                        # E0 = -146.751359317

R2 = operator_from_string(ms, "Rp2")          # any name of imsrg_util::OperatorFromString
```

Other useful entry points: `pyimsrg.commutator.commutator(X, Y)`, `pyimsrg.solver.bch.bch_transform`,
`pyimsrg.normal_ordering.do_normal_ordering`, `pyimsrg.io.shellmodel.write_tokyo`,
`pyimsrg.io.no2b.ThreeBodyNO2B`, `pyimsrg.io.miyagi.read_operator2b_miyagi`,
`pyimsrg.solver.magnus.mp2_energy` / `mp3_energy`.

A three-body force given as one NO2B file per low-energy constant is combined with
`ThreeBodyNO2B.weighted_sum` (or with `*=`, `+=` on `ThreeBodyNO2B` objects) and passed to `HartreeFock`:

```python
from pyimsrg.io.no2b import ThreeBodyNO2B

V3 = ThreeBodyNO2B.weighted_sum(ms, [("NO2B_half_..._c1_1_..._cE_0_....stream.bin", c1),
                                     ("NO2B_half_..._cD_1_..._....stream.bin", cD)],
                                16, 32, 28, precision="half")   # file3e1max, file3e2max, file3e3max
hf = HartreeFock(H, V3)
```

imsrg++ rounds each product and sum on 16-bit storage back to 16 bits.  pyimsrg instead promotes
the storage to 32 bits on the first scale or add; with `ThreeBodyNO2B.round_half_arithmetic = True`
it rounds like imsrg++ and reproduces its numbers exactly.

### Scripts written for pyIMSRG (imsrg_toolkit)

`pyimsrg.compat` provides the interface of the imsrg++ Python bindings: `ModelSpace`, `Operator`
(with `ThreeBody.SetMode("no2b" | "no2bhalf")`, `ReadFile`, and the `*=`, `+=` arithmetic),
`ReadWrite`, `HartreeFock`, `HFMBPT`, `IMSRGSolver`, `Generator`, `IMSRGProfiler`, `OperatorFromString`,
`Trel_Op`, `Commutator` and `BCH`, the parity-violating `IMSRGSolverPV`, `GeneratorPV`, `RPA`, `SchiffOp`,
`SchiffOp_rr2`, `SchiffOp_r3`, with the C++ method names.  A script runs on pyimsrg by changing its import:

```python
from pyimsrg.compat import *        # instead of: from pyIMSRG import *
```

and selects the device with `PYIMSRG_DEVICE=cuda`.  The `run`/`run_combine_delta` flows of
imsrg_toolkit (`imsrg.py`) reproduce imsrg++ to ~1e-12 (energies, MP2, MP3, `.snt` files;
`tests/test_compat.py`).

### Parity-violating IMSRG

`pyimsrg.solver.pv.IMSRGSolverPV` (port of IMSRGSolverPV) evolves the Hamiltonian H together with a
parity-odd, rank-0 interaction V treated to first order, e.g. the P- and T-violating pion exchange
`VPT_<alpha0>_<alpha1>_<alpha2>` (alpha_i = g gbar_i m_pi^2 / (8 pi M_N)):

    dH/ds = [Eta, H] + [Eta_PV, V],      dV/ds = [Eta, V] + [Eta_PV, H]

with Eta from H and Eta_PV from V (same generator type and denominators).  The Magnus version carries the pair
(Omega, Omega_PV); any operator is transformed as a pair (O, O_PV), O_PV having the opposite parity, so that
e.g. the Schiff moment acquires its parity-even (PV-induced) part:

```python
from pyimsrg.observables.registry import operator_from_string
from pyimsrg.solver.pv import IMSRGSolverPV
V = operator_from_string(ms, "VPT_1.0_0.5_0.3")       # rank 0, parity odd, reduced
solver = IMSRGSolverPV(HNO, V)
solver.set_generator("white")                         # or shell-model, shell-model-atan, ...; method flow_RK4
solver.solve()
H_s, V_s = solver.H_s, solver.V_s
S, S_pv = solver.transform(operator_from_string(ms, "Schiff_2.7"))   # O_PV starts from zero
```

The parity-violating operators of `OperatorFromString` are available (`Anapole`, `AnapoleAxial`,
`AnapoleAxial_p`, `AnapoleAxial_n`, `Schiff_<Rms>`, `VPT_...`, plus `observables.pv.schiff_op_rr2/_r3`), and
`pyimsrg.rpa.RPA` gives the RPA/TDA phonons and `pv_coupling_effective_charge`.  Everything is checked against
imsrg++ to ~1e-15 (`tests/test_pv.py`).  The C++ solver itself cannot be run from Python: `GeneratorPV::AddToEtaPV`
never sets `Generator::H_denom`, so `IMSRGSolverPV.Solve_magnus_euler`/`Solve_RK4` segfault (adding
`H_denom = &H_s;` there fixes it); the reference flows of the tests are therefore assembled from the C++
generator, commutators and BCH PV functions (`tests/reference/cpp_pv.py`).  Only IMSRG(2), no hunter-gatherer.

#### PV observables in one run (anapole moment and the like)

`pyimsrg.pvflow` runs the anapole-moment flows of imsrg_toolkit (`PvImsrg.run_anapole_staged_split` and
`run_anapole`) for any parity-violating interaction and any observable, from the command line or `run(...)`:

```bash
pyimsrg 2bme=... 3bme=... emax=10 reference=Cs133 valence_space=jj55 ... \
    pv_interactions=best:/path/PVTCint_DDH_best-...me2j.gz,hpi1:/path/PVTCint_DDH_hpi1-...me2j.gz:1e-7 \
    pv_operators=Anapole,Schiff_2.7 sm_states=7/2+1 device=cuda
```

* `pv_interactions`: comma-separated `label:source[:scale[:anti|herm]]` (or just `source`).  A source is a
  Miyagi (NuHamil) file, read as `ReadOperator2b_Miyagi` and made anti-hermitian like the toolkit
  (`pv_file_hermiticity=anti`; `herm` keeps it hermitian), or an `OperatorFromString` name such as `VPT_a0_a1_a2`.
  `scale` multiplies the interaction (the toolkit uses 1e-7 for the files of the individual DDH couplings).
* `pv_operators`: the observables (`Anapole`, `AnapoleAxial`, `Schiff_<Rms>`, any `OperatorFromString` name).  Each
  gets a part of the opposite parity, first order in the PV interaction: `<O>pp` (parity even, the toolkit's
  `Anapolepp`) or `<O>pm` (parity odd).
* `pv_method=split` (default): the ordinary IMSRG decouples H once; for each interaction, V(s) = e^Omega V e^-Omega
  and Omega_PV with V_eff = V(s) + [Omega_PV, H(s)] decoupled are found at fixed H(s), exactly to first order, and
  O_PV = [Omega_PV, O(s)].  The interactions are independent and add linearly.  `staged` (ordinary IMSRG, then the
  coupled PV-IMSRG of `IMSRGSolverPV`, generators `pv_core_generator`=white then shell-model) and `coupled` (the
  coupled PV-IMSRG from HF) follow `run_anapole`.
* Output (imsrg++ names after `intfile`): `VPV_<label>_2b.snt` (V_eff), `<O>_2b.snt`, `<O>pp_<label>_2b.snt`
  (staged/coupled also `H_<label>.snt`).  With `sm_states` the GPU shell model evaluates them right away, and
  `<intfile>_pv.csv` lists, for each state, `<J||O_PV||J>`, `<J J|O_PV|J J>` and for the anapole moment k_A
  (same constants and formula as `kshell_utils.gen_expvals_script_anapole`).

The first-order decoupling of `split` is a linear system: Omega_PV such that V(s) + [Omega_PV, H(s)] has no element in
the decoupled classes.  The toolkit solves it by Euler steps (`Omega_PV += ds eta_PV(V_eff)` until
||eta_PV|| < 1e-12), a Richardson iteration that **diverges** when the system has eigenvalues of the wrong sign (near
degenerate configurations, couplings through the valence-space interaction that the diagonal preconditioner
ignores).  With the DDH `best` interaction at emax 2 it converges for O16 (33 commutators) but diverges for C13 and
N15 (p shell) and O17 (sd shell), and three of the Cs133 runs on Fir stopped at 500 iterations with
||eta_PV|| = 5.7e-5, 48 and 8e78 (initially 4e-5).  pyimsrg solves the system by GMRES (`pv_solver=gmres`,
default): the same Omega_PV where the loop converges (O16: 9 commutators, same Anapolepp), and converged where it
does not (29-64 commutators), with the same stopping test (`pv_eta_criterion`, absolute, default 1e-12);
`pv_solver=euler` (with `pv_ds`, default dsmax) reproduces the toolkit loop.  `pv_max_iter` (500) bounds the
number of commutators [Omega_PV, H].

### IMSRG(3f2)

The IMSRG(3f2) flow of the imsrg_3f2.py scripts runs as in imsrg++: `IMSRGSolver.SetHunterGatherer(True)`
(also `hunter_gatherer=true` on the command line), `BCH.SetUseFactorizedCorrection(True)` and
`Commutator.FactorizedDoubleCommutator.SetUse_1b_Intermediates` / `SetUse_2b_Intermediates`.  The
factorized double commutators [Eta,[Eta,Gamma]_3b]_{1b,2b} (`pyimsrg/commutator/factorized.py`) have both
topologies; the two-body-intermediate part of the two-body output uses the compact formulation of the
imsrg++ reference (identical to its long scalar code), written as channel products and vectorized
recouplings.  The perturbative triples (`IMSRGSolver.CalculatePerturbativeTriples()`, also
`perturbative_triples=true` on the command line, and `Commutator.comm223ss` with
`SetPerturbativeTriples(True)` as in VS-MBPT.py) are in `pyimsrg/solver/triples.py`: the induced three-body
elements between occupied and unoccupied three-body states are built channel by channel and never stored.
Each topology, the flow, the final transformation and the triples reproduce the imsrg++ bindings to
~1e-12 or better (`tests/test_factorized.py`, `tests/test_triples.py`), and VS-MBPT.py with
`approx = 'imsrg3f2'` gives the same .snt files.  On a CPU the two-body-intermediate commutators and the
triples are 4-5x slower than imsrg++ on the same number of threads.

Tensor operators (any J rank, either parity, any isospin rank) have their own factorized double commutators
(`pyimsrg/commutator/factorized_tensor.py`, selected automatically by `comm223_231` / `comm223_232` and hence by
the BCH correction).  imsrg++ has no such code (its factorized commutators abort on a J-tensor).  The
diagrams are those of the scalar code with tensor products, tensor partial traces and the tensor Pandya
transform (9j) and its inverse; the conjugate diagrams are evaluated with Gamma in its own position instead of
through its hermiticity.  For Lambda = 0 every topology equals the scalar one, and for Lambda = 1, 2, 3 (both
parities) the result equals the nested IMSRG(3) tensor commutators of imsrg++ (comm231st + comm232st of
comm223st, untruncated E3max) to ~1e-15 (`tests/test_factorized_tensor.py`), also for isospin-changing
operators (Gamow-Teller- and Fermi-like T = 1, double-beta-like T = 2, Lambda = 0-2, both parities).  In the
cross-coupled matrices a T > 0 operator joins channels of different |Tz| (both pair orderings share a channel).  At emax 4 an E2 operator takes
~6 s (one-body part) and ~35 s (two-body part) per call, 20-30x the scalar cost: the 9j recouplings are
done element by element.

#### Split-Omega IMSRG(3f2): cross terms between the Omegas

Without hunter-gatherer, U = e^{Omega_N} ... e^{Omega_1}: each BCH transformation contracts the three-body
intermediate only with its own Omega, so the double commutators [Omega_a, [Omega_b, H]_3b] with a > b, which a
single Omega contains, are lost (with a small `omega_norm_max` almost all of the 3f2 correction).  With
`bch.set_use_cross_terms(True)` (`BCH.SetUseSplitOmegaCrossTerms(True)` in `compat.py`; not in imsrg++) the
three-body piece left by transformation b, W_b = [Omega_b, F_b]_3b with
F_b = X + 1/2! [Omega_b, X]' + 1/3! [Omega_b, [Omega_b, X]']' + ... (its nested commutators, ' = with their
corrections), is contracted by the first commutator of every later transformation a:
[Omega_a, [Omega_b, F_b]_3b]_{1b,2b} is added to its first nested commutator.  This keeps every term in which a
three-body intermediate is created by one commutator and contracted by the next, whichever Omegas they belong
to, as the single-Omega 3f2 does.  W_b is never built: the kernels evaluate [A, [B, Gamma]_3b] with an `inner` B
(`factorized.comm223_231/232(A, Gamma, Z, inner=B)`, scalar and tensor Gamma).  The solver keeps the pairs
(Omega_b, F_b) of H during the flow (H(s) sees the cross terms; also the gathered/hunter pair with
hunter-gatherer) and builds the pairs of each operator during its transformation; they are kept on the storage
GPUs or in host memory.  `cross_term_threshold` (default 0: all) skips the pairs with
||Omega_a|| ||Omega_b|| ||F_b|| below it; `bch.cross_term_counts` counts the computed and skipped ones.

Checks (`tests/test_factorized_cross.py`): the kernels equal [A, comm223(B, Gamma)]_{1b,2b} of imsrg++ with
explicit three-body intermediates to ~1e-15 (scalars, tensors of rank 0-2, both parities, isospin rank 0-2);
Omega split into k commuting pieces Omega/k gives the single-Omega transformation to rounding (without the
cross terms (k-1)/k of the leading 3f2 correction is missing); H(s) of a split flow equals the transformation
of H(0) with all its Omegas.  Cost: N(N-1)/2 cross terms per transformation with N Omegas, and k-1 per flow
step while Omega_k is the current one.  O16 at emax 2 (omega_norm_max 0.05, 27 Omegas, 1b intermediates): E0
moves from IMSRG(2) by +0.03 MeV without the cross terms and by +0.56 MeV with them (hunter-gatherer: +0.64 MeV).

```bash
python scripts/imsrg3f2_operators.py --omega-scheme split --omega-norm-max 0.25 [--cross-threshold 1e-6] ...
```

### IMSRG(3)

`IMSRG3=true` (with `e3max`, `imsrg3_n7`, `imsrg3_mp4`, `threebody_threshold`) runs the full IMSRG(3) flow:
the 13 three-body commutator terms of imsrg++ (`pyimsrg/commutator/imsrg3.py`, three-body operators in pn
storage, `pyimsrg/threebody.py`), the three-body parts of the generators (`ppp|ccc` for the single-reference
ones, `ppp|ccv ...` for the shell-model ones), and BCH with three-body operators.  In Python,
`commutator.imsrg3.set_use_imsrg3(True)` (or `compat.Commutator.SetUseIMSRG3`).  Each term matches the imsrg++
bindings to ~1e-16 (`tests/test_imsrg3.py`), and the flows (O16, He4, He6 with a p-shell valence space at
emax 2) match imsrg++ at every step, with identical effective interactions.  The particle-hole recouplings use
index plans computed once per model space (a few seconds), after which all 13 terms together take about 1 s at
emax 2 (E3max 4), similar to single-threaded imsrg++.  In the flow only scalar operators get three-body parts
(as in the imsrg++ driver); `imsrg3_at_end` and `imsrg3_no_qqq` are not ported.

The 12 tensor IMSRG(3) terms of imsrg++ (scalar X, tensor Y: `comm331st`, `comm231st`, `comm132st`,
`comm232st`, `comm133st`, `comm223st`, `comm233_pp_hhst`, `comm233_phst`, `comm332_ppph_hhhpst`,
`comm332_pphhst`, `comm333_ppp_hhhst`, `comm333_pph_hhpst`) are in `pyimsrg/commutator/imsrg3t.py`.  As in
imsrg++ they are reachable only from Python: `commutator.imsrg3.set_use_imsrg3_tensor(True)` or
`set_use_imsrg3_n7_tensor(True)` (`compat.Commutator.SetUseIMSRG3_Tensor` / `SetUseIMSRG3N7_Tensor`) adds them
to `commutator_scalar_tensor` and hence to BCH; the output then has a three-body part.  Isospin rank 0 only.
Each term matches imsrg++ (every term isolated in `CommutatorScalarTensor`, He6 and O16, Lambda = 0-3, both
parities and hermiticities, E3max 2-4) to ~1e-13 (`tests/test_imsrg3t.py`), with two exceptions:

* imsrg++'s `comm233_pp_hhst` tests `Triangle(twoj1, 2*Lambda, twoj1)` (for `twoj2`) before its ket-side
  `Y2 X3` term, which drops that term when the bra channel has 2J < Lambda.  pyimsrg computes the correct
  expression; `imsrg3t.cpp_compat_233pp = True` reproduces imsrg++ (used by the tests).
* `comm333_pph_hhpst` with Lambda > 0 and E3max >= 3 differs by 1e-8 - 2e-6 relative, scattered over many elements;
  Lambda = 0 agrees to 1e-13 with imsrg++ and with the scalar `comm333_pph_hhpss`.  imsrg++ skips products of
  6j symbols below 1e-9 in this term, the likely cause (not verified element by element).

The terms above n^7 are cross-coupled products in which the pairs (ab) of the three-body states are treated as
particles (Pandya transforms with 9j symbols); the index work is cached per model space.  At emax 2, E3max 4,
Lambda = 2 (He6) the 12 terms take ~40 s per call after the first one (imsrg++ single-threaded: `comm332_pphhst`
33 s, `comm233_phst` 430 s on their own); `comm232st` (6 s vs 2 s) and `comm223st` (2.6 s vs 4 s) are the
n^7 ones that cost most.

### Valence-space MBPT (VS-MBPT.py)

`pyimsrg.solver.mbpt.VSMBPT` is the perturbative Magnus expansion of the VS-MBPT.py script: the Magnus
operator is built order by order in the two-body part of the normal-ordered Hamiltonian (shell-model
generator, Moller-Plesset denominators of its one-body part), and H and any operator are transformed through
4th order with the IMSRG(2) commutators.  The commutators with the same Omega on the left are summed before
they are evaluated, so H to 4th order takes 9 commutators of two-body operators (18 in the script) plus 4
cheap ones with the one-body H0.

```python
from pyimsrg.solver.mbpt import VSMBPT
from pyimsrg.normal_ordering import renormal_order_core
mbpt = VSMBPT(HNO, order=4)              # generator="shell-model", partitioning="Moller_Plesset"
mbpt.solve()                             # Omega_1 ... Omega_4 and the corrections H_2 ... H_4
Hpt = mbpt.hamiltonians()                # [HNO, ..., HNO + H_2 + H_3 + H_4]: orders 1 ... 4
Xpt = mbpt.transform(X)                  # an operator to orders 0 ... 4
write_tokyo(renormal_order_core(Hpt[3]), "PT4.snt", "", file2, file3)
```

`iter_hamiltonians()` and `iter_transform(X)` give the same operators one at a time.  The sums needed at the
next orders are formed as soon as their terms exist, so about a dozen two-body operators are alive at once
(4 GB each at emax 14).

`scripts/vs_mbpt.py` runs the whole calculation (interaction, HF, VS-MBPT, `.snt` files with the names of
VS-MBPT.py) and with `--imsrg` the VS-IMSRG(2) of imsrg_toolkit from the same HF Hamiltonian, for comparison.
The script itself also runs unchanged with `from pyimsrg.compat import *` (approx `imsrg2`; with `imsrg3f2`
the factorized double commutators run, the perturbative triples raise `NotImplementedError`).  Both reproduce the imsrg++ bindings to ~1e-13 for H and Rp2 at
every order (`tests/test_mbpt.py`, and Ca48 in the 0hw-shell with the EM1.8/2.0 NN+3N interaction at emax 4).

## Shell-model diagonalization on the GPU (pyimsrg.shellmodel)

`pyimsrg.shellmodel` diagonalizes a valence-space Hamiltonian in KSHELL `.snt` format and evaluates `.snt`
operators between its eigenstates, on the CPU or on a GPU, so that a VS-IMSRG job does not have to wait for
separate KSHELL jobs.  It replaces the KSHELL + transit + `kshell_toolkit.calc_op_exp_vals` chain of
mylib_python:

* M-scheme basis: proton Slater determinants x neutron ones (bit strings), in blocks of (2M_p, parity_p);
* the Hamiltonian (and every operator) is applied on the fly as sums of (proton word) x (neutron word),
  words being short strings of creation/annihilation operators: gather of the source rows, dense GEMM with the
  m-scheme coefficients, scatter into the target columns (pp and nn parts through the (Z-2)/(N-2) spaces);
  no matrix is stored;
* thick-restart Lanczos with full reorthogonalization; states of a given J are computed at M = J with every
  Lanczos vector J-projected (product of (J^2 - J'(J'+1)) factors, J^2 = J_- J_+ + J_z(J_z+1)), as KSHELL;
  requests like KSHELL's: `0+3,2+2,1/2-1` or `+5` (lowest states of a parity, any J);
* energies are reported as eigenvalue + zero-body term of the `.snt` file (as the toolkit); matrix elements
  as the toolkit: (zero, one, two) parts, the plain matrix element for a scalar operator and the reduced one
  otherwise (Wigner-Eckart convention of imsrg++), for any rank J, parity and isospin rank (dZ = 0, +-1, +-2:
  Fermi, Gamow-Teller, E2, M1, DGT, M0nu, ...); the `.snt` files are read with the same hermitian completion
  as mylib_python, and KSHELL's mass-dependent TBMEs (method 1) are supported;
* KSHELL's truncations: `hw_truncation` (max, or min and max, excitation in units of hw above the lowest
  configuration of each nucleus) and `ph_truncation` (`o1_o2_..._min_max-...`: total occupation of the listed
  `.snt` orbits, protons and neutrons together, for each restriction), alone or together.  The sectors of
  each species then also carry their weight sums, and a block of the basis holds a proton sector with all
  the neutron sectors allowed with it.  The Lawson center-of-mass term of KSHELL (`beta_cm`) is not applied,
  as with kshell_toolkit, which sets `beta_cm = 0` (kshell_ui.py alone uses 10 in cross-shell spaces).

Three ways to use it:

```bash
# in the same pyimsrg run, right after the .snt files are written (same device, all the operators of the run)
pyimsrg ... Operators=M0nu_GT_7.72_none,M0nu_F_7.72_none,M0nu_T_7.72_none \
        sm_nucleus=Ca48 sm_states=0+1 sm_daughter=Ti48 sm_daughter_states=0+1   # -> <intfile>_shell_model.csv
        # truncations: sm_hw_truncation=2 sm_ph_truncation=4_11_0_2

# command line, on existing files (an operator is path[:rank_J[:rank_Z[:parity]]])
pyimsrg-shell snt=H.snt nucleus=Ca48 states=0+1 daughter=Ti48 daughter_states=0+1 \
              ops=GT_2b.snt:0:2,F_2b.snt:0:2 device=cuda output=nme.csv [hw_truncation=2 ph_truncation=...]
```

```python
from pyimsrg.shellmodel import ShellModel
from pyimsrg.shellmodel.toolkit import calc_op_exp_vals      # same arguments and tuples as kshell_toolkit's
sm = ShellModel("H.snt", device="cuda")
rows = calc_op_exp_vals(None, "Ca48", [("0+1", "0+1")], fn_op="M0nu_GT_2b.snt", op_rankJ=0, op_rankZ=2,
                        Nucl_daughter="Ti48", shell_model=sm)   # or hw_truncation=..., ph_truncation=... without sm
```

Verified against KSHELL (`tests/test_shellmodel.py`): energies of p-, sd-, fp- and f5pg9-shell nuclei (IMSRG,
USDB, GXPF1A, JUN45) to <1e-6 MeV, and every operator type (GT and Fermi in both directions, E2, M1, E1, DGT,
M0nu, the Hamiltonian itself, odd-A nuclei) to 1e-7 relative when KSHELL is run with `tol = 1e-12` (with its
default `tol = 1e-6` KSHELL's own matrix elements scatter by up to 1e-4); with hw truncations (0-2 hw, both
parities, psd and sdpf-mu), particle-hole truncations (one and two restrictions) and both together, energies,
M-scheme dimensions and matrix elements agree in the same way.  The phases of the eigenvectors are
arbitrary, as in KSHELL.  On one H100 the lowest 0+ state of Ge76 in JUN45 (M-scheme dimension 1.7e7) takes
80 s and that of Fe52 in GXPF1A (1.1e8) 3 minutes; Se76 (6.8e8) needs the Lanczos vectors in host memory
(`store_device=cpu`) and about 26 s per Lanczos step (docs/hpc.md).  `scripts/benchmark_shell.py` times the
pieces (H, J^2, projection, solve) on a device.  Not implemented: KSHELL's monopole-based truncation, the Lawson term, a different Hamiltonian for
the daughter, the isospin of the states.

## What is supported

| feature | status |
|---------|--------|
| `method` | `magnus`, `NSmagnus`, `HF` |
| `basis` | `HF`, `oscillator` |
| 2N input | `fmt2=me2j` (`.me2j`, `.me2j.gz`, `.me2j.bin`) |
| 3N input | `3bme_type=no2b` (`.stream.bin`, `.me3j`, `.gz`), `no2b_precision`, `freeze_occupations`, `discard_no2b_from_3n` |
| generators | `white`, `atan`, `imaginary-time`, `wegner`, `qtransfer-atan[_n]`, `shell-model`, `shell-model-atan`, `shell-model-imaginary-time`, `shell-model-wegner`; `denominator_partitioning` (Epstein_Nesbet, Moller_Plesset, MP_isospin), `denominator_delta[_orbit]` |
| valence spaces | named spaces (`p-shell`, `sd-shell`, ...), references `X<A>`, `custom_valence_space` |
| output | `valence_file_format=tokyo` (scalar and tensor `.snt`), `nushellx` (scalar only). Scalar operator `.snt` files keep every proton-neutron two-body element; imsrg++.cc averages them with their charge-exchanged partners (WriteTokyo mode `"op"`), which biases charge-asymmetric operators such as Rp2; `isospin_average_ops=true` reproduces its files. The NuShellX `.int` format is isospin-coupled and stays averaged |
| operators | `Operators=` with the names of `imsrg_util::OperatorFromString` (`Rp2`, `Rn2`, `Rm2`, `E2`, `M1`, `Fermi`, `GamowTeller`, `HCM_<hw>`, `OBD_...`, `Schiff_<Rms>`, `Anapole`, `VPT_...`, ...; `python -c "from pyimsrg.observables import registry; print(registry.supported_names())"`), `OperatorsFromFile` with `input_op_fmt=miyagi` (two-body operators), `write_HO_ops`, `write_HF_ops` |
| other | `scratch` (Omega on disk), `BetaCM` / `hwBetaCM`, `nucleon_mass_correction`, `emax_unocc`, `lmax`, `eta_criterion` |

Scalar operators (rank 0, isoscalar, even parity) go through the scalar commutators.  Tensor,
isospin-changing and parity-changing operators (`E2`, `Fermi`, `GamowTeller`, ...) require the tensor
commutators (`pyimsrg/commutator/tensor.py`) and the reduced normal ordering
(`pyimsrg/tensor_kernels.py`).  As in imsrg++, a commutator of two tensor operators is not implemented.

Not supported (the run stops with `NotImplementedError` instead of silently doing something else,
see `driver._check_supported`):

* the flags `imsrg3_at_end`, `use_brueckner_bch`, `goose_tank`, `only_2b_omega`, `relativistic_correction`
  (`driver.UNSUPPORTED_FLAGS`), and `imsrg3_no_qqq` with `IMSRG3=true`,
* `method` other than `magnus` / `NSmagnus` / `HF` (`flow`, `brueckner`, `MP3`, ...),
* `fmt2` other than `me2j` (navratil, oslo, ...), `3bme_type` other than `no2b` (full `.me3j`, mono, ...),
* `basis=NAT` and the other natural-orbital options,
* `emax_imsrg`, `e2max_imsrg`, `e3max_imsrg`, `emax_3body_imsrg`,
* `OperatorsFromFile` with `input_op_fmt=navratil` or three-body files, `OperatorsPT1/RPA/TDA`, `hw_trap`,
  tensor operators in NuShellX format.

Unknown keys are reported (`Unkown parameter`, same message as imsrg++) and ignored.

## Tests

```bash
pytest                         # default suite, about 1.5 minutes on a laptop CPU
pytest --runslow               # + long end-to-end runs (N14 emax 4 with NN+3N)
pytest -m cpp                  # only the comparisons with the C++ code
pytest --device cuda           # run everything on the GPU
```

* `tests/conftest.py` sets `OMP_NUM_THREADS=1` before importing torch: torch and the imsrg++ Python
  bindings ship different OpenMP runtimes and the process segfaults otherwise.
* Tests marked `cpp` compare against the imsrg++ bindings `pyIMSRG` (loaded by
  `tests/reference/cpp_bridge.py`, from `$PYIMSRG_CPP_PATH` or `../imsrg`); they are skipped when the
  bindings cannot be imported.
* Tests marked `production` need the production interaction files (directory `$PYIMSRG_INTERACTIONS`,
  default `/Users/antoinebelley/Documents/TRIUMF/Interactions`) and are skipped when they are absent.
* The end-to-end tests (`tests/test_golden.py`) compare with imsrg++ outputs stored in
  `tests/data/golden`, regenerated with `scripts/make_golden.sh [--production]`.

What is covered: Wigner symbols vs sympy, Moshinsky brackets, model spaces and channel tables, operator
norms and reduced/non-reduced conversion, `.me2j` reading, kinetic energies, scalar normal ordering,
Hartree-Fock (2N and NN+3N), each scalar and scalar-tensor commutator term on random operators,
isospin- and parity-changing commutators, reduced normal ordering, every operator of the registry
(including the 0vbb ones), generators, BCH, MP2, `.snt`/NuShellX writers, parameter parsing, and the
golden end-to-end runs (O16 single reference, N14 p-shell VS-IMSRG with Rp2/E2/Fermi/GT at emax 2 and,
with `--runslow`, emax 4 with NN+3N).

## Further documentation

* [docs/conventions.md](docs/conventions.md): orbit order, channels, storage, phases, reduced matrix
  elements, what lives on the GPU.
* [docs/porting_map.md](docs/porting_map.md): imsrg++ file/function -> pyimsrg file/function.
* [docs/hpc.md](docs/hpc.md): GPU runs, memory per emax, scratch directory, Slurm on Fir.
* [docs/release.md](docs/release.md): what the wheel and sdist contain, building, the release checklist.
* `scripts/benchmark.py`: time one commutator / one Magnus step at a given emax on cpu or cuda.

## License and credits

pyimsrg is a translation of imsrg++ by S. R. Stroberg and contributors (GPL-2.0-or-later) and is
distributed under the GNU General Public License, version 3 or later (see `LICENSE`).  Please cite
imsrg++ and the IMSRG literature when using it.
