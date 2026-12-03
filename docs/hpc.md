# Running pyimsrg on GPUs and clusters

## Choosing the device

`device=auto` (the default of a run) uses the first CUDA GPU if torch sees one and the CPU otherwise;
`device=cpu`, `device=cuda`, `device=cuda:1` force a choice.  The environment variable `PYIMSRG_DEVICE`
replaces the default of `device=` for runs, and sets the device at import for library use (default `cpu`;
`config.set_device(...)` changes it).

Everything inside the flow (operators, commutators, generator, BCH, normal ordering, the HF basis
transformation) runs on the device in **float64**; see [conventions.md](conventions.md#what-lives-where-gpu-vs-host)
for what stays on the host.  Use data-center GPUs with full FP64 throughput (H100, A100, V100);
consumer and many workstation GPUs run FP64 at 1/32-1/64 of their FP32 speed and are not faster than a
good CPU for this code.

pyimsrg uses one device per run.  Run independent calculations (different nuclei, hw, emax) as
separate jobs, one GPU each.

## Memory

The size of one scalar two-body operator (all `(ch, ch)` blocks, float64) is set by `emax`
(`e2max = 2 emax`):

| emax | orbits | channels | largest channel | one 2b operator | Pandya `Z_bar` (comm222_phss) | dense 6j table |
|-----:|-------:|---------:|----------------:|----------------:|------------------------------:|---------------:|
|  4   |  30 |  55 |   84 | 0.5 MB  | 2 MB    | <1 MB  |
|  6   |  56 |  79 |  265 | 7 MB    | 21 MB   | 4 MB   |
|  8   |  90 | 103 |  648 | 56 MB   | 155 MB  | 17 MB  |
| 10   | 132 | 127 | 1341 | 0.29 GB | 0.80 GB | 57 MB  |
| 12   | 182 | 151 | 2483 | 1.2 GB  | 3.2 GB  | 0.15 GB |
| 14   | 240 | 175 | 4234 | 3.9 GB  | 10.6 GB | 0.36 GB |

(sizes from the Python model space; they do not depend on the reference or on e3max).

What is alive during a Magnus run:

* **operators**: `H(0)`, the Hamiltonian saved at the last new Omega, `H(s)`, `eta`, the current
  Omega, and the temporaries of `bch_product` / `bch_transform` (sum, nested commutator, new
  commutator, the result `Z` inside the commutator): about **8-10 operators** at the peak;
* **cached index structures** built on the first commutator and kept for the run (device tables,
  norm weights, contraction and Pandya index lists, `Lifted1b`): about **3.5-4 operators** worth
  (measured at emax 8);
* **transient work arrays** in `comm222_phss`: the cross-coupled `Z_bar` of the table above (one
  preallocated buffer), plus `X_bar`, `Y_bar` (small) and chunked element lists (`CHUNK = 4M`
  elements, ~1-2 GB independent of emax);
* **all previous Omegas** if `scratch` is not set (one operator each; with `omega_norm_max=0.25`
  a run accumulates tens of them).

Estimate for a GPU run with `scratch` set: (14 to 24) x (one operator) + `Z_bar` + ~2 GB.
The lower end counts the operators and caches above; the upper end extrapolates the CPU measurements
below, which also include host-side temporaries (numpy index lists built on the first commutator) that
live in host memory on a GPU run.  This gives **7-10 GB at emax 10, 22-34 GB at emax 12 and 70-110 GB
at emax 14**.  These are estimates, not GPU measurements (pyimsrg was developed without access to a
GPU): measure your case with `scripts/benchmark.py --emax N --device cuda`, which prints
`torch.cuda.max_memory_allocated`, and extrapolate with a factor ~3.3 per emax step of 2 (emax 12 ->
14).  emax 12 fits comfortably on an 80 GB H100; emax 14 is at or beyond the limit of one H100 with the
current memory layout.

Measured on a laptop CPU (Intel i9-9980HK, 8 torch threads; peak resident memory, Python and torch
take ~0.35 GB of it):

| | emax 8 | emax 10 |
|---|---:|---:|
| one scalar commutator `[eta, H]` (H, eta, Z alive) | 2.7 GB | 8.1 GB |
| of which `comm222_phss` alone (increase) | 2.1 GB | 5.5 GB |
| of which `comm222_pp_hh_221ss` alone (increase) | 0.3 GB | 1.4 GB |
| `comm122ss`, `comm121ss`, `comm111ss` (increase) | < 0.15 GB | |

`comm222_phss` is also most of the commutator time (about 85% at emax 8-10).  If memory is
tight, the chunk size of its flat element lists can be lowered before the run
(`pyimsrg.commutator.pandya.CHUNK = 1 << 20`) at some cost in speed.

Host memory: interaction files are read on the host.  Only the part of a `.me2j` / NO2B file needed for
`emax` / `e3max` is read, but the NO2B 3N matrix elements and the `.me2j` arrays stay in host memory
during Hartree-Fock; request host memory accordingly (the Slurm template asks for 128 GB).

### Several GPUs: `storage_devices=`

When a run does not fit on one GPU (IMSRG(2) at emax 16, tensor operators at emax 14, the IMSRG(3f2)
corrections at emax 12), give the job more GPUs of the same node (Fir: 4 x H100 per node): the computation stays
on the first one and everything that is only stored, accumulated or read in chunks goes to the others
(`pyimsrg/devices.py`), over NVLink:

* **parked operators**: the bare Hamiltonian, H(0), the Hamiltonian saved at the last new Omega, H(s) between steps
  and after the flow, the Omegas, eta during the operator transformations, the operator being transformed, and the
  results accumulated by `bch_transform` / `bch_product` (the transformed operator, the new Omega).  They are
  brought back to the first GPU only where they are computed with (commutators, generator, normal ordering,
  writers do it automatically);
* **pooled work arrays and index lists**: the cross-coupled Z_bar, X_bar, Y_bar of the particle-hole commutators
  (scalar and tensor), the cached Pandya element lists, and all the large intermediates of the IMSRG(3f2)
  factorized commutators.

The first GPU then holds eta, Omega and the two or three operators of the commutator being evaluated, plus chunked
temporaries.  Measured where one H100 is used (`scripts/profile_memory.py`, emax 12): a scalar Magnus step peaks at
14.0 GB, of which ~8 GB operators (7 alive), 3.0 GB Z_bar and 2.1 GB cached Pandya lists; the BCH transformation
of Gamow-Teller peaks at 25.7 GB (tensor operators are twice the size of scalar ones, Z_bar 4.4 GB).  Everything
scales by ~3.3 per emax step of 2.

Measured VS-IMSRG(2) runs of Ca48 (fp shell, EM1.8/2.0 NN+3N, e3max 24, `smax=500 dsmax=0.5 omega_norm_max=0.25`,
`scratch` set, no hunter-gatherer) with the command-line driver on Fir H100s:

| emax | GPUs | operator | flow steps (time) | peak GPU memory per device | whole run |
|-----:|-----:|----------|------------------:|---------------------------|----------:|
| 14 | 2 | GamowTeller | 255 (71 min) | 41.6 / 71.8 GB | 3 h 43 min |
| 16 | 4 | Rp2 | 275 (3 h 54 min) | 66.7 / 66.5 / 64.6 / 61.1 GB | 5 h 9 min |

(memory as reported by nvidia-smi, sampled every minute; on one H100 the emax 14 flow alone peaks at 72 GB and the
Gamow-Teller transformation does not fit.)
Without hunter-gatherer every Omega written to `scratch` is applied to the operator separately; at emax 14 the
Gamow-Teller transformation through 53 Omegas takes ~2 h.  `hunter_gatherer=true` keeps one Omega.

With one GPU nothing changes (no parking, no pool).  Keep the default `storage_devices=auto` (all the other GPUs
of the job), or give a list (`cuda:1,cuda:2`), `cpu` (host memory, much slower) or `none`.

The IMSRG(3f2) factorized double commutators (the BCH correction with two-body intermediates, used for the final
transformation of H and of the operators) build cross-coupled and doubled two-body intermediates much larger than
an operator.  Measured on one H100 for Ca48 (fp shell, EM1.8/2.0, imsrg_3f2.py settings):

| emax | H transformation (scalar 3f2) | Gamow-Teller transformation (tensor 3f2) |
|-----:|------------------------------:|-----------------------------------------:|
| 10   | 22.5 GB | 34.7 GB |
| 12   | > 79 GB (out of memory) | ~125 GB (extrapolated) |

These intermediates are allocated in a storage pool (`pyimsrg/devices.py`): with several GPUs in the job they
go to the other GPUs (the one with the most free memory each time) and the computation stays on the first one,
which keeps its memory for the operators and the arithmetic; blocks and gathers are copied over NVLink.  With
one GPU nothing changes.  Ask Slurm for more GPUs on the same node (Fir: 4 x H100 per node) and keep the
default `storage_devices=auto` (command line / `run(...)`), `--storage auto` (scripts/imsrg3f2_operators.py)
or `devices.set_storage("auto")` (Python); `none`, `cpu` (host memory, slower) or a list such as
`cuda:1,cuda:2` are also accepted.

```bash
sbatch --gpus-per-node=h100:3 --mem=480G --time=12:00:00 job.sh    # emax 12, Gamow-Teller with tensor 3f2
```

The results do not depend on where the buffers live: `tests/test_multigpu.py` (two GPUs) compares the scalar,
Gamow-Teller and E2 factorized commutators with every pooled buffer on the second GPU against one GPU
(identical to 1e-13), and the emax 4 Ca48 Gamow-Teller run with all buffers on GPU 1 reproduces the
single-GPU .snt files to 1e-14; the copies cost ~10% at emax 4.  The element index lists of the tensor
recouplings are kept in host memory (~130 GB at emax 12 for Gamow-Teller): request host memory accordingly.

### Omega on disk: `scratch=`

With `scratch=/path/to/dir` each completed Omega is written to `dir/OMEGA_<pid><n>.npz` (one operator,
host copy) instead of staying on the device, exactly as `scratch` works in imsrg++.  The files are read
back when operators are transformed and are deleted at the end of the run.  Use it for emax >= 10 and
whenever `Operators=` is set.  Put it on `$SCRATCH` (or on `$SLURM_TMPDIR`, node-local and faster, if
it has room: tens of Omegas x 1.2 GB at emax 12).

## Timing

`scripts/benchmark.py` times the first commutator (which also builds the cached tables), the following
commutators, and one Magnus step (generator + BCH product + BCH transform):

```bash
python scripts/benchmark.py --emax 10 --device cuda
python scripts/benchmark.py --emax 6 --device cpu --threads 8 --profile
python scripts/benchmark.py --emax 8 --2bme H.me2j.gz --file2e1max 18 --file2e2max 36 --file2lmax 18
```

Without `--2bme` it uses random operators with the right symmetries (fast to set up at any emax).
Measured on a laptop CPU (Intel i9-9980HK, 8 threads, torch 2.2, random scalar operators, O16), with
imsrg++ on the same machine and operators for comparison (pyIMSRG `Commutator`, `OMP_NUM_THREADS=8`):

| emax | pyimsrg, one commutator | first commutator (incl. setup) | imsrg++, one commutator |
|-----:|------------------------:|-------------------------------:|------------------------:|
| 4  | 0.04 s | 0.08 s | < 0.01 s |
| 6  | 0.32 s | 0.55 s | 0.06 s |
| 8  | 2.5 s  | 3.7 s  | 0.59 s |
| 10 | 12.5 s | 18 s   | 3.0 s  |

On a CPU pyimsrg is about 4x slower than imsrg++ at emax 8-10; the GPU is the intended target.  The
time is dominated by `comm222_phss` (86% at emax 10), and within it by the inverse Pandya
transformation: a sequence of memory-bound gathers over every (matrix element, J') pair, which is
what GPUs do well.  A Magnus step costs a few commutators (the generator update is negligible); a full
flow takes a few hundred steps.

Measured on GPUs (`scripts/benchmark.py`, random scalar operators, O16; one commutator after the first;
peak = `torch.cuda.max_memory_allocated` over the benchmark, which includes one Magnus step):

| emax | H100 80 GB (Fir), torch 2.14 | A30 24 GB (subMIT), torch 2.11 | peak GPU memory | first commutator (H100, incl. setup) |
|-----:|-----:|-----:|-----:|-----:|
| 6  | 0.057 s | 0.093 s | 0.35 GB | 0.4 s |
| 8  | 0.083 s | 0.150 s | 1.1 GB  | 1.4 s |
| 10 | 0.165 s | 0.351 s | 4.0 GB  | 6.7 s |
| 12 | 0.48 s  | 1.21 s  | 14.5 GB | 24 s  |
| 14 | 1.56 s  | (does not fit) | 47 GB | 80 s |

So one H100 is about 18x faster per commutator than imsrg++ on 8 laptop cores at emax 10, and emax 14
fits on one 80 GB card.  CPU and GPU results agree to ~5e-16 (relative).

### VS-MBPT vs VS-IMSRG

`scripts/vs_mbpt.py --imsrg` runs the 4th-order VS-MBPT (`solver/mbpt.py`) and the VS-IMSRG(2) of
imsrg_toolkit (Magnus, atan core then shell-model-atan valence decoupling) from the same HF Hamiltonian.
Ca48, fp-shell, EM1.8/2.0 NN+3N (e3max 24), hw 16, one H100 on Fir (Nov 2026; emax 14 VS-IMSRG from an
earlier run of the same calculation, job 5547273):

| | emax 10 | emax 12 | emax 14 |
|---|---:|---:|---:|
| read 2N + 3N files | 262 s | 638 s | 1082 s |
| HF + normal ordering | 11 s | 25 s | 63 s |
| VS-MBPT, H to 4th order (13 commutators) | 11.6 s | 38 s | 127 s |
| VS-IMSRG, H (~1190 commutators) | 250 s | 726 s | 2448 s |
| VS-MBPT / VS-IMSRG, Rp2 | 2.2 s / 48 s | 6.0 s / 147 s | 18.6 s / 504 s |
| VS-MBPT / VS-IMSRG, E2 and GamowTeller | 43 s / 577 s, 25 s / 345 s | | |
| whole job, VS-MBPT / VS-IMSRG (H and Rp2) | | | 22 min / 70 min |
| peak GPU memory (whole job) | 20 GB | 27 GB | 72 GB |
| core energy: MBPT 2nd / 3rd / 4th order, VS-IMSRG (MeV) | -333.67 / -340.85 / -342.03, -338.80 | -333.97 / -341.21 / -342.39, -339.15 | -334.01 / -341.24 / -342.39, -339.19 |

Most of the VS-MBPT time for H is the one-time setup of the commutator tables in the first two-body
commutator (24 s of the 38 s at emax 12; orders 3 and 4 together take 3.8 s), and a VS-MBPT run is
dominated by reading the interaction files.  On the laptop CPU (16 threads, Ca48 0hw-shell) VS-MBPT
gives H 70-110x faster than the VS-IMSRG at emax 4-8 (0.7 s / 81 s, 6.2 s / 441 s, 41 s / 3761 s).

Possible further speed-ups, not done: fusing the gathers of the Pandya transformations with
`torch.compile` (or a custom kernel), and computing the inverse transformation once per orbit
quadruple for all J (each Z_bar element is currently gathered once per J).

## Slurm on Fir

[scripts/slurm_fir.sh](../scripts/slurm_fir.sh) is a template for one H100:

```bash
sbatch scripts/slurm_fir.sh                                     # defaults: N14 p-shell, emax 10, NN+3N
sbatch --time=24:00:00 scripts/slurm_fir.sh emax=12 Operators=Rp2,E2
```

It loads `python/3.11`, activates the virtual environment from the README, sets `device=cuda` and a
per-job `scratch` directory, and passes any extra `key=value` to `pyimsrg` (a later value overrides an
earlier one).  The essential lines are:

```bash
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
module load python/3.11
source $HOME/envs/pyimsrg/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun pyimsrg <key=value ...> scratch=$HOME/scratch/pyimsrg_omega/$SLURM_JOB_ID device=cuda
```

To reuse a `goUniversal.py` workflow, set `exe` to the `pyimsrg` console script, add
`ARGS['device'] = 'cuda'`, and replace its `#SBATCH` header by the GPU lines above (one GPU and a
few CPUs instead of 48 OpenMP threads and 187 GB).

Before production, check the installation on a GPU node:

```bash
salloc --gpus-per-node=h100:1 --cpus-per-task=4 --mem=32G --time=1:00:00
module load python/3.11 && source $HOME/envs/pyimsrg/bin/activate
cd pyimsrg && pytest --device cuda    # tests needing pyIMSRG skip if it is not built there
```

## Notes

* `OMP_NUM_THREADS` controls the host-side threads (file reading, HF, 3N).  On a GPU node a few
  threads are enough.  When the imsrg++ Python bindings are loaded in the same process (tests only),
  it must be 1, otherwise the two OpenMP runtimes crash.
* Results on the GPU are expected to agree with the CPU to rounding (same float64 algorithms, different
  summation order); `pytest --device cuda` checks every component against imsrg++.

## Shell model (pyimsrg.shellmodel) on a GPU

Memory of a diagonalization of M-scheme dimension D (float64):

* the Lanczos basis: (m + 1) vectors of D numbers, m = max(2k + 20, 30) for k states of one J^pi
  (31 vectors for one state, 8 D bytes each);
* a few work vectors (the H and J^2 applications, the J projection, the intermediate M+1 basis of J_+);
* the plans: index tensors of the species maps (int64), about (number of jumps per determinant) x (number of
  determinants) per species and word type, small compared to the vectors for large D;
* the work arrays of the GEMMs, bounded by `pyimsrg.shellmodel.engine.CHUNK_ELEMENTS` (2^25 elements on a CPU,
  `CHUNK_ELEMENTS_GPU` = 2^27 on a GPU, 1 GB each; lower it if memory is short).

So D up to about 2-3e8 fits on an 80 GB H100 with the Lanczos vectors on the GPU.  Beyond, keep the Lanczos
vectors in host memory (`store_device=cpu` in `ShellModel`, `sm_store_device=cpu` in a pyimsrg run,
`--store-device cpu` in `scripts/benchmark_shell.py`): the reorthogonalization then runs on the host
(32 (m + 1) D bytes of host memory traffic per Lanczos step) and only the vector being multiplied is copied to
the GPU.  `scripts/benchmark_shell.py` prints the time of one H application, of one J^2 application and of
one J projection, the diagonalization and the peak GPU memory for a given nucleus.

Every Lanczos vector is J-projected (as KSHELL): at M = J the states of J are the kernel of J_+, and
P x = x - J_- y with (J_+ J_-) y = J_+ x solved by conjugate gradients on the M+1 basis (at most J_max - M
iterations of two one-body passes).  A projection costs about one H application for the largest spaces.

Measured on one H100 (Fir, `scripts/benchmark_shell.py`, lowest 0+ state(s), float64):

| nucleus (interaction) | M-scheme dim | plan setup | one H | one projection | Lanczos steps | solve | peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ti48 (GXPF1A) | 6.3e5 | 2.6 s | 0.039 s | 0.07 s | 60 | 5.8 s | 0.5 GB |
| Cr48 (GXPF1A), 3 states | 2.0e6 | 1.0 s | 0.071 s | 0.14 s | 100 | 17 s | 1.0 GB |
| Zn70 (JUN45) | 4.8e6 | 89 s | 0.22 s | 0.20 s | 60 | 26 s | 6.4 GB |
| Ge76 (JUN45) | 1.7e7 | 15 s | 0.70 s | 0.37 s | 75 | 80 s | 7.6 GB |
| Fe52 (GXPF1A) | 1.1e8 | 6 s | 1.06 s | 1.26 s | 75 | 184 s | 42 GB |
| Se76 (JUN45), vectors on the host | 6.8e8 | 71 s | 14.3 s | 11.9 s | | (~35 min estimated) | 56 GB |

The plan setup (species maps, built on the host with numpy) is largest for big neutron spaces (Zn70: 6.5e5
neutron determinants); it is done once per nucleus, M and parity.  On a laptop CPU (8 threads) one H
application for Ti48 takes 1.7 s (45x slower): the dense GEMMs over the words suit a GPU.
