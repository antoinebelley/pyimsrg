#!/bin/bash
# pyimsrg GPU job for the Alliance Canada cluster Fir (H100 nodes).
#
# usage:  sbatch scripts/slurm_fir.sh [key=value ...]
#
# The key=value arguments are appended to the defaults below (a later value overrides an earlier
# one, Operators=... accumulate), e.g.
#   sbatch --time=24:00:00 scripts/slurm_fir.sh emax=12 reference=Ca48 valence_space=fp-shell A=48
#
# One H100 (80 GB) is enough up to emax=12; emax=14 is at or beyond the limit of one H100 (see the
# memory estimates in docs/hpc.md).  pyimsrg uses a single GPU, so request one GPU per job.
#
# Add sm_states=... (and sm_nucleus, sm_daughter, sm_daughter_states) to diagonalize the valence-space
# Hamiltonian and evaluate the operators on the same GPU at the end of the run (no KSHELL job), e.g.
#   sbatch scripts/slurm_fir.sh ... Operators=M0nu_GT_7.72_none sm_nucleus=Ca48 sm_states=0+1 sm_daughter=Ti48
# Adjust --account, --time and --mem to your allocation and case.
#
#SBATCH --job-name=pyimsrg
#SBATCH --account=rrg-holt
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log

set -euo pipefail

module load python/3.11
source "${PYIMSRG_ENV:-$HOME/envs/pyimsrg}/bin/activate"   # created as in README.md

# CPU threads for the host-side work (interaction files, Hartree-Fock, 3N)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

INTERACTIONS=${INTERACTIONS:-$HOME/projects/rrg-holt/Interactions}
RESULTS=${RESULTS:-$HOME/scratch/pyimsrg_results}
# Omega is written to a per-job directory under OMEGA_BASE when omega_norm_max is exceeded (one 2b
# operator per file: 1.2 GB at emax 12); pyimsrg deletes its Omega files at the end of the run and the
# per-job directory is removed when the job exits.  OMEGA_BASE=$SLURM_TMPDIR (node-local disk) is
# faster if it is large enough for the run.
OMEGA_BASE=${OMEGA_BASE:-$HOME/scratch/pyimsrg_omega}
OMEGA_SCRATCH="$OMEGA_BASE/pyimsrg_omega_${SLURM_JOB_ID:-$$}"
mkdir -p "$RESULTS" "$OMEGA_BASE"
mkdir "$OMEGA_SCRATCH"                      # fails if it already exists: never reuse or delete a foreign directory
trap 'rm -rf -- "$OMEGA_SCRATCH"' EXIT      # only the directory created just above

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"

ARGS=(
  2bme="$INTERACTIONS/TwBME-HO_NN-only_N3LO_EM500_srg1.80_hw16_emax18_e2max36.me2j.gz"
  file2e1max=18 file2e2max=36 file2lmax=18
  3bme="$INTERACTIONS/NO2B_ThBME_EM1.8_2.0_3NFJmax15_IS_hw16_ms18_36_24.stream.bin"
  3bme_type=no2b file3e1max=18 file3e2max=36 file3e3max=24
  LECs=EM1.8_2.0
  emax=10 e3max=24 hw=16
  A=14 reference=N14 valence_space=p-shell
  method=magnus smax=500 dsmax=0.5 omega_norm_max=0.25
  basis=HF freeze_occupations=true
  scratch="$OMEGA_SCRATCH"
  device=cuda
)

cd "$RESULTS"
srun pyimsrg "${ARGS[@]}" "$@"

echo "done $(date)"
