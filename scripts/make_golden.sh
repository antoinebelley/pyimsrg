#!/usr/bin/env bash
# Regenerate the imsrg++ reference ("golden") results used by tests/test_golden.py.
#
# usage: scripts/make_golden.sh [--production] [OUTDIR]
#
#   OUTDIR        where to put the results (default: tests/data/golden)
#   --production  also run N14 emax=4 with the NN+3N production files (needs ~1 min with
#                 16 threads, plus the interaction files under $INTERACTIONS)
#
# Environment:
#   IMSRG_EXE     imsrg++ binary   (default /Users/antoinebelley/Documents/TRIUMF/imsrg/src/imsrg++)
#   INTERACTIONS  directory of the production interaction files
#
# Each case is run in a scratch directory; the log and the files written to output/ are
# copied to OUTDIR/<case>/.  Only the numbers in the .snt files are compared by the tests,
# the first line (code version) is ignored.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
EXE="${IMSRG_EXE:-/Users/antoinebelley/Documents/TRIUMF/imsrg/src/imsrg++}"
INTERACTIONS="${INTERACTIONS:-/Users/antoinebelley/Documents/TRIUMF/Interactions}"
ME2J="$ROOT/tests/data/N3LO_EMN500_srg2.0_eMax02_hwHO020.me2j"

PRODUCTION=0
OUTDIR="$ROOT/tests/data/golden"
for a in "$@"; do
  case "$a" in
    --production) PRODUCTION=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) OUTDIR="$a" ;;
  esac
done

[ -x "$EXE" ] || { echo "imsrg++ binary not found: $EXE (set IMSRG_EXE)"; exit 1; }
mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

run_case() {   # run_case NAME key=value ...
  local name="$1"; shift
  echo "=== $name"
  mkdir -p "$WORK/$name/output"
  ( cd "$WORK/$name" && "$EXE" "$@" > imsrg++.log 2>&1 ) || { echo "imsrg++ failed, see $WORK/$name/imsrg++.log"; tail -20 "$WORK/$name/imsrg++.log"; exit 1; }
  rm -rf "$OUTDIR/$name"
  mkdir -p "$OUTDIR/$name"
  cp "$WORK/$name/imsrg++.log" "$OUTDIR/$name/"
  find "$WORK/$name/output" -name '*.snt' -exec cp {} "$OUTDIR/$name/" \;
  grep -E "^EHF|Core Energy|IMSRG:" "$WORK/$name/imsrg++.log" || true
}

SMALL=(2bme="$ME2J" emax=2 file2e1max=2 file2e2max=4 file2lmax=2 hw=20 method=magnus smax=50)

# single reference O16: E0 = -146.751359317 (last line of the flow table)
run_case o16_e2 "${SMALL[@]}" A=16 reference=O16 valence_space=O16

# valence-space N14 p-shell: effective interaction .snt
run_case n14_pshell_e2 "${SMALL[@]}" A=14 reference=N14 valence_space=p-shell

# same, plus consistently evolved operators (scalar and tensor .snt files)
run_case n14_pshell_e2_ops "${SMALL[@]}" A=14 reference=N14 valence_space=p-shell Operators=Rp2,E2,Fermi,GamowTeller

# HF only, C12: the occupations oscillate between p3/2 and p1/2, DIIS hits singular B matrices
# (arma::solve falls back to an approximate solution): EHF = -57.1571632
run_case c12_hf_e2 "${SMALL[@]}" A=12 reference=C12 valence_space=C12 method=HF

if [ "$PRODUCTION" = 1 ]; then
  NN="$INTERACTIONS/TwBME-HO_NN-only_N3LO_EM500_srg1.80_hw16_emax18_e2max36.me2j.gz"
  NNN="$INTERACTIONS/NO2B_ThBME_EM1.8_2.0_3NFJmax15_IS_hw16_ms18_36_24.stream.bin"
  run_case n14_pshell_e4_3n 2bme="$NN" 3bme="$NNN" LECs=EM1.8_2.0 \
    file2e1max=18 file2e2max=36 file2lmax=18 file3e1max=18 file3e2max=36 file3e3max=24 3bme_type=no2b \
    emax=4 e3max=24 hw=16 A=14 reference=N14 valence_space=p-shell method=magnus smax=500 dsmax=0.5 \
    omega_norm_max=0.25 freeze_occupations=true basis=HF Operators=Rp2,E2,Fermi,GamowTeller
fi
echo "golden files written to $OUTDIR"
