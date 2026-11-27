# Conventions

pyimsrg uses exactly the conventions of imsrg++, so that any matrix element can be compared with the
C++ code (the tests do this through `tests/reference/cpp_bridge.py`).  This page collects them.

## Single-particle orbits

Harmonic-oscillator orbits `|n l j tz>` are ordered (`ModelSpace.Init`, `pyimsrg/modelspace.py`):

1. by `N = 2n + l` from 0 to `emax`,
2. for fixed `N`, by `l = N, N-2, ...`,
3. for fixed `l`, `j = l + 1/2` before `j = l - 1/2`,
4. protons (`tz2 = -1`) have even indices, the neutron partner is `proton + 1`.

So `0: p0s1, 1: n0s1, 2: p0p3, 3: n0p3, 4: p0p1, 5: n0p1, 6: p0d5, ...`.  The arrays
`ms.n, ms.l, ms.j2, ms.tz2, ms.occ, ms.cvq` hold the quantum numbers (`j2 = 2j`, `tz2 = 2tz`), the
occupation in the reference and the class (0 core, 1 valence, 2 excluded "q-space").  `ms.holes`,
`ms.particles`, `ms.core`, `ms.valence`, `ms.qspace` are index lists.  Labels such as `p0p3` are
`p/n`, `n`, `l` letter, `2j`.

## Two-body channels and kets

A two-body channel is `(J, parity, Tz)` with

```
ch = 6*J + 2*(Tz + 1) + parity        Tz = (tz2_p + tz2_q)/2 in {-1, 0, 1}
```

(`modelspace.channel_index`, inverse `unpack_channel_index`).  A channel holds the kets `|pq J>` with
`p <= q`, `e_p + e_q <= e2max`, and `p == q` only for even `J` when `p, q` are identical nucleons
(Pauli).  `TwoBodyChannel` stores `p, q, nkets` and the index lists of the kets per occupation and
core/valence/q class (`kets_pp, kets_hh, kets_ph, kets_cc, kets_vc, kets_qc, kets_vv, kets_qv, kets_qq`,
`occ_hh`, ...).  `ms.ket_local[J, p, q]` gives the position of `{p, q}` inside its channel (for both
orders; `-1` if absent) and `ms.pair_channel(J, p, q)` its channel.

Kets are normalized and antisymmetrized.  Exchanging the orbits gives

```
|qp J> = (-1)^((j2p + j2q)/2 + 1 + J) |pq J>          (ms.pair_phase)
```

`Operator.get_tbme_norm(Jb, Jk, a, b, c, d)` returns normalized elements for any order of the labels;
`get_tbme` returns the unnormalized ones, `sqrt((1+d_ab)(1+d_cd))` times the normalized element.

### Cross-coupled (Pandya) channels

The particle-hole channels (`ms.cc_channels`) use the same index formula with
`Tz = |tz2_p - tz2_q|/2 in {0, 1}` and no Pauli rule.  They contain the pairs `p <= q`; the reversed
pair `(q, p)` with `q > p` has local index `cc_local(p, q) + nkets` (`ms.cc_local[J, p, q]`), which is
how the C++ code lays out `X_bar` with `2*nkets` columns.

## Operators

`Operator(ms, rank_J, rank_T, parity, particle_rank=2, herm=1, reduced=None)`:

* `zero`: python float,
* `one`: dense `norb x norb` tensor; only the elements allowed by the symmetries are nonzero
  (`ms.one_body_structure(rank_J, rank_T, parity)` is the port of `Operator::SetUpOneBodyChannels`),
* `two`: `TwoBodyME`, all two-body blocks in one flat float64 tensor `two.data`.

`herm` is `+1` (hermitian), `-1` (anti-hermitian, e.g. the generator and Omega) or `0`.

### Two-body block layout

`BlockLayout` (one per `(rank_J, rank_T, parity)`, cached in `ms.cache`) lists the blocks
`(ch_bra, ch_ket)` with **ch_bra <= ch_ket** that are allowed:

```
Triangle(J_bra, J_ket, rank_J)   and   |Tz_bra - Tz_ket| == rank_T   and   P_bra + P_ket + parity even
```

Block `ib` is the dense `nkets(ch_bra) x nkets(ch_ket)` matrix `two.block(ib)` (row-major view into
`two.data` at `layout.offsets[ib]`).  Elements with `ch_bra > ch_ket` are not stored; they follow from

```
<bra| O |ket>  =  (-1)^(J_bra - J_ket) * herm * <ket| O |bra>
```

For a scalar operator only the diagonal blocks `(ch, ch)` exist, and within a block both triangles are
stored (the block is symmetric / antisymmetric for `herm = +1 / -1`).

### Reduced matrix elements

Operators with `rank_J > 0`, `rank_T > 0` or odd parity are stored as **reduced** matrix elements by
default (`op.reduced = True`), with the Edmonds convention of imsrg++

```
<j m| T^k_q |j' m'> = (-1)^(j - m) ( j  k  j' ; -m  q  m' ) <j || T^k || j'>
```

For one-body elements the hermiticity relation becomes `<b||T||a> = (-1)^(j_a - j_b) herm <a||T||b>`
(`op.one_body_flip_phase()`, `op.symmetrize_one_body()`); two-body blocks use the phase above.

A rank-0 operator that changes parity or isospin is reduced as well.  `make_not_reduced()` (rank_J = 0
only) divides one-body rows by `sqrt(2j_bra+1)` and two-body blocks by `sqrt(2J_bra+1)`;
`make_reduced()` multiplies.  The commutators work on the non-reduced form of rank-0 operators
(`commutator/__init__.py`) and reduce the result again, exactly like `Commutator::Commutator`.

The rank_T > 0 operators are not isospin-reduced: the isospin rank only fixes `|Tz_bra - Tz_ket|`
(proton-neutron basis throughout).

### Norms

`op.norm()`, `one_body_norm()`, `two_body_norm()` reproduce `Operator::Norm` and friends exactly,
including the degeneracy weights (`(2J+1)` for non-reduced, `1/(2 rank_J + 1)` for reduced
operators, factor 2 for off-diagonal blocks) and the integer arithmetic of `OneBodyNorm`.  The norms
drive the adaptive Magnus step and BCH convergence, so they must agree to reproduce the flow.

## Normal ordering

`normal_order(op, sign, occupied)` (port of `Operator::DoNormalOrdering2`) with the occupations
`ms.occ` of the orbits in `occupied` (holes for the reference, core for the valence-space output):

```
E0    += sign * sum_k (2j_k+1) n_k O1_kk + sum_{k<=l} sum_J (2J+1) n_k n_l O2^J_klkl   (scalars)
O1_ab += sign * sum_h n_h sum_J (2J+1)/(2j_a+1) O2^J_ahbh                           (non-reduced)
O1_ab += sign * sum_h n_h hatfactor (-1)^(ja+jh+J'+k) {J J' k; jb ja jh} O2_ahbh      (reduced)
```

## Angular momentum

`pyimsrg/angmom/wigner.py` evaluates 3j/6j/9j symbols exactly with rational arithmetic (cached);
`sixj_array` is a vectorized float64 Racah formula used to build tables.  The dense 6j table of the
commutators (`commutator/tables.py`) zeroes entries with `|6j| < 1e-8`, as imsrg++ does in its 6j
cache: this affects results at the 1e-10 level and is needed to reproduce the C++ numbers.
Moshinsky brackets (`angmom/moshinsky.py`) follow `ModelSpace::GetMoshinsky` including its
canonicalization of the arguments.

## What lives where (GPU vs host)

All the work inside the IMSRG flow is vectorized torch on `config.device` (CPU or CUDA) in float64:

| on `config.device` | on the host (numpy / python) |
|--------------------|------------------------------|
| `Operator.one`, `Operator.two.data` (every operator, generator, Omega) | `ModelSpace`: orbit arrays, channel and ket lists, `BlockLayout` metadata |
| `DeviceTables` (`commutator/tables.py`): j2, l, tz2, ket/cc local indices, channel indices, exchange phases, dense 6j table | file readers (`io/me2j.py`, `io/no2b.py`, `io/miyagi.py`) and writers (`io/shellmodel.py`) |
| `LayoutTables`, norm weights, contraction index lists (`kernels.py`), Pandya element lists (`commutator/pandya.py`) | Wigner symbols, Moshinsky brackets, operator construction (`observables/*`) |
| all commutator terms, normal ordering, generators, BCH, Magnus, HF basis transformation of operators | Hartree-Fock self-consistency loop on `norb x norb` matrices, NO2B 3N storage and its contractions |

Index lists are int64 tensors (orbit labels stored as int16 in the large Pandya lists); python loops
run over channels, channel pairs and intermediate `J`, never over matrix elements.  Large flat
element lists are processed in chunks (`CHUNK` elements) to bound temporary memory on GPUs.

The Omegas written to `scratch=` are `.npz` files (host copies), reloaded on the device when the
operators are transformed.

## Deliberate differences from imsrg++

pyimsrg reproduces imsrg++ to round-off, including its numerical quirks (6j/9j cuts, the integer
arithmetic of the norms, the `1e-16` cut of the 0vbb relative integrals, ...).  It departs from it
only where the C++ result is wrong and no production run depends on it:

* **Non-hermitian scalar commutators** (`herm=0`, never produced by the driver).  The imsrg++ terms
  use (anti)hermiticity shortcuts, and apply them to `herm=0` operators as well.
  `commutator_scalar_scalar` splits a non-hermitian operator into its hermitian and anti-hermitian
  parts instead, so `[X, Y]` is exact and bilinear (`tests/test_commutator_scalar.py`).
* **Normal ordering of anti-hermitian reduced tensors** (`herm=-1`, `rank_J > 0`, never produced by
  the driver).  imsrg++ leaves a non-zero, unphysical one-body diagonal, which grows each time the
  operator is normal ordered.  pyimsrg gives the anti-symmetric matrix (zero diagonal); the
  off-diagonal and two-body parts agree with imsrg++.
* **Arithmetic on 16-bit NO2B storage** (`no2b_precision=half`, imsrg++ mode `no2bhalf`).  imsrg++
  rounds every product and sum back to 16 bits (half.hpp), so `w1 V1 + w2 V2` carries about three
  significant digits per term.  pyimsrg promotes the storage to 32 bits on the first scale or add
  (the elements read from the files are the same); `ThreeBodyNO2B.round_half_arithmetic = True`
  restores the imsrg++ rounding and its numbers exactly (`tests/test_compat.py`).
* **`DGTRLocal` at emax >= 8.**  The centre-of-mass factor is an alternating sum of Talmi
  coefficients with severe cancellation.  pyimsrg sums it exactly; imsrg++ loses up to 1e-4 relative
  accuracy at `2N+Lambda = 24` (see the `observables/m0nu.py` docstring).
* **Two-body count in scalar operator `.snt` files** (`WriteTokyo` with mode `op`).  imsrg++ counts the
  two-body elements above the 1e-7 x norm threshold before averaging each pn element with its isospin
  partner, then writes the averaged elements that pass the threshold, so the count in the header can be
  larger than the number of lines that follow (Ca48 fp-shell Rp2 at emax 10: 518 announced, 516
  written).  pyimsrg writes the number of lines it writes.  The elements are the same.
