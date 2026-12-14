# Porting map: imsrg++ -> pyimsrg

C++ paths are relative to `imsrg/src`, Python paths to `src/pyimsrg`.  "Verified" means compared with the
C++ code (Python bindings `pyIMSRG` or the `imsrg++` binary) in `tests/`, to ~1e-10 relative or better.

## Program flow and input

| imsrg++ | pyimsrg | notes |
|---------|---------|-------|
| `imsrg++.cc` (`main`) | `driver.py`: `run`, `build_modelspace`, `_check_supported` | same sequence: model space, interaction, HF, normal ordering, Magnus (core then valence), re-normal-ordering w.r.t. the core, `.snt`/`.int` output, operators |
| `Parameters.hh` (`Parameters`, `DefaultFlowFile`, `DefaultIntFile`) | `parameters.py`: `Parameters`, `default_flowfile`, `default_intfile` | same keys, defaults and `istringstream` parsing quirks; extra keys `device`, `verbose`. Verified (file names incl. `setprecision(0)` of hw) |
| command line `imsrg++ key=value ...` | `cli.py`: `main` (console script `pyimsrg`) | |
| `PhysicalConstants.hh` | `physconst.py` | same values |
| `IMSRGProfiler.cc` | `config.py`: `Profiler` | timers/counters only |

## Model space and operators

| imsrg++ | pyimsrg | notes |
|---------|---------|-------|
| `ModelSpace.cc`: `ModelSpace(emax, ref, valence)`, `Init`, `GetOrbitsAZ`, `SetReference`, `ValenceSpaces`, `String2Qnumbers` | `modelspace.py`: `ModelSpace`, `init`, `get_orbits_AZ`, `set_reference_occupations`, `set_reference_to_core`, `string_to_qnumbers` | verified (orbits, occupations, core/valence/q classes, channels, kets) |
| `TwoBodyChannel.cc`: `TwoBodyChannel`, `TwoBodyChannel_CC`, `GetLocalIndex` | `modelspace.py`: `TwoBodyChannel`, `ms.channels`, `ms.cc_channels`, `ms.ket_local`, `ms.cc_local` | dense lookup tables instead of maps |
| `ModelSpace::GetTwoBodyChannelIndex`, `phase` in `GetTBME` | `modelspace.channel_index`, `ms.pair_channel`, `ms.pair_phase`, `ms.cc_pair_channel` | |
| `Operator.cc`: `Operator`, `operator+=` ..., `Erase`, `Norm`, `OneBodyNorm`, `TwoBodyNorm`, `MakeReduced`, `MakeNotReduced`, `Symmetrize/AntiSymmetrize` | `operator.py`: `Operator`, arithmetic, `axpy`, `erase`, `norm`, `one_body_norm`, `two_body_norm`, `make_reduced`, `make_not_reduced`, `symmetrize_one_body` | verified (norms, reduced/non-reduced) |
| `Operator::SetUpOneBodyChannels` | `ModelSpace.one_body_structure`, `one_body_mask` | |
| `TwoBodyME.cc`: storage (`MatEl`), `GetTBME_J_norm`, `GetTBME_J`, `Norm`, `Set_pn_TBME_from_iso` | `operator.py`: `BlockLayout`, `TwoBodyME` (flat tensor), `get_tbme_norm`, `get_tbme`, `norm_weight_vector`; `io/me2j._set_pn_from_iso` | |
| `Operator::DoNormalOrdering2`, `UndoNormalOrdering`, `DoNormalOrderingCore`, `UndoNormalOrderingCore`, `ReNormalOrderCore` | `normal_ordering.py`: `normal_order`, `do_normal_ordering`, `undo_normal_ordering`, `do/undo_normal_ordering_core`, `renormal_order_core` | scalar and non-reduced: verified; reduced (tensor) branch delegates to `tensor_kernels.reduced_no_contraction` |
| `Operator::GetMP2_Energy` | `solver/magnus.py`: `mp2_energy` | verified |
| `Operator::GetMP3_Energy`, `GetMP2_3BEnergy` | `solver/magnus.py`: `mp3_energy`; `compat.Operator.GetMP2_3BEnergy` (zero for NO2B storage, as in imsrg++) | verified (pp, hh and ph terms) |

## Commutators (IMSRG(2))

| imsrg++ (`Commutator/Commutator.cc`) | pyimsrg | notes |
|---------|---------|-------|
| `Commutator::Commutator` (dispatch, reduced/non-reduced handling) | `commutator/__init__.py`: `commutator` | |
| `CommutatorScalarScalar` | `commutator/scalar.py`: `commutator_scalar_scalar` | verified |
| `comm110ss`, `comm220ss`, `comm111ss` | `commutator/scalar.py`: same names | verified per term, random operators, hermitian and anti-hermitian |
| `comm121ss` | `commutator/scalar.py`: `comm121ss` (uses `kernels.Contraction12`) | verified |
| `comm122ss` | `commutator/scalar.py`: `comm122ss`, `Lifted1b` (one-body operator lifted to sparse two-body matrices) | verified |
| `comm222_pp_hh_221ss` (with `ConstructScalarMpp_Mhh`) | `commutator/scalar.py`: `comm222_pp_hh_221ss` | verified |
| `comm222_phss`, `DoPandyaTransformation_SingleChannel_XandY`, `AddInversePandyaTransformation` | `commutator/pandya.py`: `comm222_phss`, `pandya_forward` (`ForwardList`), `add_inverse_pandya` (`InverseList`) | verified; all channels in one flat element list, loop over intermediate J only |
| (no counterpart: imsrg++ always evaluates every term) | `commutator/scalar.py`: `_drop_zero_two_body` | the two-body x two-body terms are skipped when one operand has an identically zero two-body part (e.g. `[Omega, H0]` with a one-body H0); same result |
| per-element 6j / channel / phase lookups (`AngMom` cache, `GetTBME`) | `commutator/tables.py`: `DeviceTables` (dense 6j, ket/channel/phase tables), `LayoutTables`, `scalar_tbme_gather` | 6j entries < 1e-8 set to zero as in imsrg++ |
| `CommutatorScalarTensor` and `comm111st`, `comm121st`, `comm122st`, `comm222_pp_hh_221st`, `comm222_phst` (`Commutator/TensorCommutators.cc`), `DoTensorPandyaTransformation`, `AddInverseTensorPandyaTransformation` | `commutator/tensor.py`: `commutator_scalar_tensor`, `commutator_scalar_scalar_general` | verified against the C++ term functions (~1e-14) and the E2/Fermi/GT `.snt` goldens |
| tensor normal ordering (reduced branch of `DoNormalOrdering2`) | `tensor_kernels.py`: `reduced_no_contraction` | verified (~1e-14); see conventions.md for the anti-hermitian diagonal |
| `FactorizedDoubleCommutator.cc`: `comm223_231`, `comm223_232`, `comm223_231_chi1b`, `comm223_232_chi1b`, `comm223_231_chi2b`, `comm223_232_chi2b`, `SetUse_1b/2b_Intermediates`, `SetUse_GooseTank_only_1b` | `commutator/factorized.py`: same names, module switches | verified per topology (random operators, 4 model spaces, ~1e-16 relative); chi1b with channel products, `Contraction12` and `Lifted1b`; chi2b with full cross-coupled matrices (`FullPandya`, `pandya_full`) and one recoupling engine (`_recouple`); `comm223_232_chi2b` follows the compact formulation of the reference (its isospin-changing branch), which equals the long scalar code |
| (not in imsrg++) factorized double commutators for J-tensor and isospin-changing Gamma | `commutator/factorized_tensor.py` (dispatched by `factorized.comm223_231/232`) | Lambda = 0: equal to each scalar topology; Lambda = 1-3, both parities, isospin rank 0, 1, 2: equal to imsrg++ `comm231st + comm232st` of `comm223st` (E3max = 3 emax) to ~1e-15; CC blocks of a T > 0 operator join channels of different \|Tz\| (`cc_tz_allowed`); tensor Pandya `pandya_t` (9j, DoTensorPandyaTransformation convention) and its inverse `inv_pandya_t` (checked: inverse of the forward, Lambda = 0 limit, CC trace identity) |
| (not in imsrg++) [A, [B, Gamma]_3b]_{1b,2b} with distinct outer A and inner B; split-Omega IMSRG(3f2) cross terms [Omega_a, [Omega_b, F_b]_3b] | `factorized.comm223_231/232(..., inner=B)` (`ROLES` of each term, scalar and tensor); `bch.bch_transform(carried=, want_F=)`, `bch.set_use_cross_terms`; `IMSRGSolver.cross_pairs` | kernels equal imsrg++ `comm231 + comm232` of `comm223(B, Gamma)` (explicit 3b, E3max = 3 emax) to ~1e-15, scalar and tensor; equal-split identity to rounding; H(s) of a split flow = transform(H(0)) (`tests/test_factorized_cross.py`) |
| `IMSRG3Commutators.cc`: the 13 scalar terms `comm330ss` ... `comm333_pph_hhpss`, `Commutator::SetUseIMSRG3`, `SetUseIMSRG3N7`, `SetUseIMSRG3_MP4`, `SetThreebodyThreshold` | `commutator/imsrg3.py` (same names), `threebody.py` (pn three-body storage, ket expansion with recoupling) | each term vs the bindings (O16/He6, E3max 4/6, both hermiticities, ~1e-16); flows with `IMSRG3=true` vs the imsrg++ binary at every step (O16, He4, He6 + p-shell); comm232ss, comm223ss and the particle-hole terms through index plans cached per model space |
| `Generator::ConstructGenerator_SingleRef_3body`, `ConstructGenerator_ShellModel_3body` | `Generator._set_3b` | through the flows above |
| `TensorCommutators.cc`: the 12 tensor IMSRG(3) terms `comm331st` ... `comm333_pph_hhpst`, `Commutator::SetUseIMSRG3_Tensor`, `SetUseIMSRG3N7_Tensor`, the IMSRG(3) part of `CommutatorScalarTensor` | `commutator/imsrg3t.py` (same names), switches in `commutator/imsrg3.py` (`set_use_imsrg3_tensor`, `set_use_imsrg3_n7_tensor`), dispatch in `tensor.commutator_scalar_tensor` | each term isolated in `CommutatorScalarTensor` vs the bindings (He6/O16, Lambda 0-3, both parities and hermiticities, E3max 2-4, ~1e-13; `comm333_pph_hhpst` 1e-8 - 2e-6 for Lambda > 0, E3max >= 3, see README); imsrg++ typo in `comm233_pp_hhst` (`Triangle(twoj1, 2*Lambda, twoj1)`) reproduced only with `cpp_compat_233pp`; isospin rank 0 only; the terms above n^7 as cross-coupled products with pairs treated as particles, plans cached per model space |
| `imsrg3_at_end`, `imsrg3_no_qqq`, `DaggerCommutators.cc` | not ported | rejected by `_check_supported` where reachable |
| `Commutator232.cc` (`comm232ss_expand_impl_full/red`, the alternative "expand" comm232ss) | not ported | not called by imsrg++ (`comm232ss_expand_full/reduced` are commented out); the comm232ss that imsrg++ runs, `comm232ss_srs_optimized_old`, is ported (`imsrg3._Plan232`) |
| `comm232ss_slow` and the IMSRG(3) terms of scalar commutators that change parity or isospin | not ported | `commutator()` raises `NotImplementedError` for such operators when IMSRG(3) is on (instead of silently applying only the IMSRG(2) terms) |

Shared building blocks without a single C++ counterpart: `kernels.py` (`Contraction12`: the
`sum_ab M_ab sum_J (2J+1)/(2j_i+1) Y^J(ia,jb)` contraction used by `comm121ss`, normal ordering and the
HF monopole; `tbme_flat_index`; `block_id_table`; `diag_ket_entries`).

## Solver

| imsrg++ | pyimsrg | notes |
|---------|---------|-------|
| `Generator.cc`: `Generator::Update`, `ConstructGenerator_SingleRef`, `ConstructGenerator_ShellModel`, `Get1bDenominator`, `Get2bDenominator`, `SetDenominatorPartitioning`, `SetDenominatorDeltaOrbit` | `solver/generator.py`: `Generator.update`, `_set_1b`, `_set_2b`, `denom1b`, `denom2b`, `set_denominator_partitioning`; `_white`, `_atan`, `_imaginary_time`, `_wegner`, `_qtransfer_atan` | verified for all single-reference and shell-model types and partitionings |
| `GetTBMEmonopole` (Epstein-Nesbet denominators) | `solver/generator.py`: `monopole_matrix` | |
| `Generator::UpdateGeneral` (numerators of H, denominators of H_denom) | `Generator.update(H, eta, H_denom=...)` | used by VS-MBPT |
| the VS-MBPT.py script for the pyIMSRG bindings (`approx = imsrg2`) | `solver/mbpt.py`: `VSMBPT.solve`, `VSMBPT.transform`; `scripts/vs_mbpt.py` | verified against the script on the imsrg++ bindings (H and Rp2, orders 1-4); commutators with the same Omega summed first (bilinearity); imsrg3f2 pieces not ported |
| `BCH.cc`: `BCH::Standard_BCH_Transform`, `BCH::BCH_Product` | `solver/bch.py`: `bch_transform`, `bch_product` | verified; same thresholds and Bernoulli series |
| `BCH::SetUseFactorizedCorrection`, `use_factorized_correction(_BCH_Product)` | `bch.set_use_factorized_correction`, `use_factorized_correction(_bch_product)` | IMSRG(3f2) flow verified end to end (hunter-gatherer, 1b intermediates) |
| `IMSRGSolver::GatherOmega`, `SetHunterGatherer` | `IMSRGSolver.gather_omega`, `hunter_gatherer` | verified (flow table vs imsrg++ with `hunter_gatherer=true`) |
| `IMSRGSolver::CalculatePerturbativeTriples`, `BCH::SetBCHSkipiEq1`, `Commutator::comm223ss` with `perturbative_triples` | `IMSRGSolver.calculate_perturbative_triples`, `bch.bch_skip_ieq1`, `solver/triples.py`: `perturbative_triples`, `three_body_states` | verified (random operators with fractional occupations, after the IMSRG(3f2) flow, command line); three-body kets with the conventions of `ModelSpace::Setup3bKets` / `ThreeBodyChannel`; the `dE3max` and `OccNat3Cut` cuts are at their (inactive) defaults |
| `IMSRGSolver.cc`: `Solve`, `Solve_magnus_euler`, `NewOmega`, `Transform`, `WriteFlowStatus(Header)`, `CleanupScratch` | `solver/magnus.py`: `IMSRGSolver.solve`, `solve_magnus_euler`, `new_omega`, `transform`, `write_flow_status(_header)`, `cleanup_scratch` | verified end to end (flow tables and `.snt` files); `scratch` Omegas as `.npz` |
| `IMSRGSolver::Solve_flow_euler`, `Solve_flow_RK4`, `Solve_ode_adaptive`, `Solve_ode_magnus`, `Solve_magnus_backoff`, `Solve_magnus_modified_euler`, `Transform_Partial` | not ported | `method=flow/brueckner/...` rejected |
| `GeneratorPV.cc`: `GeneratorPV::Update`, `AddToEtaPV`, `ConstructGeneratorPV_SingleRef`, `ConstructGeneratorPV_ShellModel` | `solver/pv.py`: `GeneratorPV.update`, `add_to_eta_pv`, `_eta_pv_2b` | verified for all generator types (single-reference and shell-model, hermitian and anti-hermitian V); the denominators are those of H (imsrg++ leaves `Generator::H_denom` unset and crashes, see below) |
| `BCH.cc`: `BCH::BCH_ProductPV`, `Standard_BCH_TransformPV`, `Standard_BCH_TransformHPV` | `solver/bch.py`: `bch_product_pv`, `bch_transform_pv`, `bch_transform_hpv` | verified (scalar and tensor pairs); `bch_product_pv_cpp_compat` keeps the imsrg++ stopping test `sqrt(nxy*nxy + nxyPV + nxyPV)` |
| `IMSRGSolverPV.cc`: `Solve_magnus_euler_PV`, `Solve_flow_RK4_PV`, `NewOmega_PV`, `SetGeneratorPV`, `SetOmegaPV`, `AddOperatorPV`, `GetOperatorPV`, `GetVPT_s`, `Transform`, `Transform_Partial`, `WriteFlowStatus(Header)PV` | `solver/pv.py`: `IMSRGSolverPV.solve_magnus_euler`, `solve_flow_rk4`, `new_omega`, `set_generator_pv`, `set_omega_pv`, `add_operator(_pv)`, `get_operator(_pv)`, `V_s`, `transform`, `transform_partial`, `write_flow_status(_header)` | verified against the same flows assembled from the C++ GeneratorPV, commutators and BCH PV functions (`tests/reference/cpp_pv.py`), since the C++ solver segfaults through the bindings; `scratch` Omega pairs as `OMEGA_`/`OMEGAPV_` `.npz` files |
| imsrg_toolkit `PvImsrg` (`imsrg.py`: `run_anapole_staged_split`, `run_anapole`, `op_HF_NO`, `__write_op_to_file__`; `kshell_utils.gen_expvals_script_anapole`) | `pvflow.py`: `run_pv` (`split`, `staged`, `coupled`), `decouple_pv_linear` (`euler` = the toolkit loop, `gmres`), `PVLinearSystem`, `load_interaction`, `to_hf_normal_ordered`, `to_core_normal_ordered`, `kA_from_reduced`, `driver_stage` (parameters `pv_*`) | split flow verified against the toolkit code on the imsrg++ bindings (operators and `.snt` files); GMRES = converged Euler loop, and converges where the loop diverges |
| `RPA.cc`: `ConstructAMatrix`, `ConstructBMatrix`, `SolveCP`, `SolveTDA`, `SolveRPA`, `GetEgs`, `TransitionToGroundState`, `PVCouplingEffectiveCharge`, `StraightforwardCPEffectiveCharge` | `rpa.py`: `RPA.construct_A_matrix`, `construct_B_matrix`, `solve_cp`, `solve_tda`, `solve_rpa`, `get_egs`, `transition_to_ground_state`, `pv_coupling_effective_charge`, `straightforward_cp_effective_charge` | verified (energies, effective charges, transitions up to the eigenvector sign); TDA uses the upper triangle of A, as `arma::eig_sym` |

## Hartree-Fock and three-body forces

| imsrg++ | pyimsrg | notes |
|---------|---------|-------|
| `HartreeFock.cc`: `Solve`, `Diagonalize`, `UpdateF`, `UpdateDensityMatrix`, `UpdateDensityMatrix_DIIS`, `FillLowestOrbits`, `ReorderCoefficients`, `CalcEHF`, `CheckConvergence`, `UpdateReference`, `PrintSPE` | `hartreefock.py`: `HartreeFock.solve`, `diagonalize`, `update_F`, `update_density_matrix`, `update_density_matrix_DIIS`, `fill_lowest_orbits`, `reorder_coefficients`, `calc_EHF`, `check_convergence`, `update_reference`, `print_spe` | verified (EHF, SPEs, normal-ordered H), with and without 3N |
| `HartreeFock::BuildMonopoleV` | `HartreeFock.build_monopole_v` (via `kernels.Contraction12`) | |
| `HartreeFock::BuildMonopoleV3`, `SetUpMonopoleV3Keys` | `io/no2b.py`: `ThreeBodyNO2B.build_monopole`, `monopole_contract` | dense `(rho_ab rho_cd) x (i j)` matrix over the pn one-body channels instead of the key list (1 GB at emax 10); one matrix-vector product per HF iteration |
| `HartreeFock::GetNormalOrderedH` (incl. the NO2B 3N part `V3NO`) | `HartreeFock.get_normal_ordered_H`, `ThreeBodyNO2B.no2b_channel` | NN+3N golden values (EHF, e3hf) reproduced |
| `HartreeFock::TransformToHFBasis` | `HartreeFock.transform_to_hf_basis` | |
| `basis=oscillator` path in `imsrg++.cc` | `HartreeFock.get_normal_ordered_H_oscillator` | |
| `ThreeBodyME/ThreeBodyStorage_no2b.cc`: `ReadFile`, `CountME`, `GetME_iso_no2b`, `GetME_pn_no2b` | `io/no2b.py`: `ThreeBodyNO2B`, `count_me`, `_ValueReader`, `iso_coeff` | only the file prefix needed for emax/e3max is read, block by block; combinations outside the model space are counted, not expanded; dense state lookup table instead of the hash keys; `no2b_precision` |
| `ThreeBodyStorage_no2b::Multiply`, `Add`, `Subtract`, `Erase`; `ThreeBodyME::operator*=`, `operator+=` | `ThreeBodyNO2B.__imul__`, `__iadd__`, `__isub__`, `erase`, `weighted_sum` | verified; 16-bit storage promoted to 32 bits unless `round_half_arithmetic` |
| other 3N storages (`ThreeBodyStorage_iso/pn/mono`, `Jacobi3BME.cc`), `GetTransformed3B` | not ported | |

## File I/O

| imsrg++ (`ReadWrite.cc`) | pyimsrg | notes |
|---------|---------|-------|
| `ReadBareTBME_Darmstadt`, `ReadBareTBME_Darmstadt_from_stream` (text, gz, bin) | `io/me2j.py`: `read_me2j`, `enumerate_me2j`, `file_orbits` | verified |
| `ReadOperator2b_Miyagi` | `io/miyagi.py`: `read_operator2b_miyagi` | |
| `WriteTokyo` | `io/shellmodel.py`: `write_tokyo` | verified, byte identical except the version line (modes `""` and `"op"`). Difference in the drivers: imsrg++.cc writes scalar operators with mode `"op"`, which replaces each proton-neutron element by its average with the charge-exchanged partner and so changes charge-asymmetric operators (Rp2: +0.005 fm in Rch for Mg26 at emax 4); pyimsrg writes them with `""` (`driver.py`, `pvflow.py`, `scripts/imsrg3f2_operators.py`, `scripts/vs_mbpt.py`) unless `isospin_average_ops=true` / `--isospin-average-ops`. `compat.ReadWrite.WriteTokyo` takes the mode it is given, as pyIMSRG |
| `WriteTensorTokyo` | `io/shellmodel.py`: `write_tensor_tokyo` | verified for random tensor operators |
| `WriteNuShellX_int` (`WriteNuShellX_intfile`), `WriteNuShellX_sps` | `io/shellmodel.py`: `write_nushellx_int`, `write_nushellx_sps` | verified (the `.sp` file lacks the final empty line of imsrg++, known) |
| other readers/writers (Navratil, Oslo, `.me3j` full, `WriteOperatorHuman`, binary operators, ...) | not ported | |

## Angular momentum

| imsrg++ (`AngMom.cc`, `AngMomCache.cc`) | pyimsrg (`angmom/`) | notes |
|---------|---------|-------|
| `AngMom::SixJ`, `NineJ`, `NormNineJ`, `ThreeJ`, `CG`, `Triangle`, `phase` | `wigner.py`: `sixj`, `ninej`, `norm_ninej`, `threej`, `cg`, `triangle`, `phase` (exact, cached); `sixj2`, `ninej2`, `threej2` (doubled integer arguments); `sixj_array` (vectorized) | verified vs sympy |
| `AngMom::Moshinsky`, `ModelSpace::GetMoshinsky` | `moshinsky.py`: `moshinsky` | verified vs imsrg++ |
| `AngMomCache` (6j cache) | `commutator/tables.py`: `DeviceTables.sixj`, `observables/twobody.py`: `sixj_table_k` | |

## Observables (`imsrg_util/imsrg_util.cc`)

| imsrg++ | pyimsrg | notes |
|---------|---------|-------|
| `OperatorFromString` | `observables/registry.py`: `operator_from_string`, `supported_names` | same names and argument parsing |
| `KineticEnergy_Op`, `TCM_Op`, `Trel_Op` | `observables/basic.py`: `kinetic_energy_op`, `tcm_op`, `trel_op`, `p1p2_tbme` | verified |
| `Trel_Masscorrection_Op`, `R2CM_Op`, `Rp2_corrected_Op`, `Rn2_corrected_Op`, `Rm2_corrected_Op`, `R2_2body_Op`, `HCM_Op`, `J2Op`, `Isospin2_Op`, `TzSquared_Op`, `Calculate_r1r2` | `observables/twobody_ops.py`: `trel_masscorrection_op`, `r2cm_op`, `rp2_corrected_op`, `rn2_corrected_op`, `rm2_corrected_op`, `r2_2body_op`, `hcm_op`, `vcm_op`, `j2_op`, `isospin2_op`, `tz_squared_op`; `observables/twobody.py`: `r1r2_tbme`, `scalar_product_tbme` | |
| `RSquaredOp`, `R2_1body_Op`, `E0Op`, `RpSpinOrbitCorrection`, `LdotS_Op`, `ElectricMultipoleOp`, `NeutronElectricMultipoleOp`, `MagneticMultipoleOp_pn`, `MultipoleResponseOp`, `IVDipoleOp`, `ISDipoleOp`, `AllowedFermi_Op`, `AllowedGamowTeller_Op`, `Sigma_Op_pn`, `NumberOp`, `NumberOpAlln`, `NumberOpRef`, `OneBodyDensity` | `observables/onebody.py`: `rsquared_op`, `r2_1body_op`, `e0_op`, `rp_spin_orbit_correction`, `ldots_op`, `electric_multipole_op`, `magnetic_multipole_op`, `multipole_response_op`, `iv_dipole_op`, `is_dipole_op`, `allowed_fermi_op`, `allowed_gamow_teller_op`, `sigma_op`, `number_op`, `number_op_alln`, `number_op_ref`, `one_body_density` | |
| `RadialIntegral`, `RadialIntegral_RpowK`, HO wave functions | `observables/ho.py`: `radial`, `radial_deriv`, `radial_integral`, `r_power_integral`, `grad_reduced_matrix`, `r_reduced_matrix`, `spin_orbit_coupled_reduced` | |
| `AnapoleMoment`, `AnapoleMomentAxial`, `SchiffOp`, `SchiffOp_rr2`, `SchiffOp_r3`, `TViolatingPotential_Op` (names `Anapole`, `AnapoleAxial[_p\|_n]`, `Schiff_<Rms>`, `VPT_<a0>_<a1>_<a2>`) | `observables/pv.py`: `anapole_moment`, `anapole_moment_axial`, `schiff_op`, `schiff_op_rr2`, `schiff_op_r3`, `tviolating_potential_op` | verified (~1e-15); the VPT relative/CM sum is computed once per spatial configuration (emax 4: 3 s vs 145 s single-threaded imsrg++) |
| `M0nu.cc` (`M0nu*`, `DGT*` operators) | `observables/m0nu.py`, `observables/pwd.py` | verified against `OperatorFromString` (~1e-13); `DGTRLocal` at emax >= 8 limited by imsrg++ round-off |

## Testing infrastructure

| imsrg++ | pyimsrg |
|---------|---------|
| `UnitTest.cc` (`RandomOp`, commutator checks) | `tests/` (pytest), using `UnitTest.RandomOp` through `tests/reference/cpp_bridge.py` |
| `pyIMSRG.cc` (pybind11 bindings) | used as the reference implementation in the tests (`cpp_to_numpy`, `numpy_to_cpp`, `max_diff`) ; its interface (the classes and methods used by imsrg_toolkit) is `compat.py` |
