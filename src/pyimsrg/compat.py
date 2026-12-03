"""The interface of the imsrg++ Python bindings (pyIMSRG), on top of pyimsrg.

Scripts written for pyIMSRG run on pyimsrg, and so on GPUs, by changing their import::

    from pyimsrg.compat import *        # instead of: from pyIMSRG import *

The device is chosen with the environment variable ``PYIMSRG_DEVICE`` (``cpu``, ``cuda``, ``auto``).

The classes keep the C++ names and methods: ModelSpace, Operator (with ``ThreeBody`` in the
``no2b`` and ``no2bhalf`` modes), ReadWrite, HartreeFock, HFMBPT, IMSRGSolver, Generator,
IMSRGProfiler, the parity-violating IMSRGSolverPV and GeneratorPV, RPA, plus OperatorFromString, Trel_Op,
SchiffOp, SchiffOp_rr2, SchiffOp_r3 and the Commutator and BCH namespaces.  Arithmetic follows imsrg++,
including the three-body part (``H *= c``, ``H += H2``), except that 16-bit three-body storage is
promoted to 32 bits when scaled or added; set ``ThreeBodyNO2B.round_half_arithmetic = True`` to
round like imsrg++ (see io/no2b.py).  IMSRG(3f2): the hunter-gatherer mode, the factorized BCH correction,
the factorized double commutators and the perturbative triples are available.  Features pyimsrg does not
have (IMSRG(3) with three-body storage) raise NotImplementedError instead of silently doing something else.
"""
import weakref
from types import SimpleNamespace

from . import config
from . import devices as _devices
from . import modelspace as _modelspace
from . import operator as _operator
from .commutator import commutator as _commutator
from .hartreefock import HartreeFock as _HartreeFock
from .io.me2j import read_me2j
from .io.miyagi import read_operator2b_miyagi
from .io.no2b import ThreeBodyNO2B
from .io.shellmodel import write_nushellx_int, write_nushellx_sps, write_tensor_tokyo, write_tokyo
from .normal_ordering import (do_normal_ordering, do_normal_ordering_core, renormal_order_core, undo_normal_ordering,
                              undo_normal_ordering_core)
from .observables.basic import trel_op
from .observables import pv as _pv
from .observables.registry import operator_from_string
from .rpa import RPA as _RPA
from .commutator import factorized as _factorized
from .commutator import imsrg3 as _imsrg3
from .commutator import imsrg3t as _imsrg3t
from .commutator.tensor import commutator_scalar_tensor as _commutator_scalar_tensor
from .solver import bch as _bch
from .solver.bch import bch_product, bch_product_pv, bch_transform, bch_transform_pv
from .solver.generator import Generator as _Generator
from .solver.magnus import IMSRGSolver as _IMSRGSolver
from .solver.magnus import mp2_energy, mp3_energy
from .solver.pv import GeneratorPV as _GeneratorPV
from .solver.pv import IMSRGSolverPV as _IMSRGSolverPV

__all__ = ["ModelSpace", "Operator", "ThreeBodyME", "ReadWrite", "HartreeFock", "HFMBPT", "IMSRGSolver", "Generator",
           "IMSRGProfiler", "OperatorFromString", "Trel_Op", "Commutator", "BCH", "IMSRGSolverPV", "GeneratorPV",
           "ThreeBodyNO2B", "RPA", "SchiffOp", "SchiffOp_rr2", "SchiffOp_r3"]


def _compute_copy(op):
    """A copy of op on the compute device (operators may be parked on storage devices, see devices.py)."""
    c = _devices.compute(op)
    return c.copy() if c is op else c


def _not_available(feature):
    raise NotImplementedError(f"{feature} is not available in pyimsrg")


def _only_false(feature):
    """Setter of an imsrg++ option that pyimsrg supports only switched off."""
    def setter(flag):
        if flag:
            _not_available(feature)
    return setter


# ---------------------------------------------------------------------------------- ModelSpace
class ModelSpace(_modelspace.ModelSpace):
    """ModelSpace(emax, reference, valence_space) with the setters and getters of the C++ class."""

    def SetHbarOmega(self, hw):
        self.hbar_omega = hw

    def SetTargetMass(self, A):
        self.set_target_mass(A)

    def SetTargetZ(self, Z):
        self.set_target_Z(Z)

    def SetE3max(self, e3max):
        self.e3max = e3max

    def SetEmax3Body(self, emax3b):
        """The emax of the three-body operators of IMSRG(3); stored only, pyimsrg has no IMSRG(3)."""
        self.emax_3body = emax3b

    def GetEmax3Body(self):
        return getattr(self, "emax_3body", self.emax)

    def SetLmax(self, lmax):
        """As ModelSpace::SetLmax: the model space is rebuilt without the orbits with l > lmax."""
        if min(lmax, self.emax) != self.lmax:
            self.__init__(self.emax, self.reference_string, self.valence_string, e3max=self.e3max, lmax=lmax,
                          hw=self.hbar_omega, emax_unocc=self.emax_unocc)

    def GetHbarOmega(self):
        return self.hbar_omega

    def GetTargetMass(self):
        return self.target_mass

    def GetTargetZ(self):
        return self.target_Z

    def GetEmax(self):
        return self.emax

    def GetE2max(self):
        return self.e2max

    def GetE3max(self):
        return self.e3max

    def GetLmax(self):
        return self.lmax

    def GetNumberOrbits(self):
        return self.norbits

    def GetAref(self):
        return self.Aref

    def GetZref(self):
        return self.Zref

    def GetOrbitIndex(self, *args):
        """GetOrbitIndex(n, l, j2, tz2) or GetOrbitIndex("p0p3")."""
        return self.get_orbit_index_from_string(args[0]) if len(args) == 1 else self.get_orbit_index(*args)


# ---------------------------------------------------------------------------------- Operator
class ThreeBodyME:
    """Operator.ThreeBody.  Only the NO2B storages exist in pyimsrg: SetMode("no2b") or SetMode("no2bhalf")."""

    PRECISION = {"no2b": "single", "no2bhalf": "half"}

    def __init__(self, ms):
        self.ms = ms
        self.mode = None
        self.storage = None

    def copy(self):
        new = ThreeBodyME(self.ms)
        new.mode = self.mode
        new.storage = None if self.storage is None else self.storage.copy()
        return new

    def SetMode(self, mode):
        if mode == self.mode:
            print(f"In SetMode but mode is already {mode}. Doing nothing.")
            return
        if mode not in self.PRECISION:
            _not_available(f"Three-body storage mode '{mode}' (only no2b and no2bhalf)")
        self.mode = mode
        self.storage = ThreeBodyNO2B(self.ms, precision=self.PRECISION[mode])

    def GetStorageMode(self):
        return self.mode

    def IsAllocated(self):
        return self.storage is not None

    def Is_PN_Mode(self):
        return False

    def ReadFile(self, filenames, ints):
        """ReadFile([filename], [file_e1max, file_e2max, file_e3max(, file_lmax)])."""
        if self.storage is None:
            raise ValueError("Call ThreeBody.SetMode('no2b') or SetMode('no2bhalf') before ReadFile")
        self.storage.read_file(filenames[0], ints[0], ints[1], ints[2], ints[3] if len(ints) > 3 else None)

    def Erase(self):
        if self.storage is not None:
            self.storage.erase()

    def Deallocate(self):
        self.storage = None

    def __imul__(self, x):
        if self.storage is not None:
            self.storage *= x
        return self

    def _add(self, other, sign):
        if other.storage is None:
            return self
        if self.storage is None:
            self.mode, self.storage = other.mode, other.storage.copy()
            if sign < 0:
                self.storage *= -1
        elif other.mode != self.mode:
            raise ValueError(f"Adding three-body parts with incompatible storage modes {other.mode} and {self.mode}")
        elif sign > 0:
            self.storage += other.storage
        else:
            self.storage -= other.storage
        return self

    def __iadd__(self, other):
        return self._add(other, 1)

    def __isub__(self, other):
        return self._add(other, -1)


class Operator:
    """Operator(ms), Operator(ms, j_rank, t_rank, parity, particle_rank) or Operator(op) (a copy)."""

    def __init__(self, *args):
        if len(args) == 1 and isinstance(args[0], Operator):
            self.op = args[0].op.copy()
            self.ThreeBody = args[0].ThreeBody.copy()
            return
        if len(args) not in (1, 5) or not isinstance(args[0], _modelspace.ModelSpace):
            raise TypeError("Operator(ModelSpace), Operator(ModelSpace, jrank, trank, parity, particle_rank) "
                            "or Operator(Operator)")
        ms = args[0]
        self.op = _operator.Operator(ms, *args[1:])
        self.ThreeBody = ThreeBodyME(ms)

    @classmethod
    def wrap(cls, op, threebody=None):
        """The compat Operator around a pyimsrg Operator (no copy)."""
        new = cls.__new__(cls)
        new.op = op
        new.ThreeBody = ThreeBodyME(op.ms) if threebody is None else threebody
        return new

    def __repr__(self):
        return repr(self.op)

    # ------------------------------------------------------------------ parts and properties
    @property
    def ZeroBody(self):
        return self.op.zero

    @ZeroBody.setter
    def ZeroBody(self, value):
        self.op.zero = float(value)

    @property
    def OneBody(self):
        return self.op.one.cpu().numpy()

    @OneBody.setter
    def OneBody(self, value):
        self.op.one = config.to_device(value)

    def GetOneBody(self, i, j):
        return float(self.op.one[i, j])

    def GetModelSpace(self):
        return self.op.ms

    def GetJRank(self):
        return self.op.rank_J

    def GetTRank(self):
        return self.op.rank_T

    def GetParity(self):
        return self.op.parity

    def GetParticleRank(self):
        return self.op.particle_rank

    def SetParticleRank(self, rank):
        self.op.particle_rank = rank

    def SetHermitian(self):
        self.op.herm = 1

    def SetAntiHermitian(self):
        self.op.herm = -1

    def SetNonHermitian(self):
        self.op.herm = 0

    def IsHermitian(self):
        return self.op.herm == 1

    def IsAntiHermitian(self):
        return self.op.herm == -1

    def IsNonHermitian(self):
        return self.op.herm == 0

    def IsReduced(self):
        return self.op.reduced

    def MakeReduced(self):
        self.op.make_reduced()

    def MakeNotReduced(self):
        self.op.make_not_reduced()

    # ------------------------------------------------------------------ arithmetic
    def __iadd__(self, other):
        if isinstance(other, Operator):
            self.op += other.op
            self.ThreeBody += other.ThreeBody
        else:
            self.op += other
        return self

    def __isub__(self, other):
        if isinstance(other, Operator):
            self.op -= other.op
            self.ThreeBody -= other.ThreeBody
        else:
            self.op -= other
        return self

    def __imul__(self, x):
        self.op *= x
        if self.op.particle_rank > 2:
            self.ThreeBody *= x
        return self

    def __itruediv__(self, x):
        return self.__imul__(1.0 / x)

    def __add__(self, other):
        out = Operator(self)
        out += other
        return out

    def __sub__(self, other):
        out = Operator(self)
        out -= other
        return out

    def __mul__(self, x):
        out = Operator(self)
        out *= x
        return out

    __rmul__ = __mul__

    def __truediv__(self, x):
        return self * (1.0 / x)

    def __neg__(self):
        return self * -1.0

    def Erase(self):
        self.op.erase()
        self.ThreeBody.Erase()

    def EraseZeroBody(self):
        self.op.zero = 0.0

    def EraseOneBody(self):
        self.op.one.zero_()

    def EraseTwoBody(self):
        self.op.two.data.zero_()

    def EraseThreeBody(self):
        self.ThreeBody.Erase()

    def ScaleZeroBody(self, x):
        self.op.scale_zero_body(x)

    def ScaleOneBody(self, x):
        self.op.scale_one_body(x)

    def ScaleTwoBody(self, x):
        self.op.scale_two_body(x)

    def Norm(self):
        return self.op.norm()

    def OneBodyNorm(self):
        return self.op.one_body_norm()

    def TwoBodyNorm(self):
        return self.op.two_body_norm()

    # ------------------------------------------------------------------ normal ordering
    def _normal_ordered(self, fn):
        if self.op.particle_rank > 2 and self.ThreeBody.IsAllocated():
            _not_available("Normal ordering of three-body operators (use HartreeFock.GetNormalOrderedH)")
        return Operator.wrap(fn(self.op))

    def DoNormalOrdering(self):
        return self._normal_ordered(do_normal_ordering)

    def UndoNormalOrdering(self):
        return self._normal_ordered(undo_normal_ordering)

    def DoNormalOrderingCore(self):
        return self._normal_ordered(do_normal_ordering_core)

    def UndoNormalOrderingCore(self):
        return self._normal_ordered(undo_normal_ordering_core)

    def ReNormalOrderCore(self, copy_3body=False):
        """From normal ordering w.r.t. the reference to the core in one step (the three-body part is dropped)."""
        if copy_3body:
            _not_available("ReNormalOrderCore(copy_3body=True)")
        return self._normal_ordered(renormal_order_core)

    # ------------------------------------------------------------------ perturbation theory
    def GetMP2_Energy(self):
        return mp2_energy(self.op)

    def GetMP3_Energy(self):
        return list(mp3_energy(self.op))

    def GetMP2_3BEnergy(self):
        """Zero, as in imsrg++, which needs the 3N in pn storage (never the case for NO2B storage)."""
        if self.op.particle_rank > 2 and self.ThreeBody.IsAllocated():
            print("GetMP2_3BEnergy  needs 3N in pn format. Returning zero.")
        return 0.0


def OperatorFromString(ms, name):
    return Operator.wrap(operator_from_string(ms, name))


def Trel_Op(ms):
    return Operator.wrap(trel_op(ms))


def SchiffOp(ms, Rms):
    return Operator.wrap(_pv.schiff_op(ms, Rms))


def SchiffOp_rr2(ms, Rms):
    return Operator.wrap(_pv.schiff_op_rr2(ms, Rms))


def SchiffOp_r3(ms, Rms):
    return Operator.wrap(_pv.schiff_op_r3(ms, Rms))


# ---------------------------------------------------------------------------------- ReadWrite
class ReadWrite:
    """File input/output.  The names of the last interaction files read go in the headers of the outputs."""

    def __init__(self):
        self.File2N = "none"
        self.File3N = "none"
        self.scratch_dir = ""

    def SetScratchDir(self, d):
        self.scratch_dir = d
        print(f"Setting scratch dir to {d}")

    def GetScratchDir(self):
        return self.scratch_dir

    def ReadBareTBME_Darmstadt(self, filename, H, e1max, e2max, lmax):
        read_me2j(filename, H.op, e1max, e2max, lmax)
        self.File2N = filename

    def ReadOperator2b_Miyagi(self, filename, ms):
        return Operator.wrap(read_operator2b_miyagi(filename, ms))

    def WriteTokyo(self, op, filename, mode):
        write_tokyo(op.op, filename, mode, self.File2N, self.File3N)

    def WriteTensorTokyo(self, filename, op):
        write_tensor_tokyo(filename, op.op, self.File2N, self.File3N)

    def WriteNuShellX_int(self, op, filename):
        write_nushellx_int(op.op, filename, "int", self.File2N, self.File3N)

    def WriteNuShellX_op(self, op, filename):
        write_nushellx_int(op.op, filename, "op", self.File2N, self.File3N)

    def WriteNuShellX_sps(self, op, filename):
        write_nushellx_sps(op.op, filename)


# ---------------------------------------------------------------------------------- Hartree-Fock
class HartreeFock:
    """HartreeFock(H): the three-body part of H is used when its particle rank is 3, as in imsrg++."""

    def __init__(self, H):
        threebody = H.ThreeBody.storage if H.GetParticleRank() > 2 else None
        self.hf = _HartreeFock(H.op, threebody)

    @property
    def EHF(self):
        return self.hf.EHF

    @property
    def e1hf(self):
        return self.hf.e1hf

    @property
    def e2hf(self):
        return self.hf.e2hf

    @property
    def e3hf(self):
        return self.hf.e3hf

    def Solve(self):
        self.hf.solve()

    def PrintSPE(self):
        self.hf.print_spe()

    def PrintSPEandWF(self):
        self.hf.print_spe()

    def FreezeOccupations(self):
        self.hf.freeze_occupations = True

    def UnFreezeOccupations(self):
        self.hf.freeze_occupations = False

    def GetNormalOrderedH(self, particle_rank=2):
        if particle_rank != 2:
            _not_available("GetNormalOrderedH with particle_rank > 2 (three-body normal-ordered operators)")
        return Operator.wrap(self.hf.get_normal_ordered_H(2))

    def TransformToHFBasis(self, op):
        return Operator.wrap(self.hf.transform_to_hf_basis(op.op))


class HFMBPT(HartreeFock):
    """HFMBPT: Solve and GetNormalOrderedH are those of HartreeFock (natural orbitals are not available)."""

    def GetNaturalOrbitals(self):
        _not_available("Natural orbitals (HFMBPT::GetNaturalOrbitals)")


# ---------------------------------------------------------------------------------- IMSRG solver
class IMSRGSolver:
    """Magnus IMSRG(2) solver (methods magnus and magnus_euler).

    As the C++ destructor, the Omega files written to the scratch directory are deleted when the solver
    is garbage collected (or at exit).
    """

    def __init__(self, H):
        self.solver = _IMSRGSolver(H.op)
        self._cleanup = weakref.finalize(self, self.solver.cleanup_scratch)

    def SetHin(self, H):
        s = self.solver
        s.H_0 = s.H_s = H.op
        s.eta = H.op.same_kind(herm=-1)
        if s.omegas[-1].norm() > 1e-6:
            s.new_omega()
        else:
            s.omegas[-1] = s.eta.copy()

    def SetReadWrite(self, rw):
        self.solver.scratch = rw.GetScratchDir()

    def SetMethod(self, method):
        self.solver.method = method

    def SetDenominatorPartitioning(self, dp):
        self.solver.set_denominator_partitioning(dp)

    def SetEtaCriterion(self, x):
        self.solver.eta_criterion = x

    def SetSmax(self, x):
        self.solver.smax = x

    def SetDsmax(self, x):
        self.solver.set_dsmax(x)

    def SetDs(self, x):
        self.solver.set_ds(x)

    def SetdOmega(self, x):
        self.solver.norm_domega = x

    def SetOmegaNormMax(self, x):
        self.solver.omega_norm_max = x

    def SetODETolerance(self, x):
        """Only used by the ODE flow solvers, which pyimsrg does not have."""

    def SetDenominatorDelta(self, x):
        self.solver.generator.denominator_delta = x

    def SetDenominatorDeltaIndex(self, i):
        self.solver.generator.denominator_delta_index = i

    def SetDenominatorDeltaOrbit(self, orbit):
        self.solver.generator.denominator_delta_index = (
            -12345 if orbit == "all" else self.solver.ms.get_orbit_index_from_string(orbit))

    def SetGenerator(self, generator):
        self.solver.set_generator(generator)

    def SetFlowFile(self, filename):
        self.solver.set_flowfile(filename)

    def SetHunterGatherer(self, tf):
        self.solver.hunter_gatherer = bool(tf)

    def SetOnly1bEta(self, tf):
        self.solver.generator.only_1b_eta = bool(tf)

    def Solve(self):
        self.solver.solve()

    def GetH_s(self):
        return Operator.wrap(_compute_copy(self.solver.H_s))

    def Transform(self, op):
        return Operator.wrap(_devices.compute(self.solver.transform(op.op)))

    def CleanupScratch(self):
        self._cleanup()

    def CalculatePerturbativeTriples(self):
        return self.solver.calculate_perturbative_triples()


class Generator:
    """The IMSRG generator, for scripts that build Omega themselves (Update, UpdateGeneral)."""

    def __init__(self):
        self.gen = _Generator()

    def SetType(self, gen_type):
        self.gen.set_type(gen_type)

    def GetType(self):
        return self.gen.type

    def SetDenominatorPartitioning(self, dp):
        self.gen.set_denominator_partitioning(dp)

    def SetDenominatorCutoff(self, x):
        self.gen.denominator_cutoff = x

    def SetDenominatorDelta(self, x):
        self.gen.denominator_delta = x

    def SetDenominatorDeltaIndex(self, i):
        self.gen.denominator_delta_index = i

    SetUseIsospinAveraging = staticmethod(_only_false("Isospin averaging of the generator"))

    def SetOnly1bEta(self, tf):
        self.gen.only_1b_eta = bool(tf)

    def Update(self, H, Eta):
        """Eta = eta(H)."""
        self.gen.update(H.op, Eta.op)

    def UpdateGeneral(self, H, H_denom, Eta):
        """Eta = eta(H) with the energy denominators of H_denom."""
        _Generator.update(self.gen, H.op, Eta.op, H_denom=H_denom.op)


class IMSRGProfiler:
    """The timers and counters of pyimsrg (config.profiler)."""

    def PrintAll(self):
        print(config.profiler.report())

    PrintTimes = PrintCounters = PrintAll

    def PrintMemory(self):
        pass

    def Clear(self):
        config.profiler.__init__()

    def GetTimer(self, name):
        return config.profiler.timer.get(name, 0.0)

    def GetCounter(self, name):
        return config.profiler.counter.get(name, 0)


class IMSRGSolverPV(IMSRGSolver):
    """Parity-violating IMSRG(2): H and the parity-odd V_PV flow together (solver/pv.py).

    Unlike imsrg++, SetGenerator also sets the PV generator, and the flows run without first setting the
    denominator Hamiltonian by hand (the C++ GeneratorPV leaves it unset and crashes).
    """

    def __init__(self, H, VPT):
        self.solver = _IMSRGSolverPV(H.op, VPT.op)
        self._cleanup = weakref.finalize(self, self.solver.cleanup_scratch)

    @property
    def Etapv(self):
        return Operator.wrap(self.solver.etapv)

    @Etapv.setter
    def Etapv(self, op):
        self.solver.etapv = op.op

    def Solve_RK4(self):
        self.solver.solve_flow_rk4()

    def Solve_magnus_euler(self):
        self.solver.solve_magnus_euler()

    def AddOperator(self, op):
        self.solver.add_operator(op.op)

    def AddOperatorPV(self, op):
        self.solver.add_operator_pv(op.op)

    def GetOperator(self, i):
        return Operator.wrap(self.solver.get_operator(i).copy())

    def GetOperatorPV(self, i):
        return Operator.wrap(self.solver.get_operator_pv(i).copy())

    def GetVPT_s(self):
        return Operator.wrap(self.solver.V_s.copy())

    def SetGeneratorPV(self, generator):
        self.solver.set_generator_pv(generator)

    def SetOmegaPV(self, index, Omega):
        self.solver.set_omega_pv(index, Omega.op)

    def SetOnly1bEta(self, tf):
        self.solver.set_only_1b_eta(tf)

    def Transform(self, op, opPV):
        out, out_pv = self.solver.transform(op.op, opPV.op)
        return Operator.wrap(out), Operator.wrap(out_pv)


class GeneratorPV(Generator):
    """Generator pair (Eta, Eta_PV) of the parity-violating IMSRG."""

    def __init__(self):
        self.gen = _GeneratorPV()

    def Update(self, H, V, Eta, Etapv):
        self.gen.update(H.op, V.op, Eta.op, Etapv.op)


class RPA:
    """RPA / TDA phonons of a normal-ordered H (rpa.py)."""

    def __init__(self, H):
        self.rpa = _RPA(H.op)

    def ConstructAMatrix(self, J, parity, Tz, Isovector):
        self.rpa.construct_A_matrix(J, parity, Tz, Isovector)

    def ConstructBMatrix(self, J, parity, Tz, Isovector):
        self.rpa.construct_B_matrix(J, parity, Tz, Isovector)

    def SolveCP(self):
        self.rpa.solve_cp()

    def SolveTDA(self):
        self.rpa.solve_tda()

    def SolveRPA(self):
        self.rpa.solve_rpa()

    def TransitionToGroundState(self, OpIn, mu):
        return self.rpa.transition_to_ground_state(OpIn.op, mu)

    def PVCouplingEffectiveCharge(self, OpIn, k, l):
        return self.rpa.pv_coupling_effective_charge(OpIn.op, k, l)

    def GetEnergies(self):
        return [float(x) for x in self.rpa.get_energies()]

    def GetX(self, i):
        return [float(x) for x in self.rpa.get_x(i)]

    def GetY(self, i):
        return [float(x) for x in self.rpa.get_y(i)]


# ---------------------------------------------------------------------------------- namespaces
def _switch(module, name):
    """Setter of a module-level switch (the imsrg++ namespace functions SetUse...)."""
    def setter(tf):
        setattr(module, name, bool(tf))
    return setter


_triples_switch = SimpleNamespace(perturbative_triples=False)


def _comm223ss(X, Y, Z):
    """Commutator::comm223ss: [X2, Y2]_3b into the three-body part of Z, or in perturbative-triples mode
    Z.ZeroBody = E_T (denominators from Z.OneBody, E3max of the model space)."""
    if not _triples_switch.perturbative_triples:
        _imsrg3.comm223ss(X.op, Y.op, Z.op)
        return
    from .solver.triples import perturbative_triples
    ms = X.op.ms
    Z.op.zero = perturbative_triples(X.op, Y.op, Z.op.one, e3max=ms.e3max)


def _turn_term(on):
    def f(term):
        if term in _imsrg3.term_on:
            _imsrg3.term_on[term] = on
        else:
            _not_available(f"switching the term {term} (only the IMSRG(3) terms)")
    return f


def _raises(feature):
    def f(*args, **kwargs):
        _not_available(feature)
    return f


Commutator = SimpleNamespace(
    Commutator=lambda X, Y: Operator.wrap(_commutator(X.op, Y.op)),
    SetUseIMSRG3=_imsrg3.set_use_imsrg3,
    SetUseIMSRG3N7=_imsrg3.set_use_imsrg3_n7,
    SetUseIMSRG3_MP4=_imsrg3.set_use_imsrg3_mp4,
    SetUseIMSRG3_Tensor=_imsrg3.set_use_imsrg3_tensor,
    SetUseIMSRG3N7_Tensor=_imsrg3.set_use_imsrg3_n7_tensor,
    CommutatorScalarTensor=lambda X, Y: Operator.wrap(_commutator_scalar_tensor(X.op, Y.op)),
    SetThreebodyThreshold=_imsrg3.set_threebody_threshold,
    TurnOnTerm=_turn_term(True),
    TurnOffTerm=_turn_term(False),
    SetPerturbativeTriples=_switch(_triples_switch, "perturbative_triples"),
    comm223ss=lambda X, Y, Z: _comm223ss(X, Y, Z),
    **{t: (lambda t: lambda X, Y, Z: getattr(_imsrg3, t)(X.op, Y.op, Z.op))(t)
       for t in _imsrg3.TERMS if t != "comm223ss"},
    # the tensor IMSRG(3) terms bound in pyIMSRG.cc
    **{t: (lambda t: lambda X, Y, Z: getattr(_imsrg3t, t)(X.op, Y.op, Z.op))(t)
       for t in ("comm331st", "comm223st", "comm231st", "comm232st", "comm133st", "comm132st")},
    FactorizedDoubleCommutator=SimpleNamespace(
        SetUse_1b_Intermediates=_switch(_factorized, "use_1b_intermediates"),
        SetUse_2b_Intermediates=_switch(_factorized, "use_2b_intermediates"),
        SetUse_GooseTank_only_1b=_switch(_factorized, "use_goose_tank_only_1b"),
        # inner (not in imsrg++): [Eta, [inner, Gamma]_3b], the cross terms of split-Omega IMSRG(3f2)
        comm223_231=lambda Eta, Gamma, Z, inner=None: _factorized.comm223_231(
            Eta.op, Gamma.op, Z.op, inner=None if inner is None else inner.op),
        comm223_232=lambda Eta, Gamma, Z, inner=None: _factorized.comm223_232(
            Eta.op, Gamma.op, Z.op, inner=None if inner is None else inner.op),
        comm223_231_chi1b=lambda Eta, Gamma, Z: _factorized.comm223_231_chi1b(Eta.op, Gamma.op, Z.op),
        comm223_232_chi1b=lambda Eta, Gamma, Z: _factorized.comm223_232_chi1b(Eta.op, Gamma.op, Z.op),
    ),
)

BCH = SimpleNamespace(
    BCH_Transform=lambda op, omega: Operator.wrap(bch_transform(op.op, omega.op)),
    BCH_Product=lambda X, Y: Operator.wrap(bch_product(X.op, Y.op)),
    BCH_TransformPV=lambda op, opPV, omega, omegaPV: tuple(
        Operator.wrap(o) for o in bch_transform_pv(op.op, opPV.op, omega.op, omegaPV.op)),
    BCH_ProductPV=lambda X, XPV, Y, YPV: tuple(Operator.wrap(o) for o in bch_product_pv(X.op, XPV.op, Y.op, YPV.op)),
    SetUseFactorizedCorrection=_bch.set_use_factorized_correction,
    SetUseFactorizedCorrectionBCH_product=_switch(_bch, "use_factorized_correction_bch_product"),
    # not in imsrg++: split-Omega IMSRG(3f2), the cross terms [Omega_a, [Omega_b, F_b]_3b] between the Omegas
    SetUseSplitOmegaCrossTerms=_bch.set_use_cross_terms,
    SetSplitOmegaCrossTermThreshold=lambda x: _bch.set_use_cross_terms(_bch.use_cross_terms, x),
)
