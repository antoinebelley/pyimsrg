"""Commutator dispatch (port of Commutator::Commutator)."""
from .. import config
from .scalar import commutator_scalar_scalar


def _not_reduced(op):
    if op.reduced:
        return op.copy().make_not_reduced()
    return op


def commutator(X, Y):
    """Z = [X, Y] truncated at the two-body level (parked operands are brought to the compute device)."""
    from .. import devices
    X, Y = devices.compute(X), devices.compute(Y)
    config.profiler.counter["N_Commutators"] += 1
    if X.rank_J == 0 and Y.rank_J == 0:
        Xn, Yn = _not_reduced(X), _not_reduced(Y)
        if Xn.is_scalar and Yn.is_scalar:
            with config.profiler.time("CommutatorScalarScalar"):
                return commutator_scalar_scalar(Xn, Yn)
        from .tensor import commutator_scalar_scalar_general
        from . import imsrg3
        if imsrg3.use_imsrg3:
            # imsrg++ adds the IMSRG(3) terms here (comm232ss_slow for the 232 term); not ported
            raise NotImplementedError("IMSRG(3) commutators of scalar operators that change parity or isospin "
                                      "are not implemented (only IMSRG(2) terms would be applied)")
        with config.profiler.time("CommutatorScalarScalar_general"):
            Z = commutator_scalar_scalar_general(Xn, Yn)
        if Z.parity != 0 or Z.rank_T != 0:
            Z.make_reduced()
        return Z
    from .tensor import commutator_scalar_tensor
    if X.rank_J == 0:
        with config.profiler.time("CommutatorScalarTensor"):
            return commutator_scalar_tensor(_not_reduced(X), Y)
    if Y.rank_J == 0:
        with config.profiler.time("CommutatorScalarTensor"):
            return -commutator_scalar_tensor(_not_reduced(Y), X)
    raise NotImplementedError("Tensor-tensor commutators are not implemented (same as imsrg++)")
