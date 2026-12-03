"""Baker-Campbell-Hausdorff formulas (port of BCH.cc, standard variant).

With ``use_factorized_correction`` (BCH::SetUseFactorizedCorrection, the IMSRG(3f2) approximation) every
nested commutator from the second one on also gets the factorized double commutator with the
three-body intermediate, [Omega, [Omega, X_{i-2}]_3b]_{1b,2b} (commutator/factorized.py), where X_{i-2}
is the nested commutator of two steps before; BCH_Product gets the same correction.

Split-Omega IMSRG(3f2) (``use_cross_terms``, not in imsrg++): with several Omegas, e^Omega_N ... e^Omega_1 X ...,
the three-body piece left by transform b, W_b = [Omega_b, F_b]_3b with F_b = sum_{n>=1} X_{n-1}/n! (the nested
commutators of transform b, X_0 its input), is contracted by the first commutator of every later transform a:
bch_transform(X, Omega_a, carried=[(Omega_b, F_b), ...]) adds sum_b [Omega_a, [Omega_b, F_b]_3b]_{1b,2b} to its
first nested commutator, and returns F_a with ``want_F``.  W_b itself is never built (factorized.py with an inner
operator).  Pairs with ||Omega_a|| ||Omega_b|| ||F_b|| below ``cross_term_threshold`` are skipped (0: none).
"""
import math

from .. import config
from .. import devices
from ..commutator import commutator
from ..commutator import factorized

bch_transform_threshold = 1e-9
bch_product_threshold = 1e-4
use_factorized_correction = False
use_factorized_correction_bch_product = False
# BCH::SetBCHSkipiEq1: transform with 1/(i+1)! instead of 1/i!, Htilde = X + 1/2! [Omega,X] + 1/3! [Omega,[Omega,X]] + ...
# (used for the perturbative triples, W = [Omega, Htilde]_3b)
bch_skip_ieq1 = False
# split-Omega IMSRG(3f2): cross terms [Omega_a, [Omega_b, F_b]_3b] between the Omegas (see the module docstring)
use_cross_terms = False
cross_term_threshold = 0.0
cross_term_counts = {"computed": 0, "skipped": 0}


def set_use_factorized_correction(tf):
    """BCH::SetUseFactorizedCorrection: both the transform and the product."""
    global use_factorized_correction, use_factorized_correction_bch_product
    use_factorized_correction = use_factorized_correction_bch_product = bool(tf)


def set_use_cross_terms(tf, threshold=None):
    """Split-Omega IMSRG(3f2): the cross terms [Omega_a, [Omega_b, F_b]_3b] between the Omegas of the solvers (only
    with the factorized correction on); ``threshold`` on ||Omega_a|| ||Omega_b|| ||F_b|| (0: all pairs)."""
    global use_cross_terms, cross_term_threshold
    use_cross_terms = bool(tf)
    if threshold is not None:
        cross_term_threshold = float(threshold)


def cross_terms_on():
    """True when the solvers keep the (Omega_b, F_b) pairs: cross terms and the factorized correction both on."""
    return use_cross_terms and _factorized_on(use_factorized_correction)


def _cross_terms(omega, ny, carried, like):
    """sum_b [omega, [Omega_b, F_b]_3b]_{1b,2b} over the carried pairs above the threshold."""
    Z = like.same_kind()
    for pair in carried:
        om_b, F_b = pair[0], pair[1]
        size = pair[2] if len(pair) > 2 else om_b.norm() * F_b.norm()
        if ny * size < cross_term_threshold or size == 0.0:
            cross_term_counts["skipped"] += 1
            continue
        cross_term_counts["computed"] += 1
        factorized.comm223_231(omega, F_b, Z, inner=om_b)
        factorized.comm223_232(omega, F_b, Z, inner=om_b)
    return Z


def _factorized_on(flag):
    return flag and (factorized.use_1b_intermediates or factorized.use_2b_intermediates)


def _factorized_term(eta, gamma, like):
    """[eta, [eta, gamma]_3b]_{1b,2b} in a zero operator of the kind of ``like``."""
    Z = like.same_kind()
    factorized.comm223_231(eta, gamma, Z)
    factorized.comm223_232(eta, gamma, Z)
    return Z


def bch_transform(op_in, omega, carried=None, want_F=False):
    """Z = e^Omega X e^-Omega = X + [Omega,X] + 1/2! [Omega,[Omega,X]] + ...  (BCH::Standard_BCH_Transform).

    Split-Omega IMSRG(3f2) (with the factorized correction on): ``carried`` = [(Omega_b, F_b[, ||Omega_b|| ||F_b||])]
    of the earlier Omegas adds sum_b [Omega, [Omega_b, F_b]_3b]_{1b,2b} to the first nested commutator; with
    ``want_F`` the result is (Z, F), F = X + 1/2! [Omega,X]' + 1/3! [Omega,[Omega,X]']' + ... (the nested
    commutators of this transform, ' = with their corrections), the partner of Omega for later transforms."""
    with config.profiler.time("BCH_Transform"):
        max_iter, warn_iter = 40, 12
        nx = op_in.norm()
        ny = omega.norm()
        from ..commutator import imsrg3
        # with storage devices the accumulated result lives there (devices.park_copy) and Omega is brought to the
        # compute device once; without them this is the plain copy of imsrg++
        park = devices.parking() and not imsrg3.use_imsrg3 and op_in.three is None
        out = devices.park_copy(op_in) if park else op_in.copy()
        omega = devices.compute(omega)
        if out.particle_rank < 2:
            out.particle_rank = 2
        if out.rank_J == 0 and (out.rank_T != 0 or out.parity != 0) and not out.reduced:
            out.make_reduced()
        if imsrg3.use_imsrg3 and out.three is None:        # IMSRG(3) works with pn three-body storage
            out.allocate_three()
        fact = _factorized_on(use_factorized_correction)
        if (carried or want_F) and (bch_skip_ieq1 or imsrg3.use_imsrg3):
            raise NotImplementedError("split-Omega cross terms with bch_skip_ieq1 or IMSRG(3)")
        F = (devices.park_copy(out) if park else out.copy()) if want_F else None
        if nx > bch_transform_threshold:
            if park:
                nested = devices.compute(out)        # a compute copy, unless the pool kept ``out`` there
                if nested is out and fact:
                    nested = out.copy()
            else:
                nested = out.copy() if fact else out     # ``out`` is updated in place below
            chi = chi2 = None
            # a zero Omega gives an infinite threshold, as in the C++ double arithmetic
            epsilon = nx * math.exp(-2 * ny) * bch_transform_threshold / (2 * ny) if ny > 0 else math.inf
            factorial_denom = 1.0
            i_min_factorized = 2 if bch_skip_ieq1 else 1
            for i in range(1, max_iter + 1):
                if fact:
                    chi2, chi = chi, nested
                if bch_skip_ieq1 and i == 1:
                    continue
                nested = commutator(omega, nested)
                if fact and i > i_min_factorized:
                    nested += _factorized_term(omega, chi2, nested)
                if fact and i == 1 and carried and ny > 0:
                    nested += _cross_terms(omega, ny, carried, nested)
                factorial_denom /= i
                out.axpy(factorial_denom, nested)
                if F is not None:
                    F.axpy(factorial_denom / (i + 1), nested)
                epsilon *= i + 1
                if nested.norm() < epsilon:
                    break
                if i == warn_iter:
                    config.log(f"Warning: BCH_Transform not converged after {warn_iter} nested commutators")
                elif i == max_iter:
                    config.log(f"Warning: BCH_Transform didn't coverge after {max_iter} nested commutators")
        return (out, F) if want_F else out


BERNOULLI = [1.0, -0.5, 1.0 / 6, 0.0, -1.0 / 30, 0.0, 1.0 / 42, 0.0, -1.0 / 30]
FACTORIAL = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0]


def bch_product(X, Y):
    """Z such that e^Z = e^X e^Y (BCH::BCH_Product)."""
    with config.profiler.time("BCH_Product"):
        fact = _factorized_on(use_factorized_correction_bch_product)
        X, Y = devices.compute(X), devices.compute(Y)
        nx = X.norm()
        ny = Y.norm()
        if devices.parking() and X.three is None and Y.three is None:
            Z = devices.park_copy(X)                 # the result (the new Omega) lives on a storage device
            Z += Y
        else:
            Z = X + Y
        nested = commutator(Y, X)   # [Y,X]
        nxy = nested.norm()
        if nxy * nx > bch_product_threshold:
            Z.axpy(1.0 / 12, commutator(nested, X))
            if fact:
                Z.axpy(1.0 / 12, _factorized_term(X, Y, nested))
        chi = chi2 = X
        k = 1
        while nxy > bch_product_threshold:
            if k < 2 or k % 2 == 0:
                Z.axpy(BERNOULLI[k] / FACTORIAL[k], nested)
            k += 1
            if k >= len(BERNOULLI):
                break
            if 2 * ny * nxy < bch_product_threshold:
                break
            if fact:
                chi2, chi = chi, nested
            nested = commutator(Y, nested)
            if fact and k >= 2:
                nested += _factorized_term(Y, chi2, nested)
            nxy = nested.norm()
        return Z


# ---------------------------------------------------------------------------------------------------------
# Parity-violating IMSRG (BCH::BCH_ProductPV, BCH::Standard_BCH_TransformPV, BCH::Standard_BCH_TransformHPV)
#
# The unitary transformation is generated by Omega + Omega_PV, where Omega_PV (parity odd, first order in the
# parity-violating interaction) is carried separately.  An operator is likewise split as O + O_PV, O_PV having
# the opposite parity.  Products of two parity-odd pieces land in the parity-conserving part.
# ---------------------------------------------------------------------------------------------------------

# BCH::BCH_ProductPV stops its series on sqrt(nxy*nxy + nxyPV + nxyPV) (sic, nxyPV is not squared).  This
# only decides when the (small) higher Bernoulli terms are dropped; with True we keep the imsrg++ criterion,
# with False the norm sqrt(nxy^2 + nxyPV^2) is used.
bch_product_pv_cpp_compat = True


def _hypot(a, b):
    return math.sqrt(a * a + b * b)


def _reduce_if_needed(op):
    if op.rank_J == 0 and (op.rank_T != 0 or op.parity != 0) and not op.reduced:
        op.make_reduced()
    return op


def bch_product_pv(X, XPV, Y, YPV):
    """(Z, Z_PV) with e^(Z + Z_PV) = e^(X + X_PV) e^(Y + Y_PV) to first order in the PV parts (BCH::BCH_ProductPV).

    The nested commutators are [Y,X] + [Y_PV,X_PV] (parity conserving) and [Y_PV,X] + [Y,X_PV] (parity odd).
    """
    with config.profiler.time("BCH_Product"):
        nx, ny = X.norm(), Y.norm()
        nxPV, nyPV = XPV.norm(), YPV.norm()
        Z = X + Y
        ZPV = XPV + YPV
        nested = commutator(Y, X) + commutator(YPV, XPV)
        nestedPV = commutator(YPV, X) + commutator(Y, XPV)
        nxy, nxyPV = nested.norm(), nestedPV.norm()
        if _hypot(nxy * nx, nxyPV * nxPV) > bch_product_threshold:
            Z.axpy(1.0 / 12, commutator(nested, X) + commutator(nestedPV, XPV))
            ZPV.axpy(1.0 / 12, commutator(nestedPV, X) + commutator(nested, XPV))

        def crit(a, b):
            return math.sqrt(a * a + b + b) if bch_product_pv_cpp_compat else _hypot(a, b)

        k = 1
        while crit(nxy, nxyPV) > bch_product_threshold:
            if k < 2 or k % 2 == 0:
                c = BERNOULLI[k] / FACTORIAL[k]
                Z.axpy(c, nested)
                ZPV.axpy(c, nestedPV)
            k += 1
            if k >= len(BERNOULLI):
                break
            if 2 * _hypot(ny * nxy, nyPV * nxyPV) < bch_product_threshold:
                break
            nested, nestedPV = (commutator(Y, nested) + commutator(YPV, nestedPV),
                                commutator(YPV, nested) + commutator(Y, nestedPV))
            nxy, nxyPV = nested.norm(), nestedPV.norm()
        return Z, ZPV


def _bch_transform_pv(op_in, op_in_pv, omega, omega_pv, second_order_pv):
    with config.profiler.time("BCH_Transform"):
        max_iter, warn_iter = 40, 12
        nx, ny = op_in.norm(), omega.norm()
        nxPV, nyPV = op_in_pv.norm(), omega_pv.norm()
        out = op_in.copy()
        outPV = op_in_pv.copy()
        for o in (out, outPV):
            if o.particle_rank < 2:
                o.particle_rank = 2
            _reduce_if_needed(o)
        nxt, nyt = _hypot(nx, nxPV), _hypot(ny, nyPV)
        if nxt > bch_transform_threshold:
            nested, nestedPV = out, outPV        # rebound below, never modified in place
            epsilon = nxt * math.exp(-2 * nyt) * bch_transform_threshold / (2 * nyt) if nyt > 0 else math.inf
            factorial_denom = 1.0
            for i in range(1, max_iter + 1):
                if bch_skip_ieq1 and i == 1:
                    continue
                tmp = commutator(omega, nested)
                if second_order_pv:
                    tmp = commutator(omega_pv, nestedPV) + tmp
                tmpPV = commutator(omega_pv, nested) + commutator(omega, nestedPV)
                nested, nestedPV = tmp, tmpPV
                factorial_denom /= i
                out.axpy(factorial_denom, nested)
                outPV.axpy(factorial_denom, nestedPV)
                epsilon *= i + 1
                if _hypot(nested.norm(), nestedPV.norm()) < epsilon:
                    break
                if i == warn_iter:
                    config.log(f"Warning: BCH_Transform not converged after {warn_iter} nested commutators")
                elif i == max_iter:
                    config.log(f"Warning: BCH_Transform didn't coverge after {max_iter} nested commutators")
        return out, outPV


def bch_transform_pv(op_in, op_in_pv, omega, omega_pv):
    """(O', O'_PV) = e^(Omega + Omega_PV) (O + O_PV) e^-(Omega + Omega_PV) to first order in the PV parts
    (BCH::BCH_TransformPV = Standard_BCH_TransformPV).

    Nested commutators: N_i = [Omega, N_(i-1)] + [Omega_PV, N_PV,(i-1)],  N_PV,i = [Omega_PV, N_(i-1)] + [Omega, N_PV,(i-1)].
    O_PV must have the opposite parity of O (same rank_J and rank_T).
    """
    return _bch_transform_pv(op_in, op_in_pv, omega, omega_pv, True)


def bch_transform_hpv(op_in, op_in_pv, omega, omega_pv):
    """As bch_transform_pv without the [Omega_PV, N_PV] term in the parity-conserving part
    (BCH::BCH_TransformHPV = Standard_BCH_TransformHPV)."""
    return _bch_transform_pv(op_in, op_in_pv, omega, omega_pv, False)
