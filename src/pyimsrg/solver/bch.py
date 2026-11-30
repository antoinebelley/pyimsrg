"""Baker-Campbell-Hausdorff formulas (port of BCH.cc, standard variant).

With ``use_factorized_correction`` (BCH::SetUseFactorizedCorrection, the IMSRG(3f2) approximation) every
nested commutator from the second one on also gets the factorized double commutator with the
three-body intermediate, [Omega, [Omega, X_{i-2}]_3b]_{1b,2b} (commutator/factorized.py), where X_{i-2}
is the nested commutator of two steps before; BCH_Product gets the same correction.
"""
import math

from .. import config
from ..commutator import commutator
from ..commutator import factorized

bch_transform_threshold = 1e-9
bch_product_threshold = 1e-4
use_factorized_correction = False
use_factorized_correction_bch_product = False
# BCH::SetBCHSkipiEq1: transform with 1/(i+1)! instead of 1/i!, Htilde = X + 1/2! [Omega,X] + 1/3! [Omega,[Omega,X]] + ...
# (used for the perturbative triples, W = [Omega, Htilde]_3b)
bch_skip_ieq1 = False


def set_use_factorized_correction(tf):
    """BCH::SetUseFactorizedCorrection: both the transform and the product."""
    global use_factorized_correction, use_factorized_correction_bch_product
    use_factorized_correction = use_factorized_correction_bch_product = bool(tf)


def _factorized_on(flag):
    return flag and (factorized.use_1b_intermediates or factorized.use_2b_intermediates)


def _factorized_term(eta, gamma, like):
    """[eta, [eta, gamma]_3b]_{1b,2b} in a zero operator of the kind of ``like``."""
    Z = like.same_kind()
    factorized.comm223_231(eta, gamma, Z)
    factorized.comm223_232(eta, gamma, Z)
    return Z


def bch_transform(op_in, omega):
    """Z = e^Omega X e^-Omega = X + [Omega,X] + 1/2! [Omega,[Omega,X]] + ...  (BCH::Standard_BCH_Transform)."""
    with config.profiler.time("BCH_Transform"):
        max_iter, warn_iter = 40, 12
        nx = op_in.norm()
        ny = omega.norm()
        out = op_in.copy()
        if out.particle_rank < 2:
            out.particle_rank = 2
        if out.rank_J == 0 and (out.rank_T != 0 or out.parity != 0) and not out.reduced:
            out.make_reduced()
        from ..commutator import imsrg3
        if imsrg3.use_imsrg3 and out.three is None:        # IMSRG(3) works with pn three-body storage
            out.allocate_three()
        if nx > bch_transform_threshold:
            fact = _factorized_on(use_factorized_correction)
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
                factorial_denom /= i
                out.axpy(factorial_denom, nested)
                epsilon *= i + 1
                if nested.norm() < epsilon:
                    break
                if i == warn_iter:
                    config.log(f"Warning: BCH_Transform not converged after {warn_iter} nested commutators")
                elif i == max_iter:
                    config.log(f"Warning: BCH_Transform didn't coverge after {max_iter} nested commutators")
        return out


BERNOULLI = [1.0, -0.5, 1.0 / 6, 0.0, -1.0 / 30, 0.0, 1.0 / 42, 0.0, -1.0 / 30]
FACTORIAL = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0]


def bch_product(X, Y):
    """Z such that e^Z = e^X e^Y (BCH::BCH_Product)."""
    with config.profiler.time("BCH_Product"):
        fact = _factorized_on(use_factorized_correction_bch_product)
        nx = X.norm()
        ny = Y.norm()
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
