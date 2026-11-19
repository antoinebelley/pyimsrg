"""Baker-Campbell-Hausdorff formulas (port of BCH.cc, standard variant)."""
import math

from .. import config
from ..commutator import commutator

bch_transform_threshold = 1e-9
bch_product_threshold = 1e-4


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
        if nx > bch_transform_threshold:
            nested = out
            epsilon = nx * math.exp(-2 * ny) * bch_transform_threshold / (2 * ny)
            factorial_denom = 1.0
            for i in range(1, max_iter + 1):
                nested = commutator(omega, nested)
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
        nx = X.norm()
        ny = Y.norm()
        Z = X + Y
        nested = commutator(Y, X)   # [Y,X]
        nxy = nested.norm()
        if nxy * nx > bch_product_threshold:
            Z.axpy(1.0 / 12, commutator(nested, X))
        k = 1
        while nxy > bch_product_threshold:
            if k < 2 or k % 2 == 0:
                Z.axpy(BERNOULLI[k] / FACTORIAL[k], nested)
            k += 1
            if k >= len(BERNOULLI):
                break
            if 2 * ny * nxy < bch_product_threshold:
                break
            nested = commutator(Y, nested)
            nxy = nested.norm()
        return Z
