"""Two-body matrix elements of separable operators T^k(1).U^k(2).

For a product of two one-body tensors of rank k coupled to a scalar
(Edmonds 7.1.6), the non-antisymmetrized J-coupled matrix element is

    (ab J| T^k(1).U^k(2) |cd J) = (-1)^(jc+jb+J) {ja jb J; jd jc k} <a||T||c> <b||U||d>

and the normalized antisymmetrized element of the symmetrized operator
(T(1).U(2) + U(1).T(2))/2 is obtained by subtracting the exchange term.
Everything is vectorized per two-body channel.
"""
import numpy as np

from ..angmom.wigner import sixj_array


def sixj_table_k(ms, k):
    """t[ia, ib, J, id, ic] = {ja jb J; jd jc k} with j-index i = (2j-1)/2."""
    key = ("sixj_k", k)
    if key in ms.cache:
        return ms.cache[key]
    nj = (ms.one_body_jmax + 1) // 2
    j2 = 2 * np.arange(nj) + 1
    J2 = 2 * np.arange(ms.Jmax + 1)
    a, b, J, d, c = np.meshgrid(j2, j2, J2, j2, j2, indexing="ij")
    t = sixj_array(a, b, J, d, c, np.full_like(a, 2 * k))
    ms.cache[key] = t
    return t


CHUNK = 1 << 16   # max elements per row chunk of a block (bounds the numpy temporaries)


def scalar_product_blocks(ms, redT, redU, k, layout):
    """Yield (ib, r0, r1, M): rows r0:r1 of block ib of a scalar layout, M = normalized antisymmetrized
    (T^k(1).U^k(2) + U^k(1).T^k(2))/2 as a numpy array.

    redT, redU: norb x norb reduced matrix elements <a||T^k||b>.
    """
    t6 = sixj_table_k(ms, k)
    jidx = (ms.j2 - 1) // 2
    j2 = ms.j2
    for ib, (chb, chk) in enumerate(layout.blocks):
        tbc = ms.channels[chb]
        J = tbc.J
        nk = tbc.nkets
        c = tbc.p[None, :]
        d = tbc.q[None, :]

        def elem(a, b, c, d):
            ph = np.where(((j2[c] + j2[b]) // 2 + J) % 2 == 0, 1.0, -1.0)
            s6 = t6[jidx[a], jidx[b], J, jidx[d], jidx[c]]
            return 0.5 * ph * s6 * (redT[a, c] * redU[b, d] + redU[a, c] * redT[b, d])

        ph_cd = np.where(((j2[c] + j2[d]) // 2 - J) % 2 == 0, 1.0, -1.0)
        step = max(1, CHUNK // max(nk, 1))
        for r0 in range(0, nk, step):
            r1 = min(nk, r0 + step)
            a = tbc.p[r0:r1, None]
            b = tbc.q[r0:r1, None]
            norm = np.sqrt((1.0 + (a == b)) * (1.0 + (c == d)))
            yield ib, r0, r1, (elem(a, b, c, d) - ph_cd * elem(a, b, d, c)) / norm


def _flat(blocks, layout):
    data = np.zeros(layout.size)
    for ib, r0, r1, M in blocks:
        off = layout.offsets[ib]
        nc = layout.shapes[ib][1]
        data[off + r0 * nc:off + r1 * nc] = M.ravel()
    return data


def scalar_product_tbme(ms, redT, redU, k, layout):
    """Flat two-body data (layout of a scalar operator) of (T^k(1).U^k(2) + U^k(1).T^k(2))/2."""
    return _flat(scalar_product_blocks(ms, redT, redU, k, layout), layout)


def r1r2_blocks(ms, layout):
    """Per-block <ab J| r1.r2 |cd J> in units of b^2 (imsrg_util::Calculate_r1r2 / b^2), see scalar_product_blocks."""
    from .ho import r_reduced_matrix
    R = r_reduced_matrix(ms)
    return scalar_product_blocks(ms, R, R, 1, layout)


def r1r2_tbme(ms, layout):
    """Flat normalized antisymmetrized <ab J| r1.r2 |cd J> in units of b^2 (imsrg_util::Calculate_r1r2 / b^2)."""
    return _flat(r1r2_blocks(ms, layout), layout)
