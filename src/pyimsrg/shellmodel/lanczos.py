"""Thick-restart Lanczos with full reorthogonalization.

The Lanczos vectors are the rows of one matrix Q (on `store_device`: the compute device, or the host for the
largest dimensions); the reorthogonalization is two classical Gram-Schmidt passes (h = Q w, w -= Q^T h), done
where Q lives, and only the vector to be multiplied goes to the compute device.  The projected matrix
T = Q^T A Q is built column by column from the reorthogonalization coefficients, so the couplings between the
kept Ritz vectors and the first vector after a restart need no special treatment.  Converged when the residual
norms |beta y_m,i| of the `k` lowest Ritz pairs are below `tol` (absolute, in the units of A).

Symmetry projection (J at M = J): `project` is applied to the start vector and to every new Lanczos vector,
as KSHELL's jj_refine.  (Projecting only at restarts is not enough: a state of another J below the wanted ones
grows from rounding errors within one restart cycle.)
"""
import numpy as np
import torch


def _orth(Q, n, w, passes=2):
    """Orthogonalize w (in place) against the rows Q[:n]; returns the coefficients."""
    h = torch.zeros(n, dtype=w.dtype, device=w.device)
    for _ in range(passes):
        c = Q[:n] @ w
        w.sub_(Q[:n].T @ c)
        h += c
    return h.cpu().numpy()


def lanczos(apply, v0, k, project=None, max_basis=None, tol=1e-8, max_iter=5000, verbose=False,
            store_device=None):
    """Lowest `k` eigenpairs of the symmetric operator `apply` (vectors on the device of v0).

    Returns (eigenvalues (numpy), eigenvectors (tensors on the device of v0), number of applications)."""
    dev = v0.device
    sdev = torch.device(store_device) if store_device is not None else dev
    dim = v0.numel()
    m = max_basis or max(2 * k + 20, 30)
    m = max(m, k + 3)
    m = min(m, dim)
    k = min(k, dim)
    nmv = 0
    start = project(v0) if project else v0.clone()
    Q = torch.zeros((m + 1, dim), dtype=v0.dtype, device=sdev)

    def ritz(Y, n, cols):
        return Y[:n, cols].T.copy()

    nrm = float(torch.linalg.vector_norm(start))
    if nrm == 0.0:
        return np.zeros(0), [], nmv
    Q[0] = (start / nrm).to(sdev)
    nq = 1
    T = np.zeros((m + 1, m + 1))
    while True:
        j = nq - 1
        invariant = False
        while j < m:
            w = apply(Q[j].to(dev))
            nmv += 1
            if project:
                w = project(w)
            ws = w.to(sdev)
            del w
            h = _orth(Q, j + 1, ws)
            T[:j + 1, j] = h
            T[j, :j + 1] = h
            beta = float(torch.linalg.vector_norm(ws))
            T[j + 1, j] = T[j, j + 1] = beta
            if beta < 1e-12 * max(1.0, float(np.abs(h).max())) or j + 1 >= dim:
                invariant = True
                break
            Q[j + 1] = ws / beta
            nq = j + 2
            j += 1
        n = j + 1 if invariant else nq - 1
        theta, Y = np.linalg.eigh(T[:n, :n])
        beta = 0.0 if invariant else T[n, n - 1]
        kk = min(k, n)
        res = np.abs(beta * Y[n - 1, :kk])
        if verbose:
            print(f"    lanczos: {nmv} matvecs, basis {n}, E = {np.array2string(theta[:kk], precision=6)},"
                  f" res = {res.max():.1e}", flush=True)
        if bool(np.all(res < tol) or invariant or nmv >= max_iter or n <= k):
            break
        # thick restart: the lowest `keep` Ritz vectors and the residual direction
        keep = min(n - 1, max(k + (m - k) // 2, k + 1))
        last = Q[n].clone()
        Q[:keep] = torch.as_tensor(ritz(Y, n, slice(0, keep)), dtype=Q.dtype, device=sdev) @ Q[:n]
        Q[keep] = last
        nq = keep + 1
        T = np.zeros((m + 1, m + 1))
        T[:keep, :keep] = np.diag(theta[:keep])
    R = torch.as_tensor(ritz(Y, n, slice(0, kk)), dtype=Q.dtype, device=sdev) @ Q[:n]
    vecs = []
    for i in range(kk):
        v = R[i].to(dev)
        if project:
            v = project(v)
        vecs.append(v / torch.linalg.vector_norm(v))
    return theta[:kk], vecs, nmv


def random_start(dim, device, dtype=torch.float64, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.rand(dim, generator=g, dtype=dtype) - 0.5
    return v.to(device)
