"""Dense primal-dual interior point method (Mehrotra) for  min obj.a  s.t.  M a >= q,  e.a = 1 (e optional).
Every step solves one symmetric linear system of the size of a, so it is much cheaper than the simplex method when M
is dense with many more rows than columns. The result is the same LP optimum up to the tolerance."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def ipm(*args, **kw):
    """A run that diverges (no usable optimum) counts as a failed LP, like a non-zero status of linprog; it does not raise."""
    try: return _ipm(*args, **kw)
    except ValueError: return None, -1                       # scipy refuses inf/nan in a linear system


def _ipm(M, q, obj, e=None, tol=1e-9, iters=80, VG=None):
    D, m = M.shape; scale = np.abs(obj).max() + 1e-300; g = obj / scale
    if e is not None: a = e / (e @ e)
    else: a = np.zeros(m)
    s = np.maximum(M @ a - q, 1.0 / D if e is not None else 1.0); z = np.full(D, 1.0 / max(1.0, np.sqrt(D))); y = 0.0
    for it in range(iters):
        rp = M @ a - q - s; rd = g - M.T @ z - (e * y if e is not None else 0); re = 1 - e @ a if e is not None else 0.0
        mu = s @ z / D; gap = s @ z
        if gap < tol * (1 + abs(g @ a)) and np.abs(rd).max() < 1e-8 and np.abs(rp).max() < 1e-9 * (1 + np.abs(s).max()): break
        d = z / s
        if not np.isfinite(d).all(): return None, it
        if VG is None: A = M * np.sqrt(d)[:, None]; H = A.T @ A
        else:                                                    # M = [V 0; V -G']: build H from blocks
            V, Gt = VG; k = len(V); n = V.shape[1]; H = np.empty((m, m)); A = V * np.sqrt(d[:k] + d[k:])[:, None]; H[:n, :n] = A.T @ A
            A = Gt * np.sqrt(d[k:])[:, None]; H[n:, n:] = A.T @ A; H[:n, n:] = -(V.T @ (Gt * d[k:, None])); H[n:, :n] = H[:n, n:].T
        H[np.diag_indices(m)] += 1e-14 * np.trace(H) / m
        try: F = cho_factor(H, check_finite=False)
        except Exception: return None, it
        he = cho_solve(F, e) if e is not None else None

        def step(rc):
            t = M.T @ ((rc - z * rp) / s) - rd
            da = cho_solve(F, t); dy = 0.0
            if e is not None: dy = (re - e @ da) / (e @ he); da = da + he * dy
            ds = M @ da + rp; return da, dy, ds, (rc - z * ds) / s
        def big(v, dv):
            k = dv < 0; return min(1.0, float((-v[k] / dv[k]).min())) if k.any() else 1.0
        da, dy, ds, dz = step(-s * z); ap, ad = big(s, ds), big(z, dz)
        sig = (((s + ap * ds) @ (z + ad * dz)) / D / mu) ** 3
        da, dy, ds, dz = step(sig * mu - s * z - ds * dz); ap, ad = .995 * big(s, ds), .995 * big(z, dz)
        a = a + ap * da; s = s + ap * ds; z = z + ad * dz; y += ad * dy
        if not np.isfinite(a).all(): return None, it
    return a, it


def sla_ipm(Z, V, G, c, iters=40, slack=0.0, tol=1e-9, f_stop=1e-7):
    """attack.sla with the interior point solver: same LPs, same linearisation, same stopping rule."""
    D, n = V.shape; d = G.shape[0]; cc = np.zeros(D) if c is None else c
    Gt = np.ascontiguousarray(G.T); M = np.vstack([np.hstack([V, np.zeros((D, d))]), np.hstack([V, -G.T])]); q = np.concatenate([np.zeros(D), cc]) - slack
    e = np.concatenate([V.sum(0), np.zeros(d)]) if c is None else None; prev = np.inf; x = w = None; f = np.inf
    for it in range(iters):
        r, _ = ipm(M, q, np.concatenate([V.sum(0), -G[:, ~Z].sum(1)]), e, tol=tol, VG=(V, Gt))
        if r is None: return None, None, np.inf, it + 1
        x = r[n:]; w = V @ r[:n]; s = w - (x @ G + cc)
        f = float(np.minimum(w, s).clip(0).sum() / max(w.sum(), 1e-300)); Zn = w <= s
        if f < f_stop or ((Zn == Z).all() and f >= prev - 1e-9): break
        Z, prev = Zn, f
    return x, w, f, it + 1
