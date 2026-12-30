"""Self-contained two-step polychoric correlation.

semopy's own implementation depends on scipy.stats.mvn.mvnun, removed in current
SciPy, so the bivariate normal CDF is implemented here via Drezner-Wesolowsky
quadrature on Sheppard's formula:

    Phi2(h,k;rho) = Phi(h)Phi(k) + integral_0^rho phi2(h,k;t) dt

Thresholds are fixed from the univariate marginals (the standard two-step
estimator) and rho is obtained by maximising the multinomial likelihood of the
contingency table.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def bvn_cdf(h, k, rho):
    """P(X<=h, Y<=k) for standard bivariate normal with correlation rho.
    h, k may be arrays (broadcast); +/-inf supported."""
    h = np.asarray(h, dtype=float)
    k = np.asarray(k, dtype=float)
    out = np.empty(np.broadcast(h, k).shape, dtype=float)
    hb, kb = np.broadcast_arrays(h, k)

    neg = np.isneginf(hb) | np.isneginf(kb)
    out[neg] = 0.0
    both_pos = np.isposinf(hb) & np.isposinf(kb)
    only_h = np.isposinf(hb) & ~np.isposinf(kb) & ~neg
    only_k = np.isposinf(kb) & ~np.isposinf(hb) & ~neg
    out[both_pos] = 1.0
    out[only_h] = norm.cdf(kb[only_h])
    out[only_k] = norm.cdf(hb[only_k])

    fin = ~(neg | both_pos | only_h | only_k)
    if fin.any():
        hh, kk = hb[fin], kb[fin]
        if abs(rho) < 1e-12:
            out[fin] = norm.cdf(hh) * norm.cdf(kk)
        else:
            # map Gauss-Legendre nodes from [-1,1] onto [0, rho]
            t = 0.5 * rho * (_GL_X + 1.0)          # (q,)
            w = 0.5 * rho * _GL_W                  # (q,)
            om = 1.0 - t ** 2
            num = (hh[:, None] ** 2 - 2.0 * t[None, :] * hh[:, None] * kk[:, None]
                   + kk[:, None] ** 2)
            dens = np.exp(-num / (2.0 * om[None, :])) / (2.0 * np.pi * np.sqrt(om)[None, :])
            out[fin] = norm.cdf(hh) * norm.cdf(kk) + dens @ w
    return out


def _thresholds(x):
    """Threshold estimates from the observed marginal cumulative proportions."""
    vals = np.sort(np.unique(x))
    n = len(x)
    cum = np.cumsum([(x == v).sum() for v in vals]) / n
    tau = norm.ppf(np.clip(cum[:-1], 1e-10, 1 - 1e-10))
    return np.concatenate([[-np.inf], tau, [np.inf]]), vals


def polychoric(x, y):
    """Two-step polychoric correlation between two ordinal vectors."""
    tx, vx = _thresholds(np.asarray(x))
    ty, vy = _thresholds(np.asarray(y))
    p, m = len(vx), len(vy)
    nij = np.zeros((p, m))
    for i, a in enumerate(vx):
        xa = (x == a)
        for j, b in enumerate(vy):
            nij[i, j] = np.count_nonzero(xa & (y == b))

    lo_x, hi_x = tx[:-1][:, None], tx[1:][:, None]
    lo_y, hi_y = ty[:-1][None, :], ty[1:][None, :]
    LX, HX = np.broadcast_arrays(lo_x, np.zeros((p, m)))[0], np.broadcast_arrays(hi_x, np.zeros((p, m)))[0]
    LY, HY = np.broadcast_arrays(lo_y, np.zeros((p, m)))[0], np.broadcast_arrays(hi_y, np.zeros((p, m)))[0]

    def negll(r):
        pr = (bvn_cdf(HX, HY, r) - bvn_cdf(LX, HY, r)
              - bvn_cdf(HX, LY, r) + bvn_cdf(LX, LY, r))
        pr = np.clip(pr, 1e-12, 1.0)
        return -np.sum(nij * np.log(pr))

    res = minimize_scalar(negll, bounds=(-0.999, 0.999), method='bounded',
                          options={'xatol': 1e-6})
    return float(res.x)


if __name__ == '__main__':
    # validate the bivariate CDF against scipy's multivariate_normal
    from scipy.stats import multivariate_normal as mvn
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        h, k = rng.normal(size=2)
        r = rng.uniform(-0.95, 0.95)
        mine = float(bvn_cdf(np.array([h]), np.array([k]), r)[0])
        ref = float(mvn.cdf([h, k], mean=[0, 0], cov=[[1, r], [r, 1]]))
        worst = max(worst, abs(mine - ref))
    print(f"max |bvn_cdf - scipy mvn.cdf| over 200 random points: {worst:.3e}")

    # sanity: polychoric of a discretised bivariate normal recovers rho
    for true_r in (0.3, 0.6, -0.5):
        z = rng.multivariate_normal([0, 0], [[1, true_r], [true_r, 1]], size=20000)
        cuts = [-1.0, -0.2, 0.5, 1.2]
        xo = np.digitize(z[:, 0], cuts)
        yo = np.digitize(z[:, 1], cuts)
        est = polychoric(xo, yo)
        pear = np.corrcoef(xo, yo)[0, 1]
        print(f"true rho={true_r:+.2f}  polychoric={est:+.3f}  Pearson(ordinal)={pear:+.3f}")
