import numpy as np
import pandas as pd
from scipy import stats

YEARS = np.arange(1985, 2024)

def hr3(x):
    """Hamed-Rao adjustment, significant lags 1-3, years along axis 0."""
    n, m = x.shape
    assert n == 39 and np.isfinite(x).all()
    i, j = np.triu_indices(n, 1)
    dif = x[j] - x[i]
    slope = np.median(dif / (j-i)[:, None], axis=0)
    score = np.sign(dif).sum(axis=0)
    var = np.full(m, n*(n-1)*(2*n+5)/18.)
    for k, v in enumerate(x.T):
        cnt = np.unique(v, return_counts=True)[1]
        var[k] -= np.sum(cnt*(cnt-1)*(2*cnt+5))/18.
    rank = stats.rankdata(x - np.arange(n)[:, None]*slope, axis=0)
    rank -= rank.mean(axis=0)
    ss = (rank**2).sum(axis=0)
    cutoff = stats.norm.ppf(.975)/np.sqrt(n)
    weighted = np.zeros(m)
    rho = {}
    for lag in (1, 2, 3):
        ac = np.divide((rank[lag:]*rank[:-lag]).sum(axis=0), ss,
                       out=np.zeros(m), where=ss>0)
        rho[f"rank_acf_{lag}"] = ac
        t = n-lag
        weighted += t*(t-1)*(t-2)*np.where(np.abs(ac)>cutoff, ac, 0.)
    factor = np.maximum(1., 1+2*weighted/(n*(n-1)*(n-2)))
    z = np.divide(score-np.sign(score), np.sqrt(var), out=np.zeros(m), where=var>0)
    zhr = z/np.sqrt(factor)
    return pd.DataFrame(dict(mean_NEP_gCm2yr=x.mean(0), sen_slope_gCm2yr2=slope,
        sen_intercept=np.median(x, axis=0)-slope*np.median(YEARS),
        MK_S=score, variance=var, p_original=2*stats.norm.sf(abs(z)),
        **rho, acf_cutoff=cutoff, variance_factor_hr3=factor,
        z_hr3=zhr, p_hr3=2*stats.norm.sf(abs(zhr)), significant_hr3=abs(zhr)>stats.norm.ppf(.975)))


def province_bootstrap(y):
    # Preserve the original random stream.
    n, B, L = len(y), 4000, 3
    rng = np.random.default_rng(20261011)
    # Advance past the archived monthly, strata, covariance and sensitivity draws.
    for block in (3,3,3,3,3,3,2,3,5,7):
        rng.integers(0, n, (B, int(np.ceil(n/block)), 1))
    starts = rng.integers(0, n, (B, n//L, 1))
    idx = ((starts+np.arange(L)) % n).reshape(B, n)
    fit = stats.theilslopes(y, YEARS, method="separate")
    line = fit.intercept + YEARS*fit.slope
    e = y-line
    e -= e.mean()
    simulated = line + e[idx]
    i, j = np.triu_indices(n, 1)
    slopes = np.median((simulated[:, j]-simulated[:, i])/(j-i), axis=1)
    # Verify the fixed-time refit against the slope-addition formula in trend_utils.py.
    ref = fit.slope + np.median((e[idx[:, j]]-e[idx[:, i]])/(j-i), axis=1)
    np.testing.assert_allclose(slopes, ref, rtol=0, atol=2e-12)
    return np.quantile(slopes, [.025, .975])
