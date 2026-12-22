"""Recompute regional and spatial statistics from the calibrated simulation."""
from itertools import combinations, permutations
from pathlib import Path
import json

import netCDF4
import numpy as np
import pandas as pd
from scipy import stats, signal
from trends import hr3, province_bootstrap, YEARS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
ZONES = {1:"NV", 3:"BU", 11:"HP", 12:"MH", 13:"NB", 14:"SH"}


def save(table, name):
    table.to_csv(OUT / (name + ".csv"), index=False)


def residual(y):
    return signal.detrend(y, axis=0)


def contributions(parts, total):
    """OLS-detrended covariance shares. Columns are additive components."""
    r = residual(total)
    return 100 * (r @ residual(parts)) / (r @ r)


def climate(months, zone):
    d = months[months.zone == zone].sort_values(["year", "month"])
    days = d.days.to_numpy().reshape(39, 12)
    annual = []
    for key in ["NEP", "P", "T", "SW"]:
        x = d[key].to_numpy().reshape(39, 12)
        annual.append(x.sum(1) if key in ("P", "NEP") else np.average(x, axis=1, weights=days))
    a = residual(np.column_stack(annual))
    a /= a.std(0, ddof=1)
    y, x = a[:, 0], a[:, 1:]
    # Average the incremental R-squared over all six predictor orders.
    lmg = np.zeros(3)
    for order in permutations(range(3)):
        old = 0
        for i, key in enumerate(order):
            mat = x[:, order[:i+1]]
            beta = np.linalg.lstsq(mat, y, rcond=None)[0]
            e = y - mat @ beta
            score = 1 - (e @ e)/(y @ y)
            lmg[key] += (score - old)/6
            old = score
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return pd.DataFrame(dict(zone=zone, factor=["P","T","SW"], beta=beta,
                             R2=score, LMG_R2=lmg, LMG_pct=100*lmg/score))


def spatial(grid):
    d = pd.read_csv(DATA/"drivers.csv", float_precision="round_trip")
    y = grid.set_index("cell_id").loc[d.cell_id, "mean_NEP_gCm2yr"].to_numpy()
    opts = json.loads((DATA/"breaks.json").read_text())
    strata = d[["cell_id","LC"]].copy()
    for key, opt in opts.items():
        strata[key] = np.searchsorted(opt["breaks"][1:-1], d[key], side="left")+1
    save(strata, "strata")
    factors = list(opts)+["LC"]
    # Resample whole 50 km blocks, keeping the original cut points.
    block = d.block50.to_numpy()
    n = block.max()+1
    draws = np.random.default_rng(20261013).multinomial(n, np.ones(n)/n, 1000)
    z = y-y.mean()
    def sse(ix, k):
        def sums(weights):
            arr = np.bincount(ix, weights=weights, minlength=n*k).reshape(n,k)
            return draws @ arr
        count, total, sq = sums(None), sums(z), sums(z*z)
        return (sq-np.divide(total**2,count,out=np.zeros_like(total),where=count>0)).sum(1)
    sst = sse(block, 1)
    rows = []
    for size in (1,2):
        for keys in combinations(factors, size):
            labels = strata.groupby(list(keys)).ngroup().to_numpy()
            q = 1 - np.sum((y-pd.Series(y).groupby(labels).transform("mean").to_numpy())**2)/(z@z)
            k = labels.max()+1
            lo, hi = np.quantile(1-sse(block*k+labels,k)/sst,[.025,.975])
            rows.append(dict(factor="+".join(keys),q=q,low=lo,high=hi))
    save(pd.DataFrame(rows), "spatial_q")


def main():
    OUT.mkdir(exist_ok=True)
    with netCDF4.Dataset("memory", memory=(DATA/"annual_grid_NEP.nc").read_bytes()) as f:
        f.set_auto_mask(False)
        np.testing.assert_array_equal(f["year"][:], YEARS)
        x, w, zone, ids = [f[k][:] for k in ("NEP","area","zone","cell_id")]
    grid = hr3(x)
    grid["cell_id"] = ids
    grid["q_BY"] = stats.false_discovery_control(grid.p_hr3, method="by")
    save(grid, "grid")
    months = pd.read_csv(DATA/"regional_monthly.csv")
    np.testing.assert_allclose(months.NEP,months.GPP-months.ER,atol=2e-5)
    annual = pd.DataFrame({"Henan":np.average(x,axis=1,weights=w)}, index=YEARS)
    shares, monthly = [], []
    for code, name in ZONES.items():
        mask = zone == code
        shares.append(w[mask].sum()/w.sum())
        annual[name] = np.average(x[:,mask],axis=1,weights=w[mask])
        m = months[months.zone==name].pivot(index="year",columns="month",values="NEP").to_numpy()
        np.testing.assert_allclose(m.sum(1),annual[name],atol=1e-6)
        monthly.append(m)
    save(annual.rename_axis("year").reset_index(), "annual")
    trends = hr3(annual.to_numpy())
    trends["region"] = annual.columns
    trends.loc[1:,"q_BY_regions"] = stats.false_discovery_control(trends.p_hr3.iloc[1:], method="by")
    save(trends, "trends")
    print("Henan mean, Sen slope, 95% interval:",annual.Henan.mean(),
          trends.sen_slope_gCm2yr2[0],province_bootstrap(annual.Henan.to_numpy()))
    y = annual.Henan.to_numpy()
    parts = annual.iloc[:,1:].to_numpy()*shares
    np.testing.assert_allclose(parts.sum(1),y)
    t = YEARS-YEARS.mean()
    table = pd.DataFrame(dict(zone=list(ZONES.values()),area_pct=np.array(shares)*100,
        mean_pct=100*parts.mean(0)/y.mean(),OLS_component=(t@parts)/(t@t),
        variance_pct=contributions(parts,y)))
    order = np.argsort(residual(y))
    for label, ix in [("low",order[:5]),("high",order[-5:])]:
        table[label+"_anomaly_component"] = residual(parts)[ix].mean(0)
    save(table,"contributions")
    m_all = [np.average(monthly,axis=0,weights=shares)]+monthly
    save(pd.concat([pd.DataFrame(dict(region=k,month=np.arange(1,13),
        mean=m.mean(0),OLS_slope=(t@m)/(t@t),variance_pct=contributions(m,m.sum(1))))
        for k,m in zip(annual.columns,m_all)]),"seasonality")
    save(pd.concat([climate(months,k) for k in ["NV","HP"]]), "climate")
    spatial(grid)


if __name__ == "__main__":
    main()

