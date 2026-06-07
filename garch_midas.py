# -*- coding: utf-8 -*-
"""GARCH-MIDAS benchmark (Engle, Ghysels & Sohn 2013) with a monthly EPU long-run
driver. Estimated by ML on the full history up to each test window (the standard
setup for the monthly MIDAS component); one-step-ahead conditional-variance
forecasts over the test window are rescaled to RV units (training-calibrated) and
compared with the realized volatility of the other benchmarks."""
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution, NonlinearConstraint
from scipy import stats

K = 12          # MIDAS lag (months)
panel = pd.read_pickle("outputs/panel.pkl").sort_values("Trddt").reset_index(drop=True)
panel["Trddt"] = pd.to_datetime(panel["Trddt"])
panel["ym"] = panel["Trddt"].dt.to_period("M")

# monthly EPU series, standardized (log then z-score)
epu_m = panel.groupby("ym")["EPUBasedOnMN"].first()
months = list(epu_m.index)
Xm = np.log(epu_m.values); Xm = (Xm - Xm.mean()) / Xm.std()
midx = {m: i for i, m in enumerate(months)}                 # month -> index
panel["mi"] = panel["ym"].map(midx).to_numpy()


def beta_weights(w, K):
    j = np.arange(1, K + 1)
    raw = (1 - j / (K + 1)) ** (w - 1)
    return raw / raw.sum()


def long_run(m, th, w):
    """monthly log-tau using previous K months of EPU (no look-ahead)."""
    d = beta_weights(w, K)
    L = np.full(len(months), np.nan)
    for j in range(K, len(months)):
        L[j] = m + th * np.dot(d, Xm[j - K:j][::-1])     # months j-1, j-2, ..., j-K
    return L                                                 # length n_months


def negll(theta, r, mi):
    mu, a, b, m, th, w = theta
    if a < 0 or b < 0 or a + b > 0.999 or w <= 1.0:
        return 1e10
    L = long_run(m, th, w)
    tau_day = np.exp(L[mi])
    if np.any(~np.isfinite(tau_day)) or np.nanmin(tau_day) <= 0:
        return 1e10
    T = len(r); g = 1.0; ll = 0.0; n = 0
    start = np.argmax(np.isfinite(tau_day))                  # first day with valid tau
    for t in range(start + 1, T):
        if not np.isfinite(tau_day[t - 1]):
            continue
        resid = r[t - 1] - mu
        g = (1 - a - b) + a * resid * resid / tau_day[t - 1] + b * g
        h = tau_day[t] * g
        if h <= 0 or not np.isfinite(h):
            return 1e10
        ll += np.log(h) + (r[t] - mu) ** 2 / h
        n += 1
    return 0.5 * ll if n > 100 else 1e10


def fit_forecast(test_start, test_end, lookback_years=5):
    p = panel.copy()
    r_all = (p["ret"].to_numpy() * 100.0)
    mi_all = p["mi"].to_numpy()
    # estimation window: ~lookback_years of daily data ending at test_start
    est_lo = pd.Timestamp(test_start) - pd.DateOffset(years=lookback_years)
    est_idx = np.where((p["Trddt"] >= est_lo) & (p["Trddt"] < pd.Timestamp(test_start)))[0]
    r_est = r_all[est_idx]; mi_est = mi_all[est_idx]
    bnds = [(-0.5, 0.5), (1e-3, 0.4), (0.30, 0.98), (-3, 3), (0.0, 3), (1.01, 30)]  # theta>=0
    stat = NonlinearConstraint(lambda x: x[1] + x[2], 0.0, 0.995)   # alpha+beta < 1
    res = differential_evolution(negll, bnds, args=(r_est, mi_est), seed=2026,
                                 maxiter=120, popsize=20, tol=1e-7, polish=False,
                                 mutation=(0.5, 1.0), constraints=(stat,))
    mu, a, b, m, th, w = res.x
    best = res
    # full-sample one-step-ahead h_t (recursion runs through test window with observed r)
    L = long_run(m, th, w); tau_day = np.exp(L[mi_all])
    T = len(r_all); g = 1.0; h = np.full(T, np.nan)
    start = np.argmax(np.isfinite(tau_day))
    for t in range(start + 1, T):
        resid = r_all[t - 1] - mu
        g = (1 - a - b) + a * resid * resid / tau_day[t - 1] + b * g
        h[t] = tau_day[t] * g
    p["h"] = h
    est_mask = (p["Trddt"] >= est_lo) & (p["Trddt"] < pd.Timestamp(test_start))
    c = p.loc[est_mask, "RV"].mean() / p.loc[est_mask & np.isfinite(p["h"]), "h"].mean()
    p["GM"] = c * p["h"]                                     # rescale to RV units
    te = p[(p["Trddt"] >= test_start) & (p["Trddt"] <= test_end)].copy()
    return te[["Trddt", "RV", "GM"]], dict(mu=mu, alpha=a, beta=b, m=m, theta=th, w=w, c=c, ll=-best.fun)


def metrics(t, f):
    e = t - f; return dict(RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)),
                           MAPE=np.mean(np.abs(e / t)) * 100)


WIN = {"2008GFC": ("2008-03-01", "2008-12-31"), "2020COVID": ("2020-07-01", "2020-10-31")}
for w, (bs, es) in WIN.items():
    te, par = fit_forecast(bs, es)
    te.to_csv(f"outputs/gm_{w}.csv", index=False)
    mt = metrics(te["RV"].to_numpy(), te["GM"].to_numpy())
    print(f"\n=== GARCH-MIDAS  {w}  (n_test={len(te)}) ===")
    print(f"  params: mu={par['mu']:.3f} alpha={par['alpha']:.3f} beta={par['beta']:.3f} "
          f"(a+b={par['alpha']+par['beta']:.3f}) m={par['m']:.2f} theta={par['theta']:.3f} "
          f"w={par['w']:.2f} scale_c={par['c']:.3f}")
    print(f"  RMSE={mt['RMSE']:.3f}  MAE={mt['MAE']:.3f}  MAPE={mt['MAPE']:.2f}%")
    print(f"  forecast range: [{te['GM'].min():.3f}, {te['GM'].max():.3f}]  RV range: [{te['RV'].min():.3f}, {te['RV'].max():.3f}]")
