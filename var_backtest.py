# -*- coding: utf-8 -*-
"""One-day-ahead VaR backtest: turns the RV forecasts into downside VaR and
evaluates economic value via Kupiec, Christoffersen and the quantile (tick) loss.

Models compared (per window): multi-factor EEMD-GA-SVR, no-factor EEMD-GA-SVR,
HAR-RV, AR(1). sigma_t = k * sqrt(RV_hat_t), where the unit/level constant k is
calibrated on the TRAINING window only (k^2 = mean(r_train^2)/mean(RV_train)).
VaR uses a Normal quantile (baseline) and a standardized Student-t quantile
(robustness, df fitted on training standardized returns).
"""
import numpy as np, pandas as pd
from scipy import stats

panel = pd.read_pickle("outputs/panel.pkl").sort_values("Trddt").reset_index(drop=True)
panel["Trddt"] = pd.to_datetime(panel["Trddt"])

WIN = {"2008GFC":   ("2007-07-01", "2008-03-01", "2008-12-31"),
       "2020COVID": ("2020-01-01", "2020-07-01", "2020-10-31")}
ALPHAS = [0.05, 0.01]


def har_ar_forecast(ts, bs, es):
    p = panel.copy()
    p["l1"] = p["RV"].shift(1); p["l5"] = p["RV"].rolling(5).mean().shift(1)
    p["l22"] = p["RV"].rolling(22).mean().shift(1)
    p = p.dropna(subset=["l1", "l5", "l22"])
    tr = p[(p["Trddt"] >= ts) & (p["Trddt"] < bs)]; te = p[(p["Trddt"] >= bs) & (p["Trddt"] <= es)]
    # HAR
    A = np.c_[np.ones(len(tr)), tr[["l1", "l5", "l22"]].to_numpy()]
    c = np.linalg.lstsq(A, tr["RV"].to_numpy(), rcond=None)[0]
    har = c[0] + te[["l1", "l5", "l22"]].to_numpy() @ c[1:]
    # AR1
    A1 = np.c_[np.ones(len(tr)), tr[["l1"]].to_numpy()]
    c1 = np.linalg.lstsq(A1, tr["RV"].to_numpy(), rcond=None)[0]
    ar = c1[0] + te[["l1"]].to_numpy() @ c1[1:]
    return pd.DataFrame({"Trddt": te["Trddt"].values, "HAR": har, "AR1": ar})


def kupiec(N, T, a):
    if N == 0 or N == T: return np.nan, np.nan
    pi = N / T
    lr = -2 * ((T - N) * np.log(1 - a) + N * np.log(a)
               - (T - N) * np.log(1 - pi) - N * np.log(pi))
    return lr, stats.chi2.sf(lr, 1)


def christoffersen_cc(I, a):
    I = np.asarray(I, int); N = I.sum(); T = len(I)
    n = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for i in range(1, T): n[(I[i-1], I[i])] += 1
    def L(p, k): return k * np.log(p) if (p > 0 and k > 0) else 0.0
    pi01 = n[(0,1)]/max(n[(0,0)]+n[(0,1)], 1); pi11 = n[(1,1)]/max(n[(1,0)]+n[(1,1)], 1)
    pi = (n[(0,1)]+n[(1,1)])/max(sum(n.values()), 1)
    lr_ind = -2 * (L(1-pi, n[(0,0)]+n[(1,0)]) + L(pi, n[(0,1)]+n[(1,1)])
                   - L(1-pi01, n[(0,0)]) - L(pi01, n[(0,1)])
                   - L(1-pi11, n[(1,0)]) - L(pi11, n[(1,1)]))
    lr_uc, _ = kupiec(N, T, a)
    lr_cc = (lr_uc if not np.isnan(lr_uc) else 0) + lr_ind
    return stats.chi2.sf(lr_cc, 2) if not np.isnan(lr_uc) else np.nan


def tick_loss(r, q, a):           # q = quantile (negative); pinball loss
    u = r - q
    return np.mean(u * (a - (u < 0)))


rows = []
for w, (ts, bs, es) in WIN.items():
    f = pd.read_csv(f"outputs/{w}_factor/pred_{w}_factor.csv", parse_dates=["Trddt"])
    n_ = pd.read_csv(f"outputs/{w}_nofactor/pred_{w}_nofactor.csv", parse_dates=["Trddt"])
    m = f.rename(columns={"RV_pred_sum": "MF"}).merge(
        n_[["Trddt", "RV_pred_sum"]].rename(columns={"RV_pred_sum": "NF"}), on="Trddt")
    m = m.merge(har_ar_forecast(ts, bs, es), on="Trddt", how="left")
    gm = pd.read_csv(f"outputs/gm_{w}.csv", parse_dates=["Trddt"])
    m = m.merge(gm[["Trddt", "GM"]], on="Trddt", how="left")
    # actual daily return aligned to the test dates
    m = m.merge(panel[["Trddt", "ret"]], on="Trddt", how="left")
    r = m["ret"].to_numpy()

    # training-window calibration of the unit/level constant k
    tr = panel[(panel["Trddt"] >= ts) & (panel["Trddt"] < bs)]
    k = np.sqrt(np.mean(tr["ret"].to_numpy()**2) / np.mean(tr["RV"].to_numpy()))
    # Student-t df from training standardized returns (using true RV)
    z_tr = tr["ret"].to_numpy() / (k * np.sqrt(np.maximum(tr["RV"].to_numpy(), 1e-9)))
    df = max(stats.t.fit(z_tr, floc=0, fscale=1)[0], 3.0)

    for label, col in [("EEMD-GA-SVR (+factor)", "MF"), ("EEMD-GA-SVR (no-factor)", "NF"),
                       ("GARCH-MIDAS", "GM"), ("HAR-RV", "HAR"), ("AR(1)", "AR1")]:
        sig = k * np.sqrt(np.maximum(m[col].to_numpy(), 1e-9))
        for a in ALPHAS:
            zN = stats.norm.ppf(a)
            zT = np.sqrt((df - 2) / df) * stats.t.ppf(a, df)
            for dist, z in [("N", zN), ("t", zT)]:
                q = sig * z                       # return quantile (negative)
                I = (r < q).astype(int); N = int(I.sum()); T = len(I)
                _, p_kup = kupiec(N, T, a)
                p_cc = christoffersen_cc(I, a)
                ql = tick_loss(r, q, a) * 1e4      # in 1e-4 return units
                rows.append(dict(window=w, model=label, alpha=a, dist=dist,
                                 viol=N, nobs=T, rate=100*N/T, exp=100*a,
                                 p_kup=p_kup, p_cc=p_cc, ql=ql, k=k, df=df))

res = pd.DataFrame(rows)
pd.set_option("display.width", 160, "display.max_rows", 200)
for w in WIN:
    print(f"\n===== {w}  (k={res[res.window==w].k.iloc[0]:.4f}, t-df={res[res.window==w].df.iloc[0]:.1f}) =====")
    for a in ALPHAS:
        print(f"\n  -- {int(a*100)}% VaR --   (expected viol rate {a*100:.0f}%)")
        sub = res[(res.window==w) & (res.alpha==a)]
        print("   model                       dist  viol/T   rate%   Kupiec_p  CC_p    tickL(1e-4)")
        for _, x in sub.iterrows():
            cc = x["p_cc"]
            print(f"   {x['model']:26s}  {x['dist']}    {x['viol']:2d}/{x['nobs']:<3d}  {x['rate']:5.2f}   "
                  f"{x['p_kup']:6.3f}   {cc if not np.isnan(cc) else float('nan'):6.3f}  {x['ql']:7.3f}")
res.to_csv("outputs/var_backtest.csv", index=False)
print("\nsaved -> outputs/var_backtest.csv")


# ---- emit a concise LaTeX table for the 2008 main window (Normal-quantile VaR) ----
def g(model, a):
    x = res[(res.window == "2008GFC") & (res.model == model) & (res.alpha == a) & (res.dist == "N")].iloc[0]
    return x["rate"], x["p_kup"], x["ql"]

order = ["EEMD-GA-SVR (+factor)", "EEMD-GA-SVR (no-factor)", "GARCH-MIDAS", "HAR-RV", "AR(1)"]
disp = {"EEMD-GA-SVR (+factor)": r"\textbf{EEMD-GA-SVR (+factor)}",
        "EEMD-GA-SVR (no-factor)": "EEMD-GA-SVR (no-factor)", "GARCH-MIDAS": "GARCH-MIDAS",
        "HAR-RV": "HAR-RV", "AR(1)": "AR(1)"}
body = []
for mdl in order:
    r5, p5, q5 = g(mdl, 0.05); r1, p1, _ = g(mdl, 0.01)
    pf = lambda p: r"$<$0.001" if p < 0.001 else f"{p:.3f}"
    body.append(f"{disp[mdl]} & {r5:.1f} & {pf(p5)} & {r1:.1f} & {pf(p1)} & {q5:.2f} \\\\")
tab = (r"""\begin{table}[t]
\centering
\caption{VaR backtest on the main window (2008 GFC, $n=208$, Normal-quantile VaR). Violation rate in \%, expected $5\%$/$1\%$; Kupiec is the unconditional-coverage $p$-value (a rate matching nominal is \emph{not} rejected); tick loss ($\times10^{-4}$) is the $5\%$ quantile loss (lower is better).}
\label{tab:var}
\small
\begin{tabular}{l cc cc c}
\toprule
 & \multicolumn{2}{c}{$5\%$ VaR} & \multicolumn{2}{c}{$1\%$ VaR} & Tick loss\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & Viol.\% & Kupiec $p$ & Viol.\% & Kupiec $p$ & ($5\%$)\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
open("tex_build/table_var.tex", "w").write(tab)
print("wrote tex_build/table_var.tex")
