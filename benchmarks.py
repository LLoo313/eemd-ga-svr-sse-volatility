"""
Benchmark ladder for the 'Further Comparative Analysis of Various Methods' section.

Models (all evaluated one-step-ahead on the same high-volatility test window):
    AR1        : RV_t = a + b*RV_{t-1}                       (naive autoregression)
    HAR-RV     : RV_t = a + b1*RV_{t-1} + b2*RV_{t-1:t-5} + b3*RV_{t-1:t-22}  (Corsi, 2009)
    GA-SVR     : single GA-tuned SVR on RV lag-1 (no decomposition)
    GA-SVR+F   : single GA-tuned SVR on RV lag-1 + exogenous factors (no decomposition)
    EEMD-GA-SVR / +F are produced by eemd_ga_svr.py and merged in for the final table.
"""
import numpy as np, pandas as pd, warnings, json, argparse
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")
from sweep import ga_svr, MACRO, TECH  # reuse GA implementation + factor lists

ALL_FACTORS = MACRO + TECH

def metrics(t, p):
    mse = mean_squared_error(t, p)
    return dict(MSE=float(mse), RMSE=float(np.sqrt(mse)),
                MAE=float(mean_absolute_error(t, p)),
                MAPE=float(np.mean(np.abs((t - p) / (t + 1e-12)) * 100)))

def har_design(rv):
    d = pd.DataFrame({"rv": rv})
    d["l1"] = d["rv"].shift(1)
    d["l5"] = d["rv"].rolling(5).mean().shift(1)
    d["l22"] = d["rv"].rolling(22).mean().shift(1)
    return d

def run(panel, a, b, c):
    p = panel.copy().sort_values("Trddt").reset_index(drop=True)
    p["RV_lag"] = p["RV"].shift(1)
    p["RV_l5"] = p["RV"].rolling(5).mean().shift(1)
    p["RV_l22"] = p["RV"].rolling(22).mean().shift(1)
    for f in ALL_FACTORS: p[f + "_lag"] = p[f].shift(1)
    p = p.dropna(subset=["RV_lag", "RV_l5", "RV_l22"] + [f + "_lag" for f in ALL_FACTORS]).reset_index(drop=True)
    tr = p[(p["Trddt"] >= a) & (p["Trddt"] < b)]; te = p[(p["Trddt"] >= b) & (p["Trddt"] <= c)]
    yt = te["RV"].to_numpy(float)
    res = {}

    # AR1
    X = tr[["RV_lag"]].to_numpy(); Y = tr["RV"].to_numpy()
    A = np.c_[np.ones(len(X)), X]; coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    pr = coef[0] + te[["RV_lag"]].to_numpy() @ coef[1:]; res["AR1"] = metrics(yt, pr.ravel())

    # HAR-RV
    Xh = tr[["RV_lag", "RV_l5", "RV_l22"]].to_numpy(); Ah = np.c_[np.ones(len(Xh)), Xh]
    ch = np.linalg.lstsq(Ah, tr["RV"].to_numpy(), rcond=None)[0]
    prh = ch[0] + te[["RV_lag", "RV_l5", "RV_l22"]].to_numpy() @ ch[1:]; res["HAR"] = metrics(yt, prh.ravel())

    # single GA-SVR (RV lag only)  and  GA-SVR + factors
    folds = list(TimeSeriesSplit(n_splits=5).split(np.arange(len(tr))))
    for name, cols in [("GASVR", ["RV_lag"]), ("GASVR_F", ["RV_lag"] + [f + "_lag" for f in ALL_FACTORS])]:
        Xtr = tr[cols].to_numpy(float); Xte = te[cols].to_numpy(float); ytr = tr["RV"].to_numpy(float)
        sx, sy = StandardScaler(), StandardScaler()
        Xtr_s = np.ascontiguousarray(sx.fit_transform(Xtr)); Xte_s = sx.transform(Xte)
        ytr_s = np.ascontiguousarray(sy.fit_transform(ytr.reshape(-1, 1)).ravel())
        bp = ga_svr(Xtr_s, ytr_s, folds, 2026)
        m = SVR(kernel="rbf", **bp, cache_size=500); m.fit(Xtr_s, ytr_s)
        pr = sy.inverse_transform(m.predict(Xte_s).reshape(-1, 1)).ravel(); res[name] = metrics(yt, pr)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_start", required=True); ap.add_argument("--test_start", required=True)
    ap.add_argument("--test_end", required=True); ap.add_argument("--label", default="window")
    args = ap.parse_args()
    panel = pd.read_pickle("/tmp/panel2.pkl")
    res = run(panel, args.train_start, args.test_start, args.test_end)
    for k, v in res.items():
        print(f"{k:10s} MSE={v['MSE']:.5f} RMSE={v['RMSE']:.5f} MAE={v['MAE']:.5f} MAPE={v['MAPE']:.2f}%")
    json.dump(res, open(f"/tmp/bench_{args.label}.json", "w"), indent=2)
