"""
EEMD-GA-SVR multi-factor volatility forecasting for the Shanghai Composite Index.

Pipeline:  signal decomposition (EEMD) -> per-component GA-tuned SVR forecast -> ensemble reconstruction.
Two configurations are produced and compared:
    * no-factor   : each IMF/Residue is predicted from its own lag-1 value only.
    * multi-factor: each IMF/Residue is predicted from its own lag-1 value plus a set of
                    exogenous lag-1 factors (daily technical indicators + macro-uncertainty +
                    investor-sentiment factors).

Outputs (per configuration), written to ./outputs/<tag>/:
    * params_<tag>.csv                 GA-optimised (C, gamma, epsilon) and CV-MSE per component
    * Pred_<comp>_<tag>.png            true vs predicted line chart for every IMF and the Residue
    * Pred_RV_Sum_<tag>.png            true vs predicted line chart for the reconstructed RV
    * metrics_<tag>.json               MSE / RMSE / MAE / MAPE on the test set

Author: (finance engineering paper)  -- LSTM and permutation-entropy stages removed.
"""
import os, json, argparse, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyEMD import EEMD
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- config
RANDOM_SEED = 2026
POP, GEN, PATIENCE, DIV_THR = 20, 100, 10, 0.2
BOUNDS = {"C": (-2, 3), "gamma": (-4, 1), "epsilon": (-4, -1)}   # log10 search bounds

# Exogenous factor blocks --------------------------------------------------------------
# Frequency-matched factor assignment (mirrors the "decompose -> forecast-by-frequency ->
# reconstruct" logic and the GARCH-MIDAS intuition):
#   * high-frequency IMFs (IMF1..IMF_N_HIFREQ)  <- DAILY technical / micro-structure factors
#         (fast-moving information that explains transitory volatility bursts);
#   * residual long-run trend                   <- MONTHLY macro-uncertainty (EPU) + sentiment (CICSI)
#         (slow-moving fundamentals that drive the secular volatility level);
#   * intermediate IMFs                          <- own lag only.
# Loading the piecewise-constant monthly series onto the smooth intermediate IMFs would only inject
# style drift, so they are deliberately confined to the residual trend.
DAILY_TECH = ["RSI14", "TurnoverRate1", "ret", "MACDhist", "BBW", "MOM10", "VOLCHG", "AMIHUD", "RV_lag5"]
MACRO_MONTHLY = ["EPUBasedOnMN", "StdExMacroCICSI"]   # EPU (policy uncertainty) + CICSI (sentiment)
ALL_FACTORS = DAILY_TECH + MACRO_MONTHLY
N_HIFREQ = 4   # IMF1..IMF4 are treated as the high-frequency band


# ============================================================ data / decomposition
def rsi_wilder(close, n=14):
    delta = close.diff(); gain = delta.clip(lower=0); loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / n, adjust=False).mean(); al = loss.ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + ag / al)
    rsi[(ag == 0) & (al == 0)] = 50; rsi[(al == 0) & (ag > 0)] = 100; rsi[(ag == 0) & (al > 0)] = 0
    return rsi


def build_panel(data_dir="."):
    """Compute realized volatility, EEMD components, and the full exogenous factor matrix."""
    # ---- realized volatility (target) ----
    df = pd.read_excel(os.path.join(data_dir, "HF_IndexRealized.xlsx"), dtype={"Indcd": str})
    df = df[df["Indcd"] == "000001"].copy()
    df["Trddt"] = pd.to_datetime(df["Trddt"])
    df = (df.dropna(subset=["RV"]).groupby("Trddt", as_index=False)
            .agg({"RV": "mean"}).sort_values("Trddt").reset_index(drop=True))

    # ---- EEMD decomposition (noise-assisted, 200 trials) ----
    rv = df["RV"].to_numpy()
    noise_width = 0.3 * np.std(rv) / (np.ptp(rv) + 1e-12)
    eemd = EEMD(trials=200, noise_width=noise_width, parallel=False)
    eemd.noise_seed(RANDOM_SEED)
    eemd.eemd(rv)
    imfs, residue = eemd.get_imfs_and_residue()
    result = df[["Trddt", "RV"]].copy()
    for i in range(imfs.shape[0]):
        result[f"IMF{i + 1}"] = imfs[i]
    result["Residue"] = residue
    recon = np.max(np.abs(result["RV"].to_numpy()
                          - (result.filter(like="IMF").sum(axis=1).to_numpy() + result["Residue"].to_numpy())))
    print(f"[EEMD] n_imf={imfs.shape[0]}  max reconstruction error={recon:.2e}")

    # ---- daily technical factors (from SZIndex OHLCV) ----
    sz = pd.read_excel(os.path.join(data_dir, "SZIndex.xlsx"), parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    c, v, amt = sz["close"], sz["volume"], sz["amt"]
    ret = np.log(c / c.shift(1))
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26; macdhist = macd - macd.ewm(span=9, adjust=False).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    bbw = (2 * sd) / mid * 100 * 2
    mom10 = c / c.shift(10) - 1
    volchg = np.log(v / v.shift(1))
    amihud = (ret.abs() / amt.replace(0, np.nan)) * 1e10
    sz["RSI14"] = rsi_wilder(c, 14)
    tech = pd.DataFrame({"Trddt": sz["Date"], "RSI14": sz["RSI14"], "ret": ret, "MACDhist": macdhist,
                         "BBW": bbw, "MOM10": mom10, "VOLCHG": volchg, "AMIHUD": amihud})
    result = result.merge(tech, on="Trddt", how="left")
    result["RV_lag5"] = result["RV"].rolling(5).mean().shift(1)

    # ---- turnover (daily) ----
    qx = pd.read_excel(os.path.join(data_dir, "QX_TRM.xlsx"), parse_dates=["TradingDate"])
    qx = qx.loc[(qx["MarketType"] == 1) & (qx["Parameter"] == 1), ["TradingDate", "TurnoverRate1"]]
    result = result.merge(qx.rename(columns={"TradingDate": "Trddt"}), on="Trddt", how="left")

    # ---- EPU (monthly economic-policy uncertainty) ----
    epu = pd.read_csv(os.path.join(data_dir, "RERR_ChinaEPUIndexM.csv"), parse_dates=["SgnMonth"])
    epu["ym"] = epu["SgnMonth"].dt.to_period("M"); result["ym"] = result["Trddt"].dt.to_period("M")
    result = result.merge(epu[["ym", "EPUBasedOnMN"]], on="ym", how="left")

    # ---- CICSI (monthly investor sentiment) ----
    ci = pd.read_csv(os.path.join(data_dir, "QX_CICSI.csv"), parse_dates=["SgnMonth"])
    ci["ym"] = ci["SgnMonth"].dt.to_period("M")
    result = result.merge(ci[["ym", "StdExMacroCICSI"]], on="ym", how="left").drop(columns=["ym"])

    n_imf = imfs.shape[0]
    components = [f"IMF{i}" for i in range(1, n_imf + 1)] + ["Residue"]
    return result, components


# ============================================================ genetic algorithm
def _decode(ind):
    (lc, hc), (lg, hg), (le, he) = BOUNDS["C"], BOUNDS["gamma"], BOUNDS["epsilon"]
    return 10 ** (lc + ind[0] * (hc - lc)), 10 ** (lg + ind[1] * (hg - lg)), 10 ** (le + ind[2] * (he - le))


def ga_optimize_svr(Xtr, ytr, folds, seed):
    """Real-coded GA with roulette selection, uniform crossover, Gaussian mutation, elitism, early stop."""
    rng = np.random.default_rng(seed)
    pop = rng.random((POP, 3)); cache = {}

    def fitness(ind):
        key = ind.tobytes()
        if key in cache:
            return cache[key]
        C, g, e = _decode(ind); mse = 0.0
        for tr, va in folds:
            m = SVR(kernel="rbf", C=C, gamma=g, epsilon=e, cache_size=500)
            m.fit(Xtr[tr], ytr[tr]); mse += mean_squared_error(ytr[va], m.predict(Xtr[va]))
        cache[key] = float(mse / len(folds)); return cache[key]

    fit = [fitness(ind) for ind in pop]
    bi = int(np.argmin(fit)); best, best_fit = pop[bi].copy(), float(fit[bi]); no_improve = 0
    for _ in range(GEN):
        div = float(np.mean(np.std(pop, axis=0)))
        cx, mut = (0.8, 0.1) if div < DIV_THR else (0.6, 0.05)
        new_pop, new_fit = [best.copy()], [best_fit]                 # elitism
        while len(new_pop) < POP:
            inv = 1.0 / (np.asarray(fit) + 1e-12); p = inv / inv.sum()
            i, j = rng.choice(len(pop), size=2, replace=False, p=p)
            p1, p2 = pop[i].copy(), pop[j].copy()
            if rng.random() < cx:
                mask = rng.random(3) < 0.5; c1, c2 = np.where(mask, p1, p2), np.where(mask, p2, p1)
            else:
                c1, c2 = p1, p2
            for child in (c1, c2):
                for k in range(3):
                    if rng.random() < mut:
                        child[k] = np.clip(child[k] + rng.normal(0, 0.1), 0, 1)
                if len(new_pop) < POP:
                    new_pop.append(child); new_fit.append(fitness(child))
        pop, fit = np.asarray(new_pop), new_fit
        gb = float(min(fit))
        if gb < best_fit - 1e-8:
            best_fit = gb; best = pop[int(np.argmin(fit))].copy(); no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            break
    C, g, e = _decode(best)
    return {"C": C, "gamma": g, "epsilon": e}, best_fit


# ============================================================ per-component forecast
def forecast_component(comp, tr, te, feature_cols, seed):
    Xtr = tr[feature_cols].to_numpy(float); Xte = te[feature_cols].to_numpy(float)
    ytr = tr[comp].to_numpy(float); yte = te[comp].to_numpy(float)
    sx, sy = StandardScaler(), StandardScaler()
    Xtr_s = np.ascontiguousarray(sx.fit_transform(Xtr)); Xte_s = sx.transform(Xte)
    ytr_s = np.ascontiguousarray(sy.fit_transform(ytr.reshape(-1, 1)).ravel())
    folds = list(TimeSeriesSplit(n_splits=5).split(np.arange(len(tr))))
    params, cv_mse = ga_optimize_svr(Xtr_s, ytr_s, folds, seed)
    model = SVR(kernel="rbf", **params, cache_size=500); model.fit(Xtr_s, ytr_s)
    pred = sy.inverse_transform(model.predict(Xte_s).reshape(-1, 1)).ravel()
    return comp, yte, pred, params, cv_mse


# ============================================================ experiment driver
def run_experiment(panel, components, train_start, test_start, test_end, use_factors, tag, outdir="outputs"):
    p = panel.copy()
    p["RV_lag"] = p["RV"].shift(1)
    for col in components:
        p[col + "_lag"] = p[col].shift(1)
    for f in ALL_FACTORS:
        p[f + "_lag"] = p[f].shift(1)
    need = [c + "_lag" for c in components] + [f + "_lag" for f in ALL_FACTORS]
    p = p.dropna(subset=need).reset_index(drop=True)

    tr = p[(p["Trddt"] >= train_start) & (p["Trddt"] < test_start)]
    te = p[(p["Trddt"] >= test_start) & (p["Trddt"] <= test_end)]
    hifreq = [f"IMF{i}" for i in range(1, N_HIFREQ + 1)]
    print(f"\n[{tag}] use_factors={use_factors}  n_train={len(tr)}  n_test={len(te)}")

    def feature_cols(comp):
        if not use_factors:
            return [comp + "_lag"]
        if comp in hifreq:                       # high-frequency band -> daily technical factors
            block = DAILY_TECH
        elif comp == "Residue":                  # long-run trend -> monthly macro/sentiment factors
            block = MACRO_MONTHLY
        else:                                    # intermediate IMFs -> own lag only
            block = []
        return [comp + "_lag"] + [f + "_lag" for f in block]

    out = Parallel(n_jobs=max(1, (os.cpu_count() or 4) - 1), prefer="threads")(
        delayed(forecast_component)(comp, tr, te, feature_cols(comp), RANDOM_SEED + i)
        for i, comp in enumerate(components))

    odir = os.path.join(outdir, tag); os.makedirs(odir, exist_ok=True)
    dates = te["Trddt"].to_numpy()
    rv_true = te["RV"].to_numpy(float); rv_pred = np.zeros(len(te))
    rows = []
    for comp, yte, pred, params, cv_mse in sorted(out, key=lambda r: components.index(r[0])):
        rv_pred += pred
        rows.append({"component": comp, "C": params["C"], "gamma": params["gamma"],
                     "epsilon": params["epsilon"], "cv_mse": cv_mse})
        plt.figure(figsize=(11, 4))
        plt.plot(dates, yte, label="True", linewidth=1.2)
        plt.plot(dates, pred, label="Predicted", linewidth=1.2, linestyle="--")
        plt.title(f"{comp}: True vs Predicted ({tag})"); plt.xlabel("Date"); plt.ylabel(comp)
        plt.legend(); plt.xticks(rotation=45); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(odir, f"Pred_{comp}_{tag}.png"), dpi=150); plt.close()

    pd.DataFrame(rows).to_csv(os.path.join(odir, f"params_{tag}.csv"), index=False)

    mse = mean_squared_error(rv_true, rv_pred); rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(rv_true, rv_pred))
    mape = float(np.mean(np.abs((rv_true - rv_pred) / (rv_true + 1e-12))) * 100)
    metrics = {"tag": tag, "use_factors": use_factors, "n_train": len(tr), "n_test": len(te),
               "MSE": float(mse), "RMSE": rmse, "MAE": mae, "MAPE": mape}
    json.dump(metrics, open(os.path.join(odir, f"metrics_{tag}.json"), "w"), indent=2)
    print(f"[{tag}] MSE={mse:.5f}  RMSE={rmse:.5f}  MAE={mae:.5f}  MAPE={mape:.2f}%")

    plt.figure(figsize=(11, 4))
    plt.plot(dates, rv_true, label="RV True", linewidth=1.3)
    plt.plot(dates, rv_pred, label="RV Predicted (sum)", linewidth=1.3, linestyle="--")
    plt.title(f"Reconstructed RV: True vs Predicted ({tag})"); plt.xlabel("Date"); plt.ylabel("RV")
    plt.legend(); plt.xticks(rotation=45); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(odir, f"Pred_RV_Sum_{tag}.png"), dpi=150); plt.close()

    res = pd.DataFrame({"Trddt": dates, "RV_true": rv_true, "RV_pred_sum": rv_pred})
    res.to_csv(os.path.join(odir, f"pred_{tag}.csv"), index=False)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--train_start", required=True)
    ap.add_argument("--test_start", required=True)
    ap.add_argument("--test_end", required=True)
    ap.add_argument("--label", default="window")
    args = ap.parse_args()

    panel, components = build_panel(args.data_dir)
    for use_factors in (False, True):
        suffix = "factor" if use_factors else "nofactor"
        run_experiment(panel, components, args.train_start, args.test_start, args.test_end,
                       use_factors, tag=f"{args.label}_{suffix}")
