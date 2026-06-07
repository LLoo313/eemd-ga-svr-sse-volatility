import pandas as pd, numpy as np
from PyEMD import EEMD

# ---- RV (target) ----
df = pd.read_excel("HF_IndexRealized.xlsx", dtype={"Indcd": str})
df = df[df["Indcd"] == "000001"].copy()
df["Trddt"] = pd.to_datetime(df["Trddt"])
df = df.dropna(subset=["RV"]).groupby("Trddt", as_index=False).agg({"RV": "mean"}).sort_values("Trddt").reset_index(drop=True)

rv = df["RV"].to_numpy()
rv_range = np.max(rv) - np.min(rv)
noise_width = 0.3 * np.std(rv) / (rv_range + 1e-12)
eemd = EEMD(trials=200, noise_width=noise_width, parallel=False)
eemd.noise_seed(2026)
eemd.eemd(rv)
imfs, residue = eemd.get_imfs_and_residue()
print("nIMF", imfs.shape[0])

result = df[["Trddt", "RV"]].copy()
for i in range(imfs.shape[0]):
    result[f"IMF{i+1}"] = imfs[i]
result["Residue"] = residue
recon = np.max(np.abs(result["RV"].to_numpy() - (result.filter(like="IMF").sum(axis=1).to_numpy() + result["Residue"].to_numpy())))
print("recon err", recon)

# ---- RSI14 from SZIndex ----
sz = pd.read_excel("SZIndex.xlsx", parse_dates=["Date"]).sort_values("Date")
def rsi_wilder(close, n=14):
    delta = close.diff(); gain = delta.clip(lower=0); loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1/n, adjust=False).mean(); al = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = ag/al; rsi = 100 - 100/(1+rs)
    rsi[(ag==0)&(al==0)]=50; rsi[(al==0)&(ag>0)]=100; rsi[(ag==0)&(al>0)]=0
    return rsi
sz["RSI14"] = rsi_wilder(sz["close"], 14)
result["RSI14"] = result["Trddt"].map(sz.set_index("Date")["RSI14"])

# ---- Turnover ----
qx = pd.read_excel("QX_TRM.xlsx", parse_dates=["TradingDate"])
qx = qx.loc[(qx["MarketType"]==1) & (qx["Parameter"]==1), ["TradingDate","TurnoverRate1","TurnoverRate2"]]
result = result.merge(qx.rename(columns={"TradingDate":"Trddt"}), on="Trddt", how="left")

# ---- EPU (monthly) ----
epu = pd.read_csv("RERR_ChinaEPUIndexM.csv", parse_dates=["SgnMonth"])
epu["ym"]=epu["SgnMonth"].dt.to_period("M")
result["ym"]=result["Trddt"].dt.to_period("M")
result = result.merge(epu[["ym","EPUBasedOnMN"]], on="ym", how="left")

# ---- CICSI (monthly sentiment) ----
ci = pd.read_csv("QX_CICSI.csv", parse_dates=["SgnMonth"])
ci["ym"]=ci["SgnMonth"].dt.to_period("M")
result = result.merge(ci[["ym","CICSI","StdCICSI","StdExMacroCICSI"]], on="ym", how="left").drop(columns=["ym"])

result.to_pickle("/tmp/panel.pkl")
print("panel rows", len(result), "cols", list(result.columns))
print(result[["RSI14","TurnoverRate1","EPUBasedOnMN","StdExMacroCICSI"]].notna().mean())
