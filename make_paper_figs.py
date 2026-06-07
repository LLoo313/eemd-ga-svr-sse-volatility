"""Generate the summary figures used directly in the paper (saved to ./outputs/paper_figs/)."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = "outputs/paper_figs"; os.makedirs(OUT, exist_ok=True)
panel = pd.read_pickle("outputs/panel.pkl").sort_values("Trddt").reset_index(drop=True)

# ---- Fig A: full RV series with the two high-volatility study windows highlighted ----
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(panel["Trddt"], panel["RV"], linewidth=0.6, color="#33567a")
for (s, e, lab, col) in [("2008-03-01", "2008-12-31", "2008 GFC window", "#d62728"),
                         ("2020-07-01", "2020-10-31", "2020 COVID window", "#2ca02c")]:
    ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=col, alpha=0.25, label=lab)
ax.set_title("SSE Composite realized volatility (2003-2023) and the high-volatility test windows")
ax.set_xlabel("Date"); ax.set_ylabel("Realized volatility"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/FigA_RV_windows.png", dpi=160); plt.close(fig)

# ---- Fig B: EEMD decomposition of the RV series (IMF1..IMF12 + Residue) ----
comps = [f"IMF{i}" for i in range(1, 13)] + ["Residue"]
fig, axes = plt.subplots(len(comps) + 1, 1, figsize=(11, 16), sharex=True)
axes[0].plot(panel["Trddt"], panel["RV"], color="black", linewidth=0.5); axes[0].set_ylabel("RV", rotation=0, labelpad=25)
for ax, c in zip(axes[1:], comps):
    ax.plot(panel["Trddt"], panel[c], linewidth=0.5); ax.set_ylabel(c, rotation=0, labelpad=25)
    ax.tick_params(labelsize=7)
axes[-1].set_xlabel("Date")
fig.suptitle("EEMD decomposition of SSE realized volatility", y=0.995)
fig.tight_layout(); fig.savefig(f"{OUT}/FigB_EEMD_decomposition.png", dpi=150); plt.close(fig)

# ---- Fig C/D: factor vs no-factor reconstructed RV overlay, per window ----
for win, fname in [("2008GFC", "FigC_overlay_2008GFC.png"), ("2020COVID", "FigD_overlay_2020COVID.png")]:
    nf = pd.read_csv(f"outputs/{win}_nofactor/pred_{win}_nofactor.csv", parse_dates=["Trddt"])
    ff = pd.read_csv(f"outputs/{win}_factor/pred_{win}_factor.csv", parse_dates=["Trddt"])
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(nf["Trddt"], nf["RV_true"], color="black", linewidth=1.4, label="True RV")
    ax.plot(nf["Trddt"], nf["RV_pred_sum"], color="#1f77b4", linewidth=1.1, linestyle="--", label="EEMD-GA-SVR (no-factor)")
    ax.plot(ff["Trddt"], ff["RV_pred_sum"], color="#d62728", linewidth=1.1, linestyle="-.", label="EEMD-GA-SVR (multi-factor)")
    ax.set_title(f"Reconstructed RV: no-factor vs multi-factor ({win})")
    ax.set_xlabel("Date"); ax.set_ylabel("Realized volatility"); ax.legend(); ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator()); fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)

print("paper figures written to", OUT)
print(os.listdir(OUT))
