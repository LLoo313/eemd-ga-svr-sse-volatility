# Reproducibility package — EEMD–GA–SVR volatility forecasting

Code and derived data for the paper *"Forecasting stock market volatility with an
EEMD–GA–SVR multi-factor hybrid model: the case of the Shanghai Composite Index"*
(Zitong Li, Liang Wang).

## Contents

| File | Purpose |
|------|---------|
| `eemd_ga_svr.py`   | Core pipeline: panel building, EEMD decomposition, GA-tuned SVR per component, ensemble reconstruction, accuracy metrics. |
| `final_run.py`     | **Main entry point.** Runs both windows (2008 GFC, 2020 COVID) × both configs (no-factor, multi-factor); writes all artefacts to `outputs/`. |
| `benchmarks.py`    | Benchmark ladder: AR(1), HAR-RV, single GA-SVR (±factors). |
| `garch_midas.py`   | GARCH-MIDAS benchmark with monthly EPU long-run driver. |
| `var_backtest.py`  | Converts RV forecasts to one-day VaR; Kupiec / Christoffersen / tick-loss tests. |
| `build_panel.py`   | Reference script documenting raw-data ingestion and feature construction. |
| `make_paper_figs.py`, `make_flowchart.py` | Regenerate manuscript figures (PNG). |
| `make_plos_figs.py` | Convert figures to PLOS ONE TIFF (300 dpi, LZW) named `Fig1–5.tif`. |
| `outputs/panel.pkl` | Processed analysis panel (target RV + 12 IMFs + residue + all factors). |
| `outputs/summary_metrics.csv`, `var_backtest.csv`, `gm_*.csv`, `<window>_<config>/` | Intermediate and final results reported in the paper. |

## Environment

- Python 3.10+
- `numpy`, `pandas`, `scikit-learn`, `EMD-signal` (PyEMD), `matplotlib`, `Pillow`, `openpyxl`

```bash
pip install numpy pandas scikit-learn EMD-signal matplotlib Pillow openpyxl
```

## Reproducing the results

The processed panel (`outputs/panel.pkl`) is included, so the forecasting experiments and all
tables/figures can be reproduced **without** the raw data:

```bash
python final_run.py        # -> outputs/summary_metrics.csv + per-window results
python benchmarks.py       # -> benchmark ladder
python garch_midas.py      # -> GARCH-MIDAS predictions
python var_backtest.py     # -> outputs/var_backtest.csv
python make_paper_figs.py  # -> manuscript figures (PNG)
python make_plos_figs.py   # -> PLOS TIFFs (Fig1–5)
```

To rebuild the panel from scratch, place the raw inputs in this directory and run the
ingestion in `build_panel.py` / `eemd_ga_svr.build_panel`.

## Data sources (raw data NOT redistributed)

The raw inputs are obtained under licence from the **China Stock Market & Accounting Research
(CSMAR)** database (https://www.gtarsc.com) and cannot be redistributed. Researchers with a
CSMAR subscription can reconstruct them:

| Raw file | Content | Source |
|----------|---------|--------|
| `HF_IndexRealized.xlsx` | 5-minute realized volatility, SSE Composite (code 000001) | CSMAR |
| `SZIndex.xlsx` | Daily OHLCV of the index (technical factors) | CSMAR |
| `QX_TRM.xlsx` | Daily turnover rate | CSMAR |
| `RERR_ChinaEPUIndexM.csv` | Monthly China EPU index | https://www.policyuncertainty.com |
| `QX_CICSI.csv` | Monthly China investor-sentiment composite index (CICSI) | CSMAR |

The EPU index is publicly available; the CSMAR-sourced files require a subscription.
