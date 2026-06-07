"""
Driver: produce all final results for the paper.

Main window      : 2008 global financial crisis  (train 2007-07 .. 2008-02, test 2008-03 .. 2008-12)
Robustness window: 2020 COVID-19 shock           (train 2020-01 .. 2020-06, test 2020-07 .. 2020-10)

For each window two configurations are run and compared:
    nofactor : every IMF / Residue predicted from its own lag-1 value.
    factor   : frequency-matched multi-factor model (daily technical on high-freq IMFs,
               EPU + CICSI on the residual trend).

All artefacts are written under ./outputs/<window>_<config>/.
A consolidated metrics table is printed and saved to ./outputs/summary_metrics.csv.
"""
import os, json
import pandas as pd
from eemd_ga_svr import build_panel, run_experiment

WINDOWS = {
    "2008GFC":  dict(train_start="2007-07-01", test_start="2008-03-01", test_end="2008-12-31"),
    "2020COVID": dict(train_start="2020-01-01", test_start="2020-07-01", test_end="2020-10-31"),
}

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    panel, components = build_panel(".")
    panel.to_pickle("outputs/panel.pkl")
    rows = []
    for win, w in WINDOWS.items():
        for use_factors in (False, True):
            tag = f"{win}_{'factor' if use_factors else 'nofactor'}"
            m = run_experiment(panel, components, w["train_start"], w["test_start"], w["test_end"],
                               use_factors=use_factors, tag=tag)
            m["window"] = win; m["config"] = "multi-factor" if use_factors else "no-factor"
            rows.append(m)
    summary = pd.DataFrame(rows)[["window", "config", "n_train", "n_test", "MSE", "RMSE", "MAE", "MAPE"]]
    summary.to_csv("outputs/summary_metrics.csv", index=False)
    print("\n================ SUMMARY ================")
    print(summary.to_string(index=False))
