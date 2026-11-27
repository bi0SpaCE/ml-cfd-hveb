"""Numbers for the answers document, from the final models (package of 20 November).

    python answer_numbers.py <train_models.py> <cfd folder>

Runs train_models.py into a scratch folder and reuses its data and functions. Writes numbers.json and parity.csv
next to this file.
"""
import contextlib
import io
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPT, CFD = Path(sys.argv[1]), sys.argv[2]
sys.argv = [str(SCRIPT), CFD, str(HERE / "scratch_package")]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(SCRIPT), run_name="__main__")

cases, slices, p, model2 = g["cases"], g["slices"], g["p"], g["model2"]
fit_rs, predict1, errors1 = g["fit_rs"], g["predict1"], g["errors1"]
fit2, predict2, errors2 = g["fit2"], g["predict2"], g["errors2"]
TRAIN, HELD_OUT, LEVELS = g["TRAIN"], g["HELD_OUT"], g["FOLD_LEVELS"]


def l2(prediction, cfd, reference=0.0):
    # relative L2 error as a fraction
    prediction, cfd = np.asarray(prediction, float), np.asarray(cfd, float)
    return float(np.linalg.norm(prediction - cfd) / np.linalg.norm(cfd - reference))


def all_errors(pred1, true1, pred2, true2):
    out = dict(errors1(pred1, true1))
    e2 = errors2(pred2, true2)
    out["Slice T, RMSE (°C)"] = e2["RMSE (°C)"]
    out["Slice T, worst point (°C)"] = e2["worst point (°C)"]
    out["Relative L2, power"] = l2(pred1.power_MW_A, true1.power_MW_A)
    out["Relative L2, T_mean rise"] = l2(pred1.T_mean_C, true1.T_mean_C, true1.T0_C)
    out["Relative L2, T_max rise"] = l2(pred1.T_max_C, true1.T_max_C, true1.T0_C)
    out["Relative L2, tip share"] = l2(pred1.tip_share_pct, true1.tip_share_pct)
    out["Relative L2, slice T rise"] = l2(pred2, true2.T_C, true2.T0_C)
    return {k: float(v) for k, v in out.items()}


numbers, parity = {}, []


def keep(group, true1, pred1):
    part = true1[["case_id", "level_pct", "T0_C", "t_s"]].copy()
    part["group"] = group
    for name in ["power_MW_A", "T_mean_C", "T_max_C", "r_hot_m", "z_hot_m", "tip_share_pct"]:
        part[name + "_cfd"], part[name + "_model"] = true1[name].to_numpy(), pred1[name].to_numpy()
    parity.append(part)


# Table A1: held-out, X1, X2 with the delivered models
table_a1 = {}
for name, ids in {"Held-out G06, G10, G14": HELD_OUT, "X1 (10 %)": ["X1"], "X2 (175 °C)": ["X2"]}.items():
    t1, t2 = cases[cases.case_id.isin(ids)], slices[slices.case_id.isin(ids)]
    pred1 = predict1(t1, p)
    table_a1[name] = all_errors(pred1, t1, predict2(model2, t2), t2)
    keep(name.split()[0], t1, pred1)

# Table A2: leave one level out, per fold (all G runs; refit both models in each fold)
grid1, grid2 = cases[cases.case_id.isin(TRAIN + HELD_OUT)], slices[slices.case_id.isin(TRAIN + HELD_OUT)]
table_a2 = {}
for level in LEVELS:
    t1, t2 = grid1[grid1.level_pct == level], grid2[grid2.level_pct == level]
    pred1 = predict1(t1, fit_rs(grid1[grid1.level_pct != level]))
    table_a2[f"Leave out {level} %"] = all_errors(pred1, t1, predict2(fit2(grid2[grid2.level_pct != level]), t2), t2)
    keep("fold", t1, pred1)
table_a1["Leave one level out, worst fold"] = pd.DataFrame(table_a2).max(axis=1).to_dict()

# Model 1 on its training runs and on the held-out runs
t1 = cases[cases.case_id.isin(TRAIN)]
fit_quality = {"Training runs": {k: float(v) for k, v in errors1(predict1(t1, p), t1).items()},
               "Held-out G06, G10, G14": {k: v for k, v in table_a1["Held-out G06, G10, G14"].items() if k in errors1(predict1(t1, p), t1)}}

# sign of the T_mean error and the start heating rate of T_max per level
pred = predict1(t1, p)
rise_ratio = ((pred.T_mean_C - t1.T0_C) / (t1.T_mean_C - t1.T0_C)).to_numpy()
first = cases[(cases.case_id.isin(TRAIN + HELD_OUT)) & np.isclose(cases.t_s, 0.2)]
rate = ((first.T_max_C - first.T0_C) / (0.2 * g["S_of"](first.T0_C))).groupby(first.level_pct).agg(["min", "max"])

# time for reading and gridding the runs
start = time.perf_counter()
for case_id, path in g["slice_files"].items():
    g["grid_slice"](g["read_csv"](path), g["runs"].surface_z_m[case_id])
for path in g["case_files"].values():
    g["read_csv"](path)
read_time = time.perf_counter() - start

numbers = {"table_a1": table_a1, "table_a2": table_a2, "fit_quality": fit_quality,
           "T_mean rise, model / CFD (training rows)": [float(rise_ratio.min()), float(np.median(rise_ratio)), float(rise_ratio.max())],
           "T_max start rate per level (°C/s, divided by S)": {str(int(k)): [float(v["min"]), float(v["max"])] for k, v in rate.iterrows()},
           "runs read": len(g["slice_files"]), "read and grid time (s)": read_time,
           "coefficients": {"P_end": float(p["P_end"]), "g": float(p["g"]), "gamma": float(p["gamma"]), "c_max": [float(c) for c in p["c_max"]],
                            "L": float(p["P_end"] / p["g"])}}
(HERE / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
pd.concat(parity, ignore_index=True).to_csv(HERE / "parity.csv", index=False)

pd.set_option("display.width", 250)
print(pd.DataFrame(table_a1).round(4).to_string())
print(pd.DataFrame(table_a2).round(4).to_string())
print(pd.DataFrame(fit_quality).round(4).to_string())
for key in list(numbers)[3:]:
    print(key, numbers[key])
