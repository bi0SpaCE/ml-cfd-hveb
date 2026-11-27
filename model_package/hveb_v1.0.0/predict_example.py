"""HVEB fast models: load, predict one point and one slice, time them, check test_cases.csv.

Needs numpy, pandas and xgboost. Run it in the handover folder: python predict_example.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
F = json.loads((HERE / "features.json").read_text(encoding="utf-8"))
G, RS = F["geometry"], F["response_surfaces"]
P_END, SLOPE_G, GAMMA = RS["P_end_MW"], RS["g_MW_per_m"], RS["gamma_per_s"]
C_MAX = np.array(RS["c_max"])

MODEL2 = xgb.XGBRegressor()
MODEL2.load_model(HERE / F["model2"]["file"])
MODEL2.set_params(n_jobs=1)    # one thread: a slice has at most 1600 points
HOT_SPOT = {name: json.loads((HERE / F["model1"][name]["file"]).read_text())["value"] for name in ["r_hot_m", "z_hot_m"]}


def S(T0_C):
    # conductivity factor: sigma(T0) / sigma(T_ref)
    s = F["S"]
    return (s["a"] * T0_C + s["b"]) / (s["a"] * s["T_ref"] + s["b"])


def wetted_length(level_pct):
    # h (m): 1.09 m x level, rounded to the centimeter (the rule of the wrapper)
    return round(G["full_wetted_m"] * level_pct / 100, 2)


def check_range(level_pct, T0_C, t_s):
    valid = F["inputs"]["valid_range"]
    for name, value in zip(["level_pct", "T0_C", "t_s"], [level_pct, T0_C, t_s]):
        if not valid[name][0] <= value <= valid[name][1]:
            print(f"warning: {name} = {value} is outside the trained range {valid[name]}")


def predict_model1(level_pct, T0_C, t_s):
    # power, T_mean, T_max, hot spot and tip share at one operating point
    check_range(level_pct, T0_C, t_s)
    h, t, s = wetted_length(level_pct), t_s, S(T0_C)
    power_start = s * (P_END + SLOPE_G * h)                                    # MW at t = 0
    energy_MJ = power_start * (t + GAMMA * t**2 / 2)
    volume = G["A_water_m2"] * (G["z_tip_m"] + h - G["z_bottom_m"]) - G["A_rods_m2"] * h
    L = P_END / SLOPE_G
    return {
        "power_MW_A": power_start * (1 + GAMMA * t),
        "T_mean_C": T0_C + 1e6 * energy_MJ / (G["rho_kgm3"] * G["cp_JkgK"] * volume),
        "T_max_C": T0_C + s * t * float(np.array([1.0, h, t, h * t]) @ C_MAX),
        "r_hot_m": HOT_SPOT["r_hot_m"],
        "z_hot_m": HOT_SPOT["z_hot_m"],
        "tip_share_pct": 100 * (min(h, G["tip_zone_m"]) + L) / (h + L),
    }


def predict_slice(level_pct, T0_C, t_s):
    # T_C on the 40 x 40 grid; rows z (bottom to top), columns r (inner to outer); NaN above the surface
    grid = F["model2"]["grid"]
    r_norm, z_norm = np.meshgrid(np.linspace(0, 1, grid["n"]), np.linspace(0, 1, grid["n"]))
    surface_z = G["z_tip_m"] + wetted_length(level_pct)
    wet = grid["z_min_m"] + grid["z_span_m"] * z_norm <= surface_z + 1e-6
    n = int(wet.sum())
    X = np.c_[np.full(n, level_pct), np.full(n, T0_C), np.full(n, t_s), r_norm[wet], z_norm[wet]].astype(float)
    T = np.full(r_norm.shape, np.nan)
    T[wet] = T0_C + t_s * S(T0_C) * MODEL2.predict(X).astype(float)
    return T


if __name__ == "__main__":
    print(f"HVEB fast models, version {F['version']}")
    print("one point (level 60 %, T0 150 °C, t 1.0 s):")
    for name, value in predict_model1(60, 150, 1.0).items():
        print(f"  {name:14s} {value:10.4f}")
    T = predict_slice(60, 150, 1.0)
    print(f"  slice: {T.shape}, {int(np.isfinite(T).sum())} wet points, mean {np.nanmean(T):.3f} °C")

    # time per prediction on one thread, at full level (all 1600 points of the slice are wet)
    predict_slice(100, 150, 1.0)
    start = time.perf_counter()
    for _ in range(5000):
        predict_model1(100, 150, 1.0)
    middle = time.perf_counter()
    for _ in range(200):
        predict_slice(100, 150, 1.0)
    end = time.perf_counter()
    print(f"time per prediction, one thread, full level: model 1 {1e3 * (middle - start) / 5000:.4f} ms, model 2 slice {1e3 * (end - middle) / 200:.2f} ms")

    cases = pd.read_csv(HERE / "test_cases.csv")
    worst = 0.0
    for row in cases.itertuples():
        pred = predict_model1(row.level_pct, row.T0_C, row.t_s)
        pred["slice_mean_T_C"] = float(np.nanmean(predict_slice(row.level_pct, row.T0_C, row.t_s)))
        worst = max(worst, max(abs(pred[name] - getattr(row, name)) / max(1.0, abs(getattr(row, name))) for name in pred))
    print(f"test_cases.csv: largest relative difference {worst:.1e} ({'OK' if worst < 1e-6 else 'CHECK'})")
