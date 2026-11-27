"""
HVEB fast models (electrode boiler), version 2026-11-20 handover.

Model 1 (scalars): response surfaces for power, T_max and the energy balance for T_mean;
a physics formula for the tip share; constants for the hot spot.
Model 2 (slice): one XGBoost model for the 40 x 40 temperature grid.

    from ml_model.hveb.hveb_predict import predict
    res = predict(level_pct=60, T0_C=150, t_s=1.0)

Inputs outside the valid range (features.json) raise ValueError.
Models are loaded once, when this module is first imported.
"""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
F = json.loads((HERE / "features.json").read_text(encoding="utf-8"))
G, RS = F["geometry"], F["response_surfaces"]
P_END, SLOPE_G, GAMMA = RS["P_end_MW"], RS["g_MW_per_m"], RS["gamma_per_s"]
C_MAX = np.array(RS["c_max"], dtype=float)
INPUT_NAMES = F["inputs"]["names"]          # ["level_pct", "T0_C", "t_s"]
VALID_RANGE = F["inputs"]["valid_range"]

MODEL2 = xgb.XGBRegressor()
MODEL2.load_model(str(HERE / F["model2"]["file"]))
MODEL2.set_params(n_jobs=1)                 # one thread: a slice has at most 1600 points
HOT_SPOT = {
    name: json.loads((HERE / F["model1"][name]["file"]).read_text(encoding="utf-8"))["value"]
    for name in ["r_hot_m", "z_hot_m"]
}


def check_inputs(level_pct, T0_C, t_s):
    """Return (level_pct, T0_C, t_s) as floats. Raise ValueError if not a number or outside the valid range."""
    values = []
    for name, raw in zip(INPUT_NAMES, (level_pct, T0_C, t_s)):
        try:
            x = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
        if not np.isfinite(x):
            raise ValueError(f"{name} must be a finite number, got {raw!r}")
        lo, hi = VALID_RANGE[name]
        if not lo <= x <= hi:
            raise ValueError(f"{name} = {x:g} is outside the valid range {lo} .. {hi}")
        values.append(x)
    return tuple(values)


def S(T0_C):
    # conductivity factor: sigma(T0) / sigma(T_ref)
    s = F["S"]
    return (s["a"] * T0_C + s["b"]) / (s["a"] * s["T_ref"] + s["b"])


def wetted_length(level_pct):
    # h (m): 1.09 m x level, rounded to the centimeter
    return round(G["full_wetted_m"] * level_pct / 100, 2)


def predict_model1(level_pct, T0_C, t_s):
    """Power, T_mean, T_max, hot spot and tip share at one operating point."""
    level_pct, T0_C, t_s = check_inputs(level_pct, T0_C, t_s)
    h, t, s = wetted_length(level_pct), t_s, S(T0_C)
    power_start = s * (P_END + SLOPE_G * h)                                    # MW at t = 0
    energy_MJ = power_start * (t + GAMMA * t**2 / 2)
    volume = G["A_water_m2"] * (G["z_tip_m"] + h - G["z_bottom_m"]) - G["A_rods_m2"] * h
    L = P_END / SLOPE_G
    return {
        "power_MW_A": float(power_start * (1 + GAMMA * t)),
        "T_mean_C": float(T0_C + 1e6 * energy_MJ / (G["rho_kgm3"] * G["cp_JkgK"] * volume)),
        "T_max_C": float(T0_C + s * t * (np.array([1.0, h, t, h * t]) @ C_MAX)),
        "r_hot_m": HOT_SPOT["r_hot_m"],
        "z_hot_m": HOT_SPOT["z_hot_m"],
        "tip_share_pct": float(100 * (min(h, G["tip_zone_m"]) + L) / (h + L)),
    }


def predict_slice(level_pct, T0_C, t_s):
    """T in deg C on the 40 x 40 grid: rows z (bottom to top), columns r (inner to outer). NaN above the liquid."""
    level_pct, T0_C, t_s = check_inputs(level_pct, T0_C, t_s)
    grid = F["model2"]["grid"]
    r_norm, z_norm = np.meshgrid(np.linspace(0, 1, grid["n"]), np.linspace(0, 1, grid["n"]))
    surface_z = G["z_tip_m"] + wetted_length(level_pct)
    wet = grid["z_min_m"] + grid["z_span_m"] * z_norm <= surface_z + 1e-6
    n = int(wet.sum())
    X = np.c_[np.full(n, level_pct), np.full(n, T0_C), np.full(n, t_s), r_norm[wet], z_norm[wet]].astype(float)
    T = np.full(r_norm.shape, np.nan)
    T[wet] = T0_C + t_s * S(T0_C) * MODEL2.predict(X).astype(float)
    return T


def predict(level_pct, T0_C, t_s):
    """All outputs for one operating point, as plain Python numbers and lists (for the JSON result)."""
    level_pct, T0_C, t_s = check_inputs(level_pct, T0_C, t_s)
    sc = predict_model1(level_pct, T0_C, t_s)
    T = predict_slice(level_pct, T0_C, t_s)
    finite = T[np.isfinite(T)]
    return {
        "power_MW_A": sc["power_MW_A"],
        "T_mean_C": sc["T_mean_C"],
        "T_max_C": sc["T_max_C"],
        "tip_share_pct": sc["tip_share_pct"],
        "hot_spot_r_m": sc["r_hot_m"],
        "hot_spot_z_m": sc["z_hot_m"],
        "slice_mean_T_C": float(finite.mean()),
        "slice_T_C": [[None if not np.isfinite(v) else float(v) for v in row] for row in T],
    }
