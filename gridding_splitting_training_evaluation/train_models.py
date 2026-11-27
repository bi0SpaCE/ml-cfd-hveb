"""Train the HVEB fast models and write the handover folder.

    python train_models.py <cfd folder> <output folder>

<cfd folder> holds the CFD exports: case_<run>.csv and slice_raw_<run>.csv, in any subfolders.

Model 1: response surfaces for power and T_max, the energy balance for T_mean, tip share from the power
response surface, and a constant hot-spot position. Model 2: XGBoost on the scaled temperature rise of the slice.
Writes models/, features.json, test_cases.csv, results.json and README.md. predict_example.py, run_co2_cost.py,
test_runs.csv and grid_data_example/ are copied in by hand.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

DATA_DIR = Path(sys.argv[1])
OUT = Path(sys.argv[2])
(OUT / "models").mkdir(parents=True, exist_ok=True)

VERSION = "2026-11-20"
SEED = 7

# runs
TRAIN = ["G01", "G02", "G03", "G04", "G05", "G07", "G08", "G09", "G11", "G12", "G13", "G15"]
HELD_OUT = ["G06", "G10", "G14"]
TESTS = {"held-out G06, G10, G14": HELD_OUT, "outside X1 (10 %)": ["X1"], "outside X2 (175 °C)": ["X2"]}
FOLD_LEVELS = [20, 40, 60, 80, 100]

# geometry (m)
Z_BOTTOM = -1.60        # vessel bottom
Z_TIP = -1.30           # rod tips
TIP_ZONE = 0.10         # tip zone: the lowest 0.10 m of the rods
R_CENTER_CYL = 0.255    # wall of the center cylinder
R_INNER_CYL = 0.90      # wall of the inner cylinder
A_WATER = np.pi * (R_INNER_CYL**2 - R_CENTER_CYL**2)    # water cross-section between the two walls (m2)
A_RODS = 87 * np.pi * 0.025**2                           # 87 rods of 25 mm radius (m2)

# CFD water properties (constant)
RHO = 965.6     # kg/m3
CP = 4203.9     # J/(kg K)

FULL_WETTED = 1.09      # wetted rod length h at 100 % level (m)

# conductivity law B: sigma = k (A_SIGMA T + B_SIGMA) uS/cm
A_SIGMA, B_SIGMA, K_SIGMA, T_REF = 0.417, 67.81, 0.35, 145.0

# slice grid of model 2
N_GRID = 40
R_MIN, R_SPAN = 0.25, 0.65     # r = 0.25 + 0.65 r_norm
Z_SPAN = 1.39                  # z = -1.60 + 1.39 z_norm
R_NORM, Z_NORM = np.meshgrid(np.linspace(0, 1, N_GRID), np.linspace(0, 1, N_GRID))    # rows: z, columns: r
R_GRID = R_MIN + R_SPAN * R_NORM
Z_GRID = Z_BOTTOM + Z_SPAN * Z_NORM

IN2 = ["level_pct", "T0_C", "t_s", "r_norm", "z_norm"]
XGB2_SETTINGS = {"n_estimators": 400, "max_depth": 8, "learning_rate": 0.1}


def read_csv(path):
    # the files use "," or ";" as separator; rows of only separators are dropped
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig").dropna(how="all")


def wetted_length(level_pct):
    # h (m) at any level: 1.09 m x level, rounded to the centimeter (the rule of the wrapper)
    h = np.array([round(FULL_WETTED * float(level) / 100, 2) for level in np.atleast_1d(level_pct)])
    return h if np.ndim(level_pct) else float(h[0])


def S_of(T0_C):
    # conductivity factor: sigma(T0) / sigma(145 °C)
    return (A_SIGMA * np.asarray(T0_C, dtype=float) + B_SIGMA) / (A_SIGMA * T_REF + B_SIGMA)


def heat_capacity(h):
    # m c_p of the water (J/K): cross-section times water depth, minus the rods
    volume = A_WATER * (Z_TIP + h - Z_BOTTOM) - A_RODS * h
    return RHO * CP * volume


# ---------------------------------------------------------------- model 1
def fit_rs(train):
    # the fitted numbers of the response surfaces, as a dictionary

    # power: a straight line over time for each run, then a straight line over h
    rows = []
    for case_id, run in train.groupby("case_id"):
        S = S_of(run.T0_C.iloc[0])
        slope, P0 = np.polyfit(run.t_s.to_numpy(), run.power_MW_A.to_numpy() / S, 1)
        rows.append({"h": wetted_length(run.level_pct.iloc[0]), "P0": P0, "gamma": slope / P0})
    per_run = pd.DataFrame(rows)

    p = {}
    p["g"], p["P_end"] = np.polyfit(per_run.h, per_run.P0, 1)    # slope and intercept of P0 against h
    p["gamma"] = per_run.gamma.mean()

    # T_max: least squares for the four numbers of c_max on all rows
    h = wetted_length(train.level_pct.to_numpy(float))
    t = train.t_s.to_numpy(float)
    rise_ref = (train.T_max_C - train.T0_C).to_numpy() / S_of(train.T0_C)
    columns = np.column_stack([t, h * t, t**2, h * t**2])
    p["c_max"] = np.linalg.lstsq(columns, rise_ref, rcond=None)[0]

    # hot spot: at the same rod tip in every run (within 0.4 mm), so its mean position
    p["r_hot_m"] = train.r_hot_m.mean()
    p["z_hot_m"] = train.z_hot_m.mean()
    return p


def predict1(df, p):
    # the outputs of model 1 on the rows of df (columns level_pct, T0_C, t_s)
    h = wetted_length(df.level_pct.to_numpy(float))
    t = df.t_s.to_numpy(float)
    T0 = df.T0_C.to_numpy(float)
    S = S_of(T0)
    P0 = S * (p["P_end"] + p["g"] * h)                        # power at t = 0 (MW)
    energy_J = 1e6 * P0 * (t + p["gamma"] * t**2 / 2)         # power integrated from 0 to t
    features = np.column_stack([np.ones_like(h), h, t, h * t])
    pred = pd.DataFrame(index=df.index)
    pred["power_MW_A"] = P0 * (1 + p["gamma"] * t)
    pred["T_mean_C"] = T0 + energy_J / heat_capacity(h)
    pred["T_max_C"] = T0 + S * t * (features @ p["c_max"])
    pred["r_hot_m"] = p["r_hot_m"]
    pred["z_hot_m"] = p["z_hot_m"]
    pred["tip_share_pct"] = 100 * (p["P_end"] + p["g"] * np.minimum(h, TIP_ZONE)) / (p["P_end"] + p["g"] * h)
    return pred


def errors1(pred, true):
    # largest error of each output over the rows
    hot_spot_mm = 1000 * np.hypot(pred.r_hot_m.to_numpy() - true.r_hot_m.to_numpy(), pred.z_hot_m.to_numpy() - true.z_hot_m.to_numpy())
    return {
        "Power (%)": np.max(np.abs(100 * (pred.power_MW_A.to_numpy() / true.power_MW_A.to_numpy() - 1))),
        "T_mean (°C)": np.max(np.abs(pred.T_mean_C.to_numpy() - true.T_mean_C.to_numpy())),
        "T_max (°C)": np.max(np.abs(pred.T_max_C.to_numpy() - true.T_max_C.to_numpy())),
        "Hot spot (mm)": np.max(hot_spot_mm),
        "Tip share (% points)": np.max(np.abs(pred.tip_share_pct.to_numpy() - true.tip_share_pct.to_numpy())),
    }


def relative_l2(prediction, cfd, reference=0.0):
    # relative L2 error in %: ||p - c|| / ||c - reference||
    prediction, cfd = np.asarray(prediction, dtype=float), np.asarray(cfd, dtype=float)
    return 100 * np.linalg.norm(prediction - cfd) / np.linalg.norm(cfd - reference)


# ---------------------------------------------------------------- model 2
def wet_mask(surface_z):
    # True where a grid point is under water
    return Z_GRID <= surface_z + 1e-6


def grid_slice(raw, surface_z):
    # raw export of one run -> {time: 40 x 40 array of T_C}
    raw = raw[raw.y_m > 0]
    wet = wet_mask(surface_z)
    grids = {}
    for t, part in raw.groupby("t_s"):
        points = part[["y_m", "z_m"]].to_numpy()
        values = part.T_C.to_numpy()
        all_points, all_values = [points], [values]
        # mirror the points within 0.05 m of each boundary across it
        for axis, boundary in [(0, R_CENTER_CYL), (0, R_INNER_CYL), (1, Z_BOTTOM), (1, surface_z)]:
            near = np.abs(points[:, axis] - boundary) < 0.05
            mirrored = points[near].copy()
            mirrored[:, axis] = 2 * boundary - mirrored[:, axis]
            all_points.append(mirrored)
            all_values.append(values[near])
        all_points = np.vstack(all_points)
        all_values = np.concatenate(all_values)
        grid = LinearNDInterpolator(all_points, all_values)(R_GRID, Z_GRID)
        holes = np.isnan(grid) & wet
        if holes.any():
            grid[holes] = NearestNDInterpolator(all_points, all_values)(R_GRID[holes], Z_GRID[holes])
        grid[~wet] = np.nan
        grids[round(float(t), 1)] = grid
    return grids


def fit2(train):
    # XGBoost on the rise rate divided by S
    y = (train.T_C - train.T0_C).to_numpy() / (train.t_s.to_numpy() * S_of(train.T0_C))
    model = xgb.XGBRegressor(tree_method="hist", n_jobs=2, random_state=SEED, **XGB2_SETTINGS)
    return model.fit(train[IN2].to_numpy(float), y)


def predict2(model, df, S=None):
    # temperature at the rows of df (columns of IN2)
    if S is None:
        S = S_of(df.T0_C)
    y = model.predict(df[IN2].to_numpy(float)).astype(float)
    return df.T0_C.to_numpy() + df.t_s.to_numpy() * S * y


def predict_slice(model, level_pct, T0_C, t_s):
    # 40 x 40 array of T_C, NaN above the water surface
    wet = wet_mask(Z_TIP + wetted_length(level_pct))
    points = pd.DataFrame({"level_pct": float(level_pct), "T0_C": float(T0_C), "t_s": float(t_s), "r_norm": R_NORM[wet], "z_norm": Z_NORM[wet]})
    grid = np.full(R_NORM.shape, np.nan)
    grid[wet] = predict2(model, points)
    return grid


def errors2(prediction, true):
    error = prediction - true.T_C.to_numpy()
    return {"RMSE (°C)": np.sqrt(np.mean(error**2)), "worst point (°C)": np.abs(error).max(),
            "relative L2 of the rise (%)": relative_l2(prediction, true.T_C, true.T0_C)}


# ---------------------------------------------------------------- data
case_files, slice_files = {}, {}
for path in sorted(DATA_DIR.rglob("*.csv")):
    if any(part.startswith("_") for part in path.parts):    # folders that start with "_" are backups
        continue
    if path.name.startswith("case_"):
        case_files[path.stem.replace("case_", "")] = path
    if path.name.startswith("slice_raw_"):
        slice_files[path.stem.replace("slice_raw_", "")] = path

cases = pd.concat([read_csv(path) for path in case_files.values()], ignore_index=True)
runs = cases.groupby("case_id").agg(level_pct=("level_pct", "first"), T0_C=("T0_C", "first"), surface_z_m=("surface_z_m", "first"))

tables = []
for case_id in runs.index:
    wet = wet_mask(runs.surface_z_m[case_id])
    for t, grid in grid_slice(read_csv(slice_files[case_id]), runs.surface_z_m[case_id]).items():
        tables.append(pd.DataFrame({"case_id": case_id, "level_pct": runs.level_pct[case_id], "T0_C": runs.T0_C[case_id], "t_s": t,
                                    "r_norm": R_NORM[wet], "z_norm": Z_NORM[wet], "T_C": grid[wet]}))
slices = pd.concat(tables, ignore_index=True)

train1 = cases[cases.case_id.isin(TRAIN)].reset_index(drop=True)       # model 1: one row per run and time
train2 = slices[slices.case_id.isin(TRAIN)].reset_index(drop=True)     # model 2: one row per wet grid point
print(f"model 1: {len(train1)} training rows | model 2: {len(train2)} training rows")

# ---------------------------------------------------------------- training
start = time.perf_counter()
p = fit_rs(train1)
time_model1 = time.perf_counter() - start
start = time.perf_counter()
model2 = fit2(train2)
time_model2 = time.perf_counter() - start
print(f"training time: model 1 {time_model1:.3f} s, model 2 {time_model2:.2f} s")
print(f"power: P_end = {p['P_end']:.5f} MW, g = {p['g']:.5f} MW/m, gamma = {p['gamma']:.6f} 1/s")
print("T_max: c_max =", np.round(p["c_max"], 4))

# ---------------------------------------------------------------- model files
model2.save_model(OUT / "models" / "model2.json")
markers = {"power_MW_A": {"type": "response_surface", "formula": "power_MW_A"},
           "T_mean_C": {"type": "energy_balance", "formula": "T_mean_C"},
           "T_max_C": {"type": "response_surface", "formula": "T_max_C"},
           "tip_share_pct": {"type": "from_power_response_surface", "formula": "tip_share_pct"},
           "r_hot_m": {"type": "constant", "value": float(p["r_hot_m"])},
           "z_hot_m": {"type": "constant", "value": float(p["z_hot_m"])}}
for output, marker in markers.items():
    (OUT / "models" / f"model1_{output}.json").write_text(json.dumps(marker, indent=1))

features = {
    "version": VERSION,
    "inputs": {"names": ["level_pct", "T0_C", "t_s"], "units": ["%", "°C", "s"],
               "valid_range": {"level_pct": [20, 100], "T0_C": [130, 165], "t_s": [0, 2]}},
    "fixed": {"V_kV": 10.5, "f_Hz": 50, "sigma_law": "B: sigma = k (0.417 T + 67.81) uS/cm", "k": K_SIGMA},
    "S": {"formula": "S = (a * T0_C + b) / (a * T_ref + b)", "a": A_SIGMA, "b": B_SIGMA, "T_ref": T_REF},
    "geometry": {"z_bottom_m": Z_BOTTOM, "z_tip_m": Z_TIP, "full_wetted_m": FULL_WETTED, "tip_zone_m": TIP_ZONE,
                 "A_water_m2": A_WATER, "A_rods_m2": A_RODS, "rho_kgm3": RHO, "cp_JkgK": CP,
                 "wetted_m": "round(full_wetted_m * level_pct / 100, 2)",
                 "surface_z_m": "z_tip + wetted_m"},
    "response_surfaces": {"P_end_MW": float(p["P_end"]), "g_MW_per_m": float(p["g"]), "gamma_per_s": float(p["gamma"]),
                          "c_max": [float(value) for value in p["c_max"]],
                          "features": "F = [1, wetted_m, t_s, wetted_m * t_s]",
                          "power_MW_A": "S * (P_end + g * h) * (1 + gamma * t)",
                          "T_mean_C": "T0_C + 1e6 * S * (P_end + g * h) * (t + gamma * t^2 / 2) / (rho * cp * (A_water * (surface_z - z_bottom) - A_rods * h))",
                          "T_max_C": "T0_C + S * t_s * F @ c_max",
                          "tip_share_pct": "100 * (min(h, tip_zone) + L) / (h + L), L = P_end / g"},
    "model1": {output: {"file": f"models/model1_{output}.json", "type": marker["type"]} for output, marker in markers.items()},
    "model2": {"file": "models/model2.json", "type": "xgboost", "inputs": IN2,
               "target": "rise_rate_over_S", "output": "T_C = T0_C + t_s * S * y",
               "grid": {"n": N_GRID, "r_min_m": R_MIN, "r_span_m": R_SPAN, "z_min_m": Z_BOTTOM, "z_span_m": Z_SPAN,
                        "wet": "z <= surface_z_m", "rows": "z from bottom to top", "columns": "r from inner to outer",
                        "plane": "x = 0, y > 0 (between phases B and C), r = y"}},
    "xgboost_settings": {"model2": XGB2_SETTINGS, "tree_method": "hist", "random_state": SEED,
                         "other_parameters": "defaults of XGBoost"}}
(OUT / "features.json").write_text(json.dumps(features, indent=1, ensure_ascii=False), encoding="utf-8")

# ---------------------------------------------------------------- test cases: 5 points, expected outputs
points = pd.DataFrame({"level_pct": [100, 60, 40, 80, 30], "T0_C": [145, 165, 130, 150, 140], "t_s": [2.0, 1.0, 0.4, 1.5, 0.7]})
test_cases = pd.concat([points, predict1(points, p)], axis=1)
test_cases["slice_mean_T_C"] = [float(np.nanmean(predict_slice(model2, row.level_pct, row.T0_C, row.t_s))) for row in points.itertuples()]
test_cases.to_csv(OUT / "test_cases.csv", index=False, float_format="%.10g")

# ---------------------------------------------------------------- results
# largest error per output in each test group
largest = {}
for name, case_ids in TESTS.items():
    test = cases[cases.case_id.isin(case_ids)]
    largest[name] = errors1(predict1(test, p), test)
    test = slices[slices.case_id.isin(case_ids)]
    largest[name].update(errors2(predict2(model2, test), test))

# leave one level out: worst fold
grid_runs = cases[cases.case_id.isin(TRAIN + HELD_OUT)]
slices_grid = slices[slices.case_id.isin(TRAIN + HELD_OUT)]
folds1, folds2 = [], []
for level in FOLD_LEVELS:
    test = grid_runs[grid_runs.level_pct == level]
    folds1.append(errors1(predict1(test, fit_rs(grid_runs[grid_runs.level_pct != level])), test))
    test = slices_grid[slices_grid.level_pct == level]
    folds2.append(errors2(predict2(fit2(slices_grid[slices_grid.level_pct != level]), test), test))
largest["leave one level out (worst fold)"] = {**pd.DataFrame(folds1).max().to_dict(), **pd.DataFrame(folds2).max().to_dict()}

# relative L2 errors over all sample times of a group
groups = {"Training": TRAIN, "Held out": HELD_OUT, "X1": ["X1"], "X2": ["X2"]}
l2 = {}
for name, case_ids in groups.items():
    test = cases[cases.case_id.isin(case_ids)]
    pred = predict1(test, p)
    part = slices[slices.case_id.isin(case_ids)]
    e2 = errors2(predict2(model2, part), part)
    l2[name] = {"Power (%)": relative_l2(pred.power_MW_A, test.power_MW_A),
                "Mean temperature rise (%)": relative_l2(pred.T_mean_C, test.T_mean_C, test.T0_C),
                "Maximum temperature rise (%)": relative_l2(pred.T_max_C, test.T_max_C, test.T0_C),
                "Slice temperature rise (%)": e2["relative L2 of the rise (%)"],
                "Slice RMSE (°C)": e2["RMSE (°C)"], "Slice worst point (°C)": e2["worst point (°C)"]}

# model 2 on C1: constant conductivity of 200 uS/cm at 10 kV, so S of C1 replaces S
S_C1 = 200 / (K_SIGMA * (A_SIGMA * T_REF + B_SIGMA)) * (10.0 / 10.5) ** 2
part = slices[slices.case_id == "C1"]
c1 = errors2(predict2(model2, part, S=S_C1), part)

versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__}
results = {"version": VERSION, "training_rows": {"model1": len(train1), "model2": len(train2)},
           "training_time_s": {"model1": time_model1, "model2": time_model2},
           "largest_error": largest, "relative_l2": l2, "model2_on_C1": c1, "S_C1": S_C1, "versions": versions}
(OUT / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

table = pd.DataFrame(largest)
slice_row = {name: f"{column['RMSE (°C)']:.4f} ({column['worst point (°C)']:.3f})" for name, column in largest.items()}
shown = table.loc[["Power (%)", "T_mean (°C)", "T_max (°C)", "Hot spot (mm)", "Tip share (% points)", "relative L2 of the rise (%)"]].round(3).astype(object)
shown = shown.rename(index={"relative L2 of the rise (%)": "Slice T, model 2: relative L2 error of the rise (%)"})
shown.loc["Slice T, model 2: RMSE (worst point) (°C)"] = pd.Series(slice_row)
print(shown.to_string())
print(pd.DataFrame(l2).round(4).to_string())
print(f"model 2 on C1: RMSE {c1['RMSE (°C)']:.3f} °C, worst point {c1['worst point (°C)']:.2f} °C")

readme = f"""# HVEB fast models: handover, version {VERSION}

Model package of Task T4.1 (bi0SpaCE), Aarhus University. It replaces the version of 30 October 2026.

## What changed against 30 October

* Model 1 has no XGBoost part any more. Power and T_max are response surfaces, T_mean is the energy balance with the
  power response surface, tip share follows from the power response surface. The factor kappa is gone.
* Model 2 is unchanged. Trained again with the same settings, models/model2.json is identical to the file of 30 October.
* The keys of features.json changed ("response_surfaces" in place of "physics"). predict_example.py shows how to use them.

## Flags for the wrapper

**1. Code written for the handover of 30 October does not run on this folder as it is.** It stops with `KeyError: 'physics'`.
Two places in that code need a change:

| Code of 30 October | Now |
|---|---|
| reads the block "physics" of features.json (c_P, c_max, kappa) | the block is called "response_surfaces" (P_end_MW, g_MW_per_m, gamma_per_s, c_max). In the old form: c_P = [P_end, g, P_end * gamma, g * gamma] and kappa = 1 |
| loads models/model1_power_MW_A.json, model1_T_mean_C.json and model1_T_max_C.json as XGBoost models and multiplies the estimate by their output | these three files are markers. Nothing to load and no factor |

The functions predict_model1 and predict_slice in predict_example.py already do this and can be copied as they are.
The expected outputs changed with the model, so test_cases.csv of this folder replaces the old reference cases.

**2. The wetted rod length h is computed as in the wrapper:** h = round(1.09 * level_pct / 100, 2). Nothing to change there.
With this rule h moves in steps of 1 cm, so the predictions have small steps over the water level (about 0.08 MW in power
per step). A straight line between the CFD levels would be smooth. It differs from the rounded value by up to 0.008 m.
Example: level 25 % gives 0.27 m rounded and 0.275 m on the line, which is 3.37 against 3.41 MW at 145 °C and 2 s.

## Inputs and range

level_pct 20 to 100 % (of the 1.09 m wetted rod length), T0_C 130 to 165 °C, t_s 0 to 2 s.
Fixed: 10.5 kV, 50 Hz, sigma law B with k = 0.35, Wang et al. (2025) geometry, no flow, no boiling.

## Files

| File | Content |
|---|---|
| features.json | input names, units, range; S; geometry; numbers and formulas of the response surfaces; grid of model 2; XGBoost settings |
| models/model1_power_MW_A.json, model1_T_max_C.json | marker: the output is a response surface (numbers in features.json) |
| models/model1_T_mean_C.json | marker: energy balance with the power response surface |
| models/model1_tip_share_pct.json | marker: follows from the power response surface |
| models/model1_r_hot_m.json, model1_z_hot_m.json | constant: the hot spot is at the same rod tip in every run |
| models/model2.json | XGBoost slice model (native JSON) |
| predict_example.py | load the models, predict one point and one slice, time them, check test_cases.csv (numpy, pandas, xgboost only) |
| test_cases.csv | 5 input points with the expected outputs (slice_mean_T_C = mean of the model 2 slice) |
| results.json | the numbers of the result tables below, with more digits |
| train_models.py | trains the models and writes this folder |
| run_co2_cost.py | a run to the trip temperature, its record with energy, CO2 and cost, and the runs for a heat amount (numpy, pandas, xgboost only) |
| grid_data_example/ | grid data of Energi Data Service for DK1, 11 to 17 November 2026: day-ahead price, CO2 intensity (measured and forecast), tariffs |
| test_runs.csv | 54 runs of the example with the expected values |

## How the models work

S = sigma_B(T0) / sigma_B(145 °C).

Model 1. Power: P = S (P_end + g h) (1 + gamma t), with h the wetted rod length and t the time. T_mean: T0 plus the
energy of that power divided by the heat capacity of the water. T_max: T0 + S t (c_max . [1, h, t, h t]).
Tip share: 100 (min(h, 0.10) + L) / (h + L) with L = P_end / g. The numbers P_end, g, gamma and c_max are fitted to the
training runs by least squares. Hot spot: a constant position.

Model 2. XGBoost on [level_pct, T0_C, t_s, r_norm, z_norm] returns y, the local rise rate divided by S.
T = T0 + t S y at each wet point of the 40 x 40 grid.

## Run to the trip temperature, CO2 and cost (added 25 November 2026)

`run_co2_cost.py` uses model 1 for a whole heating run and adds the electricity data. The models and the other files are unchanged.

**Run.** A run starts at a water level and a start temperature and stops when the mean water temperature reaches the trip
temperature (179 °C, `T_TRIP_C`). The whole run is model 1: the power P = S (P_end + g h) (1 + gamma t), and T_mean from the
energy of that power. Model 1 is fitted to the first 2 s of the CFD runs, so after 2 s it is used outside its tested range.
As in the CFD runs, the water does not move and no heat leaves it.
`run_to_trip(level_pct, T0_C)` returns the run time and the heat, `run_state(level_pct, T0_C, t_s)` the power, T_mean and
energy at a time of the run.

**Record.** `record_run(level_pct, T0_C, start_dk, grid)` returns the start and end time (Danish time), the run time, the heat,
and the CO2 and the cost of the electricity. `record_runs` does this for a list of start times.

**Grid data.** `load_grid_data(folder)` reads four files of Energi Data Service (https://www.energidataservice.dk):
DayAheadPrices.csv (15 min), CO2Emis.csv and CO2EmisProg.csv (5 min, measured and forecast) and DatahubPricelist.csv (tariffs).
Price area DK1. Cost = day-ahead price + grid tariffs (Energinet, and Konstant Net at 10 to 20 kV) + electricity tax, without VAT.
`grid_data_example/` holds these files for DK1 from 11 to 17 November 2026, cut from the files downloaded on 18 November 2026.

**Runs for a heat amount.** `propose_runs(heat_MWh, window_start_dk, window_end_dk, T0_C, grid, objective)` gives the runs for a
heat amount inside a time window: the smallest number of runs, the lowest level at which they give the heat, and the start times
with the lowest cost (`"cost"`) or the lowest CO2 (`"co2"`, chosen with the CO2 forecast). `"at once"` starts the runs at the
start of the window, as a comparison. Two starts are at least 15 min apart (`GAP_MIN`). The model does not say how fast the
water gives off its heat, so this time is a setting.

`python run_co2_cost.py` runs an example (one run, and 2 MWh of heat on 17 November 2026) and checks it against `test_runs.csv`.
`python run_co2_cost.py <folder>` uses your own Energinet files. All runs are written to `run_log.csv` with their start and end times.

## Retrain

Data: case_<run>.csv and slice_raw_<run>.csv of every run under one folder (the CFD exports).
Training runs: {", ".join(TRAIN)}. Held-out: G06, G10, G14. Outside: X1 (10 %), X2 (175 °C).
`python train_models.py <cfd folder> <output folder>` fits the models and writes this folder.
Model 1 has no settings. Model 2: {XGB2_SETTINGS}, tree_method hist, seed {SEED}, all other XGBoost parameters at their defaults.

Versions: {", ".join(f"{name} {value}" for name, value in versions.items())}.

## Result table (largest error over the runs in each group)

{shown.to_markdown()}

## Relative L2 errors over all sample times (%), slice RMSE in °C

{pd.DataFrame(l2).round(4).to_markdown()}

Model 2 on C1: RMSE {c1['RMSE (°C)']:.3f} °C, worst point {c1['worst point (°C)']:.2f} °C.
"""
(OUT / "README.md").write_text(readme, encoding="utf-8")
print("written to", OUT.resolve())
