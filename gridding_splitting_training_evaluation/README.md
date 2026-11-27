# Gridding, splitting, training and evaluation

One script does all four stages: `train_models.py` (model package hveb_v1.0.0).
A second script, `answer_numbers.py`, adds an extra evaluation.

A copy of `train_models.py` as used for model package hveb_v1.0.0 is in `../model_package/hveb_v1.0.0/`.
This folder holds the maintained version.

## How to run

From this folder, with the training environment (`../requirements_training.txt`, Python 3.13) and the CFD
dataset from Zenodo unpacked in `../data/`:

```
# stages 1-4: grid the slices, split, train both models, evaluate; writes the model package
python train_models.py ../data ../outputs/package
```

| Script | Writes |
|---|---|
| `train_models.py` | `models/`, `features.json`, `test_cases.csv`, `results.json`, `README.md` in the output folder (the model package, see `../model_package/`) |

`train_models.py` needs `tabulate` 0.10.0 for its Markdown tables (in `../requirements_training.txt`).

## Where each stage is in `train_models.py`

| Stage | Code |
|---|---|
| 1. Gridding | grid settings at the top (`N_GRID`, `R_MIN`, `R_SPAN`, `Z_SPAN`, geometry); functions `wet_mask` and `grid_slice` |
| 2. Split | lists `TRAIN`, `HELD_OUT`, `TESTS`, `FOLD_LEVELS` at the top; the same split is in `runs_split.csv` |
| 3. Training | `fit_rs` (Model 1, response surfaces), `fit2` (Model 2, XGBoost); block "model files" writes `models/` and `features.json` |
| 4. Evaluation | block "results": largest error per test group, leave one level out, relative L2 per group, Model 2 on C1; writes `results.json` |

## Stage 1: gridding

Maps the raw CFD temperature on the plane x = 0 onto the fixed 40 x 40 grid used by Model 2.

- keep the half y > 0 (the gap between phases B and C) and use r = y;
- at each time, map the CFD points onto the grid r = 0.25 to 0.90 m, z = -1.60 to -0.21 m:
  the values are interpolated linearly onto the wet grid points, and the nearest CFD value is used where
  the linear interpolation is undefined;
- grid points above the water surface are left empty (600 wet points at 20 %, 1600 at 100 %);
- no rod treatment: the plane x = 0 cuts no rod.

## Stage 2: split by run

The data are split by run, never by time step or grid point. The run list is in `runs_split.csv`.

- Training: 12 runs (G01-G05, G07-G09, G11-G13, G15), all 10 saved times. Model 1: 120 rows. Model 2: 130 800 rows.
- Held out: G06 (60 %, 165 °C), G10 (80 %, 130 °C), G14 (40 %, 145 °C).
- Outside the valid range: X1 (10 %, 145 °C), X2 (100 %, 175 °C).
- Not used for training: C1, C2 (checks).

## Stage 3: training

Model 1 (whole-tank values): response surfaces fitted by least squares; no XGBoost part and no
hyperparameters. The power response surface is fitted in two steps: a straight line over time for the
power of each training run, and then a straight line over the wetted rod length through the start values
of the runs; the relative rise of the power with time is the mean over the runs. The maximum-temperature
response surface is fitted in one step over the 120 training rows. All fits use the CFD values divided by S.
- Power: power / S = (P_end + g·h)(1 + γ·t), with P_end = 1.1320 MW, g = 8.1309 MW/m, γ = 0.006694 1/s.
- T_max: (T_max - T0) / (t·S) = c_max · [1, h, t, h·t], c_max = [58.88, 11.51, -2.808, -2.399].
- T_mean: T0 + E / (ρ c_p V), with E the response-surface power integrated over time; nothing fitted.
- Tip share: from the power response surface, L = P_end / g.
- Hot spot r and z: a constant position (the hottest cell lies at the same rod tip in every CFD run).
- S = σ(T0) / σ(145 °C), σ = k (0.417 T + 67.81), k = 0.35.

Model 2 (slice, virtual sensor): XGBRegressor on level_pct, T0_C, t_s, r_norm, z_norm;
target (T_C - T0_C) / (t_s·S).
- n_estimators 400, max_depth 8, learning_rate 0.1, tree_method hist, objective reg:squarederror,
  random_state 7; all other settings at the XGBoost defaults.
- Settings chosen by hand, without a search.

Training time: Model 1 0.01 s, Model 2 0.6 s (Intel Xeon 2.3 GHz, 2 cores).

## Stage 4: evaluation

- Errors per test group (held out, X1, X2): largest error per output for Model 1; RMSE and worst point for Model 2.
- Leave one level out: the runs at one water level are left out of the training in turn.
- Relative L2 error: sqrt(sum (model - CFD)^2) / sqrt(sum CFD^2), temperatures as the rise above T0.

The largest errors per test group (D4.1, Section 6.3, Table 10) are written to `results.json`.
