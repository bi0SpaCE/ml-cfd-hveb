# Model package hveb_v1.0.0 – HVEB ML models

Fast surrogate models of a high-voltage electrode boiler (HVEB), trained on CFD results. Given the water
level, the start water temperature and the time, they return the electrical power, the mean and maximum
water temperature, the hot-spot position, the tip share, and the water temperature on a vertical plane,
in milliseconds instead of hours of CFD. Model package hveb_v1.0.0 (this folder), made in Task T4.1 of the
bi0SpaCE project (deliverable D4.1). Added on 25 November 2026: the energy, CO2 and cost of a whole
heating run, with grid data of Energi Data Service (see below). The models themselves are unchanged.

- Project: bi0SpaCE, Horizon Europe
- Funding: Funded by the European Union under Grant Agreement No. 101182453 (bi0SpaCE).
- Licence: CC BY 4.0
- Made by: Aarhus University, Department of Mechanical and Production Engineering
- Authors: [Information needed: names and ORCID iDs]
- Contact: Aarhus University, [Information needed: e-mail]
- How to cite: bi0SpaCE deliverable D4.1 and this repository, release v1.0.0, https://github.com/bi0SpaCE/ml-cfd-hveb
- Training data: bi0SpaCE – HVEB CFD Dataset – v1.0 – simulation, Zenodo [Information needed: DOI]

## The two models

Both models take the same three inputs and are independent of each other.

| Input | Unit | Valid range |
|---|---|---|
| level_pct: water level, share of the 1.09 m full wetted rod length | % | 20 to 100 |
| T0_C: start water temperature | degC | 130 to 165 |
| t_s: time since the start of heating | s | 0 to 2 |

Fixed in all models: supply 10.5 kV, 50 Hz; conductivity law sigma = k (0.417 T + 67.81) uS/cm with
k = 0.35; the boiler geometry of Wang et al. (2025); no flow and no boiling.

**Model 1 – whole-tank values.** Response surfaces fitted by ordinary least squares to the 12 training runs.
There is no learned (machine-learning) part. The numbers are in `features.json`, section `response_surfaces`.

| Output | Unit | How it is computed |
|---|---|---|
| power_MW_A | MW | Electrical power (Joule heating in the water). Response surface: S (P_end + g h)(1 + gamma t) |
| T_max_C | degC | Response surface: T0 + S t (c_max · [1, h, t, h t]) |
| T_mean_C | degC | Energy balance with the response-surface power (nothing fitted) |
| tip_share_pct | % | Share of the power released below z = -1.20 m, from the power response surface |
| r_hot_m, z_hot_m | m | Position of the hottest cell: a constant (the hottest cell lies at the same rod tip in every CFD run) |

Here h is the wetted rod length, h = round(1.09 x level_pct / 100, 2) m, and S is the conductivity factor
S = sigma(T0) / sigma(145 degC), which removes the effect of the start temperature.

**Model 2 – temperature on a vertical plane (virtual sensor).** One XGBoost regression model
(400 trees, depth 8, learning rate 0.1, seed 7) in `models/model2.json`.

- Inputs: level_pct, T0_C, t_s and the normalised position on the plane, r_norm and z_norm (0 to 1).
- Output: the water temperature T_C on a 40 x 40 grid on the plane between phases B and C:
  r from 0.25 to 0.90 m (columns, inner to outer), z from -1.60 m to -0.21 m (rows, bottom to top).
  Grid points above the water surface have no value.
- The model predicts y = (T_C - T0_C) / (t_s S); the temperature is T_C = T0_C + t_s S y.

## Files

| File | What it is |
|---|---|
| `features.json` | Everything needed to use the models: inputs, units, valid ranges, fixed parameters, geometry, the Model 1 coefficients and formulas, the Model 2 grid and XGBoost settings |
| `models/model2.json` | Model 2, XGBoost native JSON format |
| `models/model1_*.json` | Small files naming how each Model 1 output is computed; the hot-spot files hold its constant position |
| `predict_example.py` | Example: loads the models, predicts one point and one full slice, times them, and checks `test_cases.csv` |
| `test_cases.csv` | Five reference inputs with the expected outputs, to check that a copy of the models works |
| `results.json` | Errors against the CFD, training rows and times, and software versions, written by the training script |
| `run_co2_cost.py` | A heating run to the trip temperature with model 1, and its energy, CO2 and cost; runs proposed for a heat amount (added 25 Nov 2026) |
| `grid_data_example/` | Grid data of Energi Data Service, price area DK1, 11 to 17 November 2026: day-ahead price, CO2 intensity (measured and forecast), grid tariffs |
| `test_runs.csv` | 54 reference runs of `run_co2_cost.py` with the expected values |
| `train_models.py` | Training script: grids the CFD slices, trains both models, evaluates them, writes this package |

`train_models.py` is the script as used for model package hveb_v1.0.0. The maintained version, with the
extra evaluation script `answer_numbers.py`, is in `../../gridding_splitting_training_evaluation/`.

## How to use

Python 3.13 with numpy, pandas, scikit-learn and xgboost (versions used: numpy 2.5.3, pandas 3.0.5,
scikit-learn 1.9.1, xgboost 3.4.1):

```
pip install numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 xgboost==3.4.1
python predict_example.py
```

The script prints one prediction (level 60 %, T0 150 degC, t 1.0 s), the time per prediction, and
"OK" when all five reference cases in `test_cases.csv` are reproduced. It warns about inputs outside the
valid range. Its functions `predict_model1` and `predict_slice` can be copied into other code.

To retrain the models from the CFD dataset:

```
python train_models.py <folder with the CFD dataset> <output folder>
```

Check the results in `results.json` of the output folder against the results in D4.1, Section 6.3.

## Accuracy against the CFD

Largest error over all runs and saved times in each test group (from the training and evaluation scripts):

| Output | Held-out runs G06, G10, G14 | X1 (10 %, below range) | X2 (175 degC, above range) |
|---|---|---|---|
| Power (%) | 0.019 | 0.667 | 0.004 |
| T_mean (degC) | 0.002 | 0.008 | 0.002 |
| T_max (degC) | 2.007 | 3.328 | 0.502 |
| Hot spot (mm) | 0.196 | 0.191 | 0.131 |
| Tip share (% points) | 1.019 | 0.829 | 0.316 |
| Slice T, RMSE (degC) | 0.0005 | 0.0374 | 0.0009 |
| Slice T, worst point (degC) | 0.006 | 0.295 | 0.010 |

The held-out runs test the start temperature; the water level is tested by leave-one-level-out
cross-validation. X1 and X2 are single runs outside the valid range.

Speed: about 0.003 ms per Model 1 prediction and about 2.7 ms per full slice of Model 2 on a laptop
(AMD Ryzen AI 7 350, one thread).

## Energy, CO2 and cost of a heating run (added 25 November 2026)

`run_co2_cost.py` uses Model 1 for a whole heating run and adds electricity grid data. A run starts at a
water level and a start temperature and stops when the mean water temperature reaches the trip temperature
of 179 degC. The water does not move and no heat leaves it, as in the CFD runs.

| Function | Returns |
|---|---|
| `run_to_trip(level_pct, T0_C)` | Run time, heat, power at the start and at the end |
| `run_state(level_pct, T0_C, t_s)` | Power, mean temperature and energy at a time of the run |
| `record_run(level_pct, T0_C, start_dk, grid)` | Start and end time (Danish time), run time, heat, and the CO2 and cost of the electricity |
| `propose_runs(heat_MWh, window_start_dk, window_end_dk, T0_C, grid, objective)` | The runs that give a heat amount in a time window with the lowest cost or the lowest CO2 |

Cost = day-ahead price + grid tariffs (Energinet, and Konstant Net at 10 to 20 kV) + electricity tax,
without VAT. Grid data: `grid_data_example/` (DK1, 11 to 17 November 2026); other periods need the same
four files from Energi Data Service (https://www.energidataservice.dk).

```
python run_co2_cost.py             # example and check against test_runs.csv (prints OK)
python run_co2_cost.py <folder>    # your own Energi Data Service files
```

Example: level 100 %, T0 145 degC, start 17 November 2026 08:00: run time 37.6 s, heat 117.6 kWh,
CO2 20.8 kg, cost 33.63 EUR.

Model 1 is fitted to the first 2 s of the CFD runs. A run to the trip temperature lasts longer, so these
results use Model 1 outside its tested range.

## Reference files

Two files hold expected values, so that any copy of the models can be checked. They are not training data.

**`test_cases.csv`** – five operating points with the expected outputs of both models. `predict_example.py`
compares its predictions with this file and prints "OK" when they agree.

| Columns | Unit | Content |
|---|---|---|
| level_pct, T0_C, t_s | %, degC, s | Inputs: water level, start temperature, time |
| power_MW_A | MW | Electrical power (Model 1) |
| T_mean_C, T_max_C | degC | Mean and maximum water temperature (Model 1) |
| r_hot_m, z_hot_m | m | Position of the hot spot (Model 1) |
| tip_share_pct | % | Share of the power released near the rod tips (Model 1) |
| slice_mean_T_C | degC | Mean temperature of the 40 x 40 slice (Model 2) |

The service wrapper uses the same file under the name `hveb_test_cases.csv`.

**`test_runs.csv`** – 54 heating runs of the example of `run_co2_cost.py`: 2 MWh of heat on 17 November 2026,
water level 93.2 % and start temperature 145 degC, with 18 runs for each of three proposals ("at once",
lowest cost, lowest CO2). `run_co2_cost.py` compares its results with this file and prints "OK" when they agree.

| Columns | Unit | Content |
|---|---|---|
| start_dk, end_dk | – | Start and end of the run, Danish time |
| level_pct, T0_C, T_trip_C | %, degC, degC | Water level, start temperature, trip temperature (179 degC) |
| duration_s, heat_kWh | s, kWh | Run time and heat put into the water |
| power_start_MW, power_end_MW | MW | Power at the start and at the end of the run |
| spot_EUR_MWh, co2_g_kWh | EUR/MWh, g/kWh | Day-ahead price and CO2 intensity at the start |
| cost_EUR, co2_kg | EUR, kg | Cost and CO2 of the electricity of the run |
| proposal | – | Which proposal the run belongs to: "at once", "cost" or "co2" |

## Limits

- Valid only inside the trained range above. Far outside it the models do not extrapolate reliably.
- Another voltage, frequency, conductivity law or geometry needs new CFD runs and retraining.
- T_max depends on the mesh at the rod tips, and boiling is not modelled. The models reproduce the CFD;
  use T_max to compare settings, not as an absolute water temperature.
- Few runs: five levels in 20-point steps and three start temperatures.

## Data used for training

12 of the 19 CFD runs train the models (G01-G05, G07-G09, G11-G13, G15; all 10 saved times):
Model 1 on 120 rows, Model 2 on 130 800 rows. G06, G10, G14, X1 and X2 are test runs; C1 checks Model 2;
C2 is not used. See the README of the CFD dataset for details.

## Related data and documents

- Training data: bi0SpaCE – HVEB CFD Dataset – v1.0 – simulation, Zenodo [DOI]
- STAR-CCM+ .sim case files: Zenodo [DOI]
- CFD model: AU; available on request (the software needs a commercial licence)
- Code: this repository (`gridding_splitting_training_evaluation/`, `model_package/hveb_service_code/`).
  The service wrapper that serves these models to the bi0SpaCE digital twin is not shared on GitHub;
  it will be installed on the DTU server.
- Report: bi0SpaCE deliverable D4.1, "ML models technology for bio-based process flows"
- Reference: Wang, M.; Wang, J.; Zhang, Y.; Li, L.; Zhou, W.; Lei, Z. The Influence of Electrode Shape on the Electric and Temperature Fields in an Immersed High-Voltage Electrode Boiler. Energies 2025, 18, 825. https://doi.org/10.3390/en18040825

## Open items before upload (remove this section when filled)

- [ ] Authors with ORCID iDs, contact e-mail, Zenodo DOIs (CFD dataset, .sim case files), repository URL
- [ ] Check that the terms of Energi Data Service (Energinet) allow sharing the files in `grid_data_example/`, and cite them
