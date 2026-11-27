# hveb_service_code: the HVEB code of the ML-CFD service

The code that runs the HVEB model package inside the bi0SpaCE Python Service Wrapper and connects it to
the digital twin. Written at Aarhus University for Task T4.1.

The service wrapper itself (web API, login, Docker set-up) is the bi0SpaCE template and is not part of
this repository. The complete wrapper will be installed on the DTU server as a Docker image (ml-cfd-hveb:1.0.0);
its full source is kept at Aarhus University.

| File | Place in the wrapper | What it does |
|---|---|---|
| `hveb_predict.py` | `ml_model/hveb/` | Loads the model package, checks the inputs against the valid range, runs Model 1 and Model 2, and returns all outputs as plain numbers and lists |
| `plot_slice.py` | `ml_model/hveb/` | Draws the 40 x 40 temperature slice as a PNG in memory and returns it as base64 text; nothing is written to disk |
| `co2_cost.py` | `ml_model/hveb/` | Energy, CO2 and cost of one heating run: checks the inputs and the start time, calls `run_co2_cost.py` of the model package with its bundled grid data (added 25 Nov 2026) |
| `operation_logic.py` | `src/` | The code the wrapper calls for each request: chooses the operation (`predict_hveb` or `run_co2_cost`), checks the request, calls `hveb_predict.py` and `plot_slice.py` or `co2_cost.py`, reports progress, returns the result |
| `aas.json` | `config/` | The AAS submodel with two operations: `predict_hveb` (3 inputs, 7 numeric outputs) and `run_co2_cost` (inputs level_pct, T0_C, start_dk; 11 outputs) |
| `fa3st-service.json` | `config/` | How FA³ST Service calls the wrapper for both operations: request template and where each output is read in the result. The login token is a placeholder |

`hveb_predict.py`, `plot_slice.py` and `co2_cost.py` read the model package from the same folder: put them
next to the files of `../hveb_v1.0.0/` (in the wrapper: `ml_model/hveb/`). `co2_cost.py` also
needs `run_co2_cost.py`, `predict_example.py` and `grid_data_example/` of the package, and pandas.

## Inputs and outputs of the service

Request body: `{"level_pct": 60, "T0_C": 150, "t_s": 1.0}` (valid range: level 20-100 %, T0 130-165 degC,
t 0-2 s; other inputs are refused).

Result (`outputArguments[0]`): power_MW_A, T_mean_C, T_max_C, tip_share_pct, hot_spot_r_m, hot_spot_z_m,
slice_mean_T_C, slice_T_C (40 x 40, null above the water surface) and slice_png_base64 (the slice as a
PNG). The PNG is saved on the user's computer by the client script; the server keeps results in memory
only, for 1 hour.

Second operation, `run_co2_cost`: request body
`{"operation": "run_co2_cost", "level_pct": 100, "T0_C": 145, "start_dk": "2026-11-17 08:00"}`
(start time in Danish time, inside the grid data: 11 to 17 November 2026). Result: start_dk, end_dk,
T_trip_C, duration_s, heat_kWh, power_start_MW, power_end_MW, spot_EUR_MWh, co2_g_kWh, cost_EUR, co2_kg.
Without the field "operation", a request is `predict_hveb`.

## Updating to a new model package

Replace `features.json` and `models/` in the wrapper's `ml_model/hveb/` with the new package, run its
`test_cases.csv` through the service, and rebuild the Docker image. `hveb_predict.py` needs a change only
if the package format changes (the keys of `features.json`).
