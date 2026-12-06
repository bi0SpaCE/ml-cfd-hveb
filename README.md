# ML-CFD models of a high-voltage electrode boiler (bi0SpaCE D4.1)

[![Code licence: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-2E6E65.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-2B3752.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24588664.svg)](https://doi.org/10.5281/zenodo.24588664)

Fast machine learning (ML) models of an immersed high-voltage electrode boiler, trained on electro-thermal
CFD simulations. For a given water level, start water temperature and time, the models return in milliseconds:

- the electrical power drawn by the boiler,
- the mean and maximum water temperature,
- the position of the hot spot and the share of heat released at the electrode tips,
- the water temperature on a vertical section of the vessel (40 × 40 points), which acts as a virtual sensor,
- the run time, heat, CO₂ and cost of a heating run to the trip temperature, for a given start time.

The same answers from the CFD model take about 2 h 15 min on 64 CPU cores.

This repository holds the code of the ML-CFD component of the bi0SpaCE project (Horizon Europe, Task 4.1),
delivered with deliverable **D4.1 ML models technology for bio-based process flows** (M24).
The trained model package (hveb_v1.0.0) is in this repository, in `model_package/hveb_v1.0.0/`.
The CFD dataset and the STAR-CCM+ .sim case files are on Zenodo:
**[doi.org/10.5281/zenodo.24588664](https://doi.org/10.5281/zenodo.24588664)**.

---

## Contents

1. [Requirements](#requirements)
2. [What the models are for](#what-the-models-are-for)
3. [Repository layout](#repository-layout)
4. [Quick start: the models alone](#quick-start-the-models-alone)
5. [Using the models in Python](#using-the-models-in-python)
6. [Heating run, CO2 and cost](#heating-run-co2-and-cost)
7. [Running the ML-CFD service](#running-the-ml-cfd-service)
8. [Inputs, outputs and valid range](#inputs-outputs-and-valid-range)
9. [How the models work](#how-the-models-work)
10. [Accuracy](#accuracy)
11. [Retraining with the CFD data](#retraining-with-the-cfd-data)
12. [Limits and correct use](#limits-and-correct-use)
13. [How to cite](#how-to-cite)
14. [Licence and third-party content](#licence-and-third-party-content)
15. [Acknowledgement](#acknowledgement)

---

## Requirements

Install these before you use the code. The versions are the ones that were tested.

| Software | Version | Needed for |
|---|---|---|
| Python | 3.13 (3.13.18 used); 3.14 also works. Python 3.15 is not supported yet. | Everything |
| pip and venv | Come with Python | Installing the packages in `requirements_training.txt` |
| OpenMP library (`brew install libomp`) | Any | macOS only, for XGBoost |
| Git | Any | Optional, to clone the repository |
| Docker Engine | Any recent | Only to run the ML-CFD service (Linux, or Windows with WSL) |
| Simcenter STAR-CCM+ (licence) | 2310 | Only to open or rerun the CFD case files on Zenodo |

A CPU is enough; no GPU is needed. The Python packages and their versions are listed in
[SOFTWARE_VERSIONS.md](SOFTWARE_VERSIONS.md) and installed with `pip install -r requirements_training.txt`.

## What the models are for

The models target the high-voltage electrode boiler of the GreenLab pilot (GLB) in bi0SpaCE: a power-to-heat unit
that heats water by passing electric current through it. Several quantities that matter in operation cannot be
measured while the boiler runs, for example the temperature at the electrode tips or the power a new setting
will draw. The models give these quantities fast enough to compare settings before they are applied.

- **Geometry and material data:** the full-scale boiler published by Wang et al. (2025), open literature.
- **Operating envelope:** Obtained from the GreenLab unit.
- **Use in bi0SpaCE:** the models run behind the bi0SpaCE Python Service Wrapper and are called by the
  Process Digital Twin (DT) of WP5 through two AAS operations, `predict_hveb` and `run_co2_cost`.

## Repository layout

```
.
├── README.md                   this file
├── SOFTWARE_VERSIONS.md        software versions of training and service
├── requirements_training.txt   Python packages for training and the model package
├── pipeline.txt                the pipeline as a diagram
├── .gitignore
├── data/                       empty in GitHub; unpack the CFD dataset from Zenodo here
├── cfd/                        the CFD step; .sim case files on Zenodo
├── gridding_splitting_training_evaluation/
│   ├── train_models.py         gridding, split, training and evaluation; writes a model package
│   ├── answer_numbers.py       extra evaluation
│   └── runs_split.csv          which run is used for training, testing or checks
└── model_package/
    ├── README.md               file list and checksums
    ├── hveb_v1.0.0/            model package hveb_v1.0.0 (run_co2_cost added 2026-11-25)
    │   ├── features.json       inputs, units and valid ranges; fixed parameters; coefficients; slice grid
    │   ├── models/             model2.json (XGBoost slice model) and the Model 1 marker files
    │   ├── predict_example.py  example, timing and reference check
    │   ├── test_cases.csv      five reference cases with the expected outputs
    │   ├── results.json        test results of the delivered models
    │   ├── run_co2_cost.py     heating run to the trip temperature: run time, heat, CO₂, cost
    │   ├── grid_data_example/  DK1 grid data, 11–17 November 2026 (Energi Data Service)
    │   ├── test_runs.csv       54 reference runs of the example with the expected values
    │   └── train_models.py     training script as used for this package
    └── hveb_service_code/      HVEB operation logic for the bi0SpaCE Python Service Wrapper
        ├── hveb_predict.py     input check, Model 1 and Model 2 prediction
        ├── plot_slice.py       PNG image of the slice as base64 text (nothing written to disk)
        ├── co2_cost.py         operation run_co2_cost
        ├── operation_logic.py  chooses and runs the operation
        └── aas.json, fa3st-service.json   AAS operation definitions and FA³ST configuration
```

The bi0SpaCE Python Service Wrapper and its Docker image `ml-cfd-hveb` (tags 1.0.0, 1.0, latest; file `ml-cfd-hveb-1.0.0.tar`) are not part
of this repository.
The CFD data are not in this repository; they are on Zenodo (see [Retraining](#retraining-with-the-cfd-data)).

## Quick start: the models alone

The models run on a CPU and need no GPU. Python 3.13 and the versions below were used for training.

```bash
# Linux or WSL
python3 -m venv hveb-env
source hveb-env/bin/activate
# Windows PowerShell
python -m venv hveb-env
hveb-env\Scripts\Activate.ps1

# macOS only: XGBoost needs OpenMP
brew install libomp

# all systems
pip install -r requirements_training.txt   # numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1, matplotlib 3.11.2, tabulate 0.10.0
cd model_package/hveb_v1.0.0
python predict_example.py
```

`predict_example.py` predicts one operating point and one slice, prints the time per prediction and checks the five
reference cases of `test_cases.csv`. The last line must report `OK`.

## Using the models in Python

`hveb_predict.py` and `plot_slice.py` read `features.json` and `models/` from their own folder. Copy them next to the
model package first (as in the service), then run Python in that folder:

```bash
cp model_package/hveb_service_code/hveb_predict.py model_package/hveb_service_code/plot_slice.py model_package/hveb_v1.0.0/
cd model_package/hveb_v1.0.0
```

```python
from hveb_predict import predict, predict_model1, predict_slice

res = predict(level_pct=60, T0_C=150, t_s=1.0)
res["power_MW_A"], res["T_mean_C"], res["T_max_C"], res["tip_share_pct"]
res["hot_spot_r_m"], res["hot_spot_z_m"], res["slice_mean_T_C"]
res["slice_T_C"]          # 40 x 40 list, None above the water surface

from plot_slice import slice_png_base64
png = slice_png_base64(res["slice_T_C"], 60, 150, 1.0)   # PNG as base64 text
```

The models are loaded once, when the module is first imported. A missing, non-numeric, infinite or out-of-range
input raises `ValueError` with a message that names the input and its valid range.
The XGBoost file holds no feature names: code that calls Model 2 directly must keep the input order
`[level_pct, T0_C, t_s, r_norm, z_norm]`.

## Heating run, CO2 and cost

`run_co2_cost.py` follows one heating run from its start until the mean water temperature reaches the boiler's trip
temperature. It uses the power and mean temperature of Model 1 and the grid data at the time of the run.

```bash
cd model_package/hveb_v1.0.0
python run_co2_cost.py                 # example grid data of the package; last line must report OK
python run_co2_cost.py <grid folder>   # other files of Energi Data Service
```

The result is a record of the run: start and end time, run time, heat (kWh), CO₂ (kg) and cost (EUR).
The cost is the day-ahead price plus the grid tariffs and the electricity tax, without VAT.
The example grid data cover DK1 from 11 to 17 November 2026; a start time outside the data is refused.

## Running the ML-CFD service

The service is the bi0SpaCE Python Service Wrapper with the HVEB operation logic and the model package. It is
delivered as a Docker image (`ml-cfd-hveb:1.0.0`), not through this repository, and runs on a Linux server, or
on Windows with WSL, with Docker Engine. `DEPLOY.txt` and `README.md` of the Docker package describe each step.

1. Fill in the placeholders in `config/service-wrapper.json` of the Docker package (users, passwords, token secret).
   Never commit the filled-in file.
2. Load, check and start the image:

   ```bash
   bash start.sh                    # loads ml-cfd-hveb-1.0.0.tar, checks the config, starts the wrapper
   docker logs hveb-wrapper         # last line: Uvicorn running on http://0.0.0.0:8000
   ```

3. Check the service with the test client:

   ```bash
   python3 client/save_hveb_slice.py --url http://localhost:8000 --user YOUR_USER --password YOUR_PASSWORD \
       --level 60 --T0 150 --t 1.0 --out check.png --no-open
   # expected: power_MW_A 6.5650  T_max_C 213.0017  T_mean_C 150.7631  slice_mean_T_C 150.7103

   python3 client/save_hveb_slice.py --url http://localhost:8000 --user YOUR_USER --password YOUR_PASSWORD \
       --level 100 --T0 145 --start "2026-11-17 08:00"
   # expected: duration_s 37.616  heat_kWh 117.581  co2_kg 20.812  cost_EUR 33.628
   ```

The service follows the asynchronous pattern of the wrapper: `invoke` returns `202` and a handle, `status` reports
progress (10, 30, 90 and 100%), and the result holds the outputs, including the slice image as base64 text.
Requests need a JWT bearer token. Results are kept for one hour; no file is written on the server.

| Error | Meaning |
|---|---|
| `bind source path does not exist` | `config/service-wrapper.json` is missing |
| `port is already allocated` | port 8000 is in use; free it or change the port |
| `Login failed (401)` | wrong user name or password |
| `Connection refused` | the wrapper is not running |

## Inputs, outputs and valid range

| Name | Unit | Range or meaning |
|---|---|---|
| `level_pct` | % | 20–100, water level as a share of the full wetted rod length of 1.09 m |
| `T0_C` | °C | 130–165, uniform start water temperature |
| `t_s` | s | 0–2, time after the start of heating |
| `start_dk` (run_co2_cost) | – | start time of the run, Danish time, inside the grid data |
| `power_MW_A` | MW | electrical power drawn |
| `T_mean_C` | °C | volume-averaged water temperature |
| `T_max_C` | °C | maximum water temperature |
| `tip_share_pct` | % | share of heat released in the 0.10 m above the rod tips |
| `hot_spot_r_m`, `hot_spot_z_m` | m | position of the hottest cell (the same rod tip in every run) |
| `slice_T_C` | °C | 40 × 40 temperatures on the section between phases B and C; empty above the water |
| `slice_mean_T_C` | °C | mean of the wet slice points |

Fixed in all predictions: 10.5 kV and 50 Hz supply, Wang et al. (2025) geometry, conductivity
σ = k (0.417 T + 67.81) µS/cm with k = 0.35, no water flow, no boiling.

## How the models work

Both models take the three operating inputs. The start temperature enters through the conductivity factor
S = σ(T₀) / σ(145 °C), and the water level through the wetted rod length h = round(1.09 × level_pct / 100, 2) m.

- **Model 1 (response surfaces).** Power: P = S (P_end + g h)(1 + γ t). Mean temperature: energy balance with this
  power. Maximum temperature: T₀ + S t (c_max · [1, h, t, h t]). Tip share: 100 (min(h, 0.10) + L) / (h + L) with
  L = P_end / g. The coefficients are fitted to the CFD runs by least squares and stored in `features.json`.
- **Model 2 (XGBoost).** A gradient-boosted tree model on `[level_pct, T0_C, t_s, r_norm, z_norm]` returns the local
  heating rate divided by S. The temperature is T = T₀ + S t y at each wet point of the 40 × 40 grid.

Model 1 answers in about 0.003 ms and Model 2 gives a full section in about 2.7 ms on one CPU core.

## Accuracy

The CFD model was validated against the full-scale results of Wang et al. (2025): the peak electric field on four
sections differs by at most 5.4%, and the volume-averaged temperature after 2 s by 0.5 °C.
The ML models were tested on CFD runs that were not used in training. The data are split by run, never by time step.

Relative L₂ error over all sample times (0.2–2.0 s), in %:

| Output | Held-out runs (G06, G10, G14) | X1, 10% level (outside) | X2, 175 °C (outside) |
|---|---:|---:|---:|
| Power | 0.008 | 0.66 | 0.002 |
| Mean temperature rise | 0.14 | 0.79 | 0.14 |
| Maximum temperature rise | 1.2 | 3.1 | 0.29 |
| Slice temperature rise (Model 2) | 0.05 | 6.7 | 0.08 |

The project KPI limits are 10% inside the operating envelope and 15% outside it. Full results are in
`model_package/hveb_v1.0.0/results.json` and in D4.1, Section 6 and Appendix D.

## Retraining with the CFD data

1. Download the CFD dataset from Zenodo and unpack it into `data/`.
   It holds one case table (`case_<run>.csv`) and one raw slice (`slice_raw_<run>.csv`) per run, in the folders
   `Data_Training/`, `Data_Test/` and `C1_and_C2/`.
2. Train and write a new model package:

   ```bash
   cd gridding_splitting_training_evaluation
   python train_models.py ../data ../outputs/package
   ```

   Training runs: G01–G05, G07–G09, G11–G13, G15. Held out: G06, G10, G14. Outside the envelope: X1, X2.
   Model 2 settings: `n_estimators=400, max_depth=8, learning_rate=0.1`, `tree_method="hist"`, seed 7.
3. Compare `../outputs/package/results.json` with `../model_package/hveb_v1.0.0/results.json`.
4. To update the service: copy `features.json` and `models/` into `ml_model/hveb` of the wrapper, replace `hveb_test_cases.csv`,
   build a new Docker image with a new tag, and check it with the test client.
   If inputs or outputs change, update the AAS operation and the FA³ST mapping (`model_package/hveb_service_code/aas.json`,
   `fa3st-service.json`) at the same time.

## Limits and correct use

- No water flow and no boiling are modelled. Temperatures above the boiling point at the rod tips are not real water
  temperatures; use them to compare settings, not as absolute values.
- The maximum temperature depends on the CFD mesh at the rod tips. Power and mean temperature do not.
- `run_co2_cost` uses Model 1 well beyond the 2 s of the CFD runs. Run times have not been checked against CFD runs
  to the trip temperature or against plant data.
- Water levels below 20% and start temperatures outside 130–165 °C need new CFD runs.

## How to cite

Please cite the dataset and the deliverable:

> bi0SpaCE (2026). *Electro-thermal simulations of a high-voltage electrode boiler at varying water levels and
> start temperatures: dataset and STAR-CCM+ case files (bi0SpaCE D4.1)* (Version 1.0) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.24588664

> bi0SpaCE (2026). *D4.1 ML models technology for bio-based process flows.* Horizon Europe project 101182453.

The geometry and the conductivity law come from:

> Wang, M.; Wang, J.; Zhang, Y.; Li, L.; Zhou, W.; Lei, Z. The Influence of Electrode Shape on the Electric and
> Temperature Fields in an Immersed High-Voltage Electrode Boiler. *Energies* 2025, 18, 825.
> https://doi.org/10.3390/en18040825

## Licence and third-party content

- **Code:** Apache License 2.0, see [LICENSE](LICENSE).
- **Model files (`model_package/hveb_v1.0.0/`) and CFD data on Zenodo:** CC BY 4.0.
- **Geometry and conductivity law:** Wang et al. (2025), published under CC BY 4.0.
- **Grid data in `grid_data_example/`:** Energi Data Service datasets DayAheadPrices, CO2Emis, CO2EmisProg and
  DatahubPricelist, CC BY 4.0. Source: Energinet (www.energidataservice.dk).
- **bi0SpaCE Python Service Wrapper:** distributed under its own licence.
  This repository holds only the HVEB operation logic that runs inside it (`model_package/hveb_service_code/`).
- **FA³ST Service:** [FraunhoferIOSB/FAAAST-Service](https://github.com/FraunhoferIOSB/FAAAST-Service).

## Acknowledgement

This research was funded by the European Union’s Horizon Europe research and innovation programme under Grant Agreement No. 101182453 (bi0SpaCE - Industry 4.0 Enhanced Digital Product Passports and Circular Economy Dataspaces for Sustainable Bio-Based Industries). Views and opinions expressed are, however, those of the authors only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.

We also gratefully acknowledge the contributions of Signe Wisler Markussen and Onur Arda Akkus, MSc students at the Department of Mechanical and Production Engineering, Aarhus University.


