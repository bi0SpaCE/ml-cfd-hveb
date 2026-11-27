# Model package

Model package hveb_v1.0.0, in `hveb_v1.0.0/`.

The model package is the output of `train_models.py` (`../gridding_splitting_training_evaluation/`). This folder is
the delivered model package of D4.1.

## Content

| File | What it is |
|---|---|
| `features.json` | inputs, units, valid ranges, fixed parameters, geometry, Model 1 coefficients (`response_surfaces`), Model 2 grid and XGBoost settings |
| `models/model2.json` | Model 2: XGBoost model of the slice temperature (40 x 40 grid) |
| `models/model1_*.json` | Model 1: small marker and constant files (hot-spot position, tip-share rule); the Model 1 formulas themselves are in `features.json` |
| `predict_example.py` | how to use the models: input check, Model 1 and Model 2 prediction, timing, check against `test_cases.csv` |
| `test_cases.csv` | five reference cases with the expected outputs |
| `results.json` | errors against the CFD, written by `train_models.py` |
| `run_co2_cost.py` | energy, CO2 and cost of a heating run with Model 1 (added 25 Nov 2026) |
| `grid_data_example/` | grid data of Energi Data Service, DK1, 11 to 17 Nov 2026 |
| `test_runs.csv` | 54 reference runs of `run_co2_cost.py` |
| `train_models.py` | copy of the training script as used for this version |
| `README.md` | description of the models for users: inputs, outputs, files, accuracy, limits |

The maintained training and evaluation scripts are in `../gridding_splitting_training_evaluation/`.

## How to use

```
cd hveb_v1.0.0
pip install -r ../../requirements_training.txt      # versions: ../SOFTWARE_VERSIONS.md
python predict_example.py
```

The service wrapper uses the same model files in `ml_model/hveb/`. It is not shared on GitHub; it will be
installed on the DTU server.

## Service code (`hveb_service_code/`)

Next to the package, `hveb_service_code/` holds the AU code that runs these models in the bi0SpaCE
service wrapper: `hveb_predict.py`, `plot_slice.py`, `co2_cost.py`, `operation_logic.py` and the AAS/FA³ST
configuration of the operations `predict_hveb` and `run_co2_cost`. It is not part of the model package. See its README.

## Checksums (SHA-256)

To check that a copy (for example in the service wrapper) is identical to this one: `sha256sum <file>`.

```
dbf9f90c775eea7ef82795b7a1a2ff66a0e2fe05f24221cf0ef9f2d8f64c1bdb  README.md
8506716379b026f61603ef451f06564839a70a5916265f1a21f857ff35c5aeb0  features.json
0740e57927377fba339640c1bf6e1564de526c229f824fdf2a6479df99bb90d4  grid_data_example/CO2Emis.csv
78bb24862067a1908527559e7d05faa33b560527bbb4afacef190078654c6f0e  grid_data_example/CO2EmisProg.csv
3c43a754557a937c4578a272c4f45542a31f53ee5680d7d2bd43b239feda69e7  grid_data_example/DatahubPricelist.csv
2a965030fb3d73e4be44ef12036ff5f799a6abee2abfa3ae3747eb4c8e437c82  grid_data_example/DayAheadPrices.csv
0c29d31631153d2388f82ef6c8eae5fa8cf5445c1396e3c351b8385ddaf4865f  models/model1_T_max_C.json
4e287cfadde924bb4178f80ffbe74b079387ebd279130839f1f2c91f2238cb1e  models/model1_T_mean_C.json
c6fce2d3a604d9371abf24718af4900ff03017aa8216c59b648dd7f297ff857a  models/model1_power_MW_A.json
170ddab3ec70ca1b8e767a13ae00fcdf19f60888f4e4c35d45658f7f3d476a71  models/model1_r_hot_m.json
c6ca510517e300491be1fc9ec5b2b5ca0b41ee8c3d85fd14d612329973906fdf  models/model1_tip_share_pct.json
e8f0fdaf286fef332490f5a3b15d31a1b26339b796040c7145f2ea18a7e10077  models/model1_z_hot_m.json
df0e76889481ecb258dad6b76088a4d4c8b5cef85c14293b1681ffe497b382b0  models/model2.json
213363d012db33a1c1c499445ccd181471aa41e2a81fd3e822aeac3c94526a32  predict_example.py
57d7a7dd064744760fa35561e4554d19e47f357069d0a98bc54be34388f7dbe3  results.json
dade8f54d5b894a6925c9a4e005fc753ddaba81290f3941eab14dfa1643d52f8  run_co2_cost.py
18fff2e826de540c14b82e454b1305e279c09e2d1464c78f6601fddeb1d4151c  test_cases.csv
7c2efe863097a783fb39903a439a949ee177945d76db7ebe5d23103276b5c156  test_runs.csv
0ab5006eb65f68fd0c114dfdd0ec4f92199528f4f36e6d1150e3db82af6a4d93  train_models.py
```
