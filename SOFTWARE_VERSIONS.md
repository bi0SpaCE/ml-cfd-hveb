# Software versions

bi0SpaCE T4.1, ML-CFD models of the high-voltage electrode boiler (HVEB), model package hveb_v1.0.0
(with the energy, CO2 and cost of a heating run). The versions below are the ones
used and tested for this model package (D4.1, Table 26); use them to reproduce the results.

## 1. CFD

| Software | Version |
|---|---|
| Simcenter STAR-CCM+ | 2310 (18.06.006-R8) |

A licence of STAR-CCM+ is needed to open the .sim case files on Zenodo. The full CFD model: contact
Aarhus University (available on request).

## 2. Training and the model package (recommended)

| Software | Version | Use |
|---|---|---|
| Python | 3.13 (3.13.18 used) | |
| NumPy | 2.5.3 | Arrays, Model 1 |
| pandas | 3.0.5 | Reading the CFD tables; energy, CO2 and cost of a run (`run_co2_cost.py`) |
| scikit-learn | 1.9.1 | Needed by the XGBoost interface (XGBRegressor) |
| XGBoost | 3.4.1 | Model 2; the model file is saved with 3.4.1 (3.4.2 gives the same predictions) |
| SciPy | 1.18.1 | Gridding of the slices |
| Matplotlib | 3.11.2 | Figures |
| tabulate | 0.10.0 | Tables of the README written by `train_models.py` |

Operating system: Linux (Ubuntu 24.04 used) or Windows. CPU only, no GPU needed.
Training time: Model 1 0.01 s, Model 2 0.6 s (Intel Xeon 2.3 GHz, 2 cores).

Install: `pip install -r requirements_training.txt`

```
numpy==2.5.3
pandas==3.0.5
scikit-learn==1.9.1
xgboost==3.4.1
scipy==1.18.1
matplotlib==3.11.2
tabulate==0.10.0
```

## 3. Service wrapper (not part of this repository)

The model package is served to the bi0SpaCE digital twin by the bi0SpaCE Python Service Wrapper, which will
be installed on the DTU server. Its source is kept at Aarhus University. Recommended versions, as in the
wrapper's `requirements.txt` and the tested service (November 2026):

| Software | Version | Use |
|---|---|---|
| Python | 3.13 (base image python:3.13-slim) | |
| NumPy | 2.5.3 | Models |
| pandas | 3.0.5 | Energy, CO2 and cost of a run |
| scikit-learn | 1.9.1 | Needed by the XGBoost interface |
| XGBoost | 3.4.1 | Model 2 |
| Matplotlib | 3.10.3 | PNG image of the slice |
| FastAPI | 0.165.0 | Web API of the wrapper |
| Uvicorn | 0.54.0 | Web server |
| pydantic | 2.14.4 | Request and response models |
| python-jose | 3.5.0 | Login tokens (JWT) |

No PyTorch is needed.


