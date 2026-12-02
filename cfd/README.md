# CFD

This step makes the CFD runs of the high-voltage electrode boiler and exports, for each run, the run table
(power, mean and maximum temperature, hot spot, tip share at each saved time) and the temperature on the
plane x = 0. These exports form the CFD dataset on Zenodo, which is the input of the next step
(`../gridding_splitting_training_evaluation/`).

Software: Simcenter STAR-CCM+ 2310 (18.06.006-R8). A licence is needed.

- CFD .sim case files: on Zenodo (bi0SpaCE – HVEB CFD .sim case files – v1.0 – simulation,
  [Information needed: DOI]). It holds case G01 of the dataset and a second case file of the same model.
  All inputs of the simulation (geometry, mesh, physics models, material properties, boundary conditions
  and solver settings) are stored in the `.sim` files.
- CFD model: the two `.sim` files on Zenodo hold the full model. For further runs or changes (other geometries,
  voltages, conductivity laws or longer times), contact the authors (see the main README).
- Full description: deliverable D4.1, Section 4 and Appendix A.

## CFD settings (all dataset runs)

| Setting | Value |
|---|---|
| Physics models | Constant Density; Electrodynamic Potential; Electromagnetism; Gradients; Implicit Unsteady; Ohmic Heating; Segregated Solid Energy; Solid; Solution Interpolation; Three Dimensional. Heat conduction only: no water flow, no boiling |
| Time | Implicit unsteady; time step 1 ms; 2 s per run; results saved every 0.2 s (10 times per run) |
| Cycle averaging | Power and Joule heat averaged over the last 20 time steps (one 50 Hz cycle) before each saved time |
| Electrical boundary conditions | Phase potentials (A, B, C; 10.5 kV, 50 Hz) on the wetted rod surfaces; 0 V on the steel inner cylinder and the bottom; PTFE centre cylinder and free surface (below the nitrogen cushion) electrically insulating |
| Thermal boundary conditions | All boundaries adiabatic |
| Initial condition | Uniform water temperature T0; no initial potential field |
| Electrical conductivity | sigma = k (0.417 T + 67.81) uS/cm (T in degC), law of Wang et al. (2025) for water dosed with Na3PO4. k = 0.35 makes the boiler draw the rated 10 MW of the GreenLab unit at full level, 10.5 kV and 145 degC (a trial run with k = 1 gave 28.56 MW). Check runs: C1 200 uS/cm, C2 44.9 uS/cm, both constant |
| Water properties | Constant: density 965.6 kg/m3, specific heat 4203.9 J/(kg K) |
| Mesh | Trimmed cells refined at the electrode surfaces; 1.97 million cells at full level |
| Run time | About 2 h 15 min per run on 64 CPU cores (computing cluster) |

## Coordinates

- Vessel bottom at z = -1.60 m, rod tips at z = -1.30 m, free surface at z = -1.30 m + h
  (z = -0.21 m at full level); centre cylinder at r = 0.25 m, inner cylinder at r = 0.90 m.
- The exported slice is the vertical plane x = 0 through the boiler axis; on it, y > 0 lies between
  phases B and C, with r = y.

## Validation

The model is validated in D4.1, Section 4, against Wang et al. (2025):

- full-scale benchmark (10 kV, 50 Hz, constant 200 uS/cm, water at 90 degC; repeated as run C1 of the
  dataset): the peak electric field on four cross-sections differs by at most 5.4 %;
- 1:6 laboratory rig: heating rate at thermocouple TC1 within +17.3 % of the measured average;
- mesh study with four meshes from 1.22 to 10.55 million cells, and an energy check of every run.

Output: the CFD dataset on Zenodo (19 runs, 38 CSV files, about 39 MB; see `../data/README.md`).
