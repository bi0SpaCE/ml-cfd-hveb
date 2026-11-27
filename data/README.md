# data

The CFD data are on Zenodo.

Download the CFD dataset from Zenodo (record "bi0SpaCE – HVEB CFD Dataset – v1.0 – simulation", DOI below)
and unpack it here as it is:

```
data/
├── Data_Training/   12 training runs (G01-G05, G07-G09, G11-G13, G15)
├── Data_Test/       held-out runs G06, G10, G14 and the runs outside the range X1, X2
└── C1_and_C2/       check runs
```

Each run has `case_<run>.csv` (run table) and `slice_raw_<run>.csv` (raw temperature on the plane x = 0).
The scripts find the files in any subfolder, so the folder names do not matter. The README of the
dataset describes every column.

Zenodo DOI of the CFD dataset: [Information needed: Zenodo DOI]

Nothing in this folder is uploaded to GitHub (see `.gitignore`).
