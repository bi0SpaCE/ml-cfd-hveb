"""Energy, CO2 and cost of one heating run, for the service wrapper.

A run starts at a water level and a start temperature and stops when the mean water temperature reaches
the trip temperature (179 degC). The calculation is run_co2_cost.py of the model package, used unchanged.

Grid data: grid_data_example/ (Energi Data Service, price area DK1, 11 to 17 November 2026). Only runs
inside that week can be calculated. Model 1 is fitted to the first 2 s of the CFD runs; a run to the trip
temperature lasts longer, so model 1 is used outside its tested range (see the model package README).

    from ml_model.hveb.co2_cost import run_co2_cost
    res = run_co2_cost(level_pct=100, T0_C=145, start_dk="2026-11-17 08:00")
"""
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))      # run_co2_cost.py imports predict_example.py from this folder

import run_co2_cost as R  # noqa: E402

from ml_model.hveb.hveb_predict import check_inputs  # noqa: E402  (refuses inputs outside the valid range)

GRID = R.load_grid_data(HERE / "grid_data_example")      # loaded once, when the wrapper starts
STEP = pd.Timedelta(minutes=R.STEP_MIN)
FIRST_DK = GRID.time_dk.min()                             # first time step of the grid data (Danish time)
LAST_DK = GRID.time_dk.max() + STEP                       # end of the last time step
T_TRIP_C = R.T_TRIP_C


def check_start(start_dk):
    """Danish clock time as text, e.g. '2026-11-17 08:00' -> pandas Timestamp. Raises ValueError."""
    if not isinstance(start_dk, str) or not start_dk.strip():
        raise ValueError("start_dk must be a Danish clock time as text, e.g. '2026-11-17 08:00'")
    try:
        start = pd.Timestamp(start_dk.strip())
    except (ValueError, TypeError):
        raise ValueError(f"start_dk = {start_dk!r} is not a valid time; use 'YYYY-MM-DD HH:MM' (Danish time)") from None
    if start.tzinfo is not None:
        raise ValueError("give start_dk as Danish clock time without a time zone, e.g. '2026-11-17 08:00'")
    return start


def run_co2_cost(level_pct, T0_C, start_dk):
    """One run to the trip temperature: times, heat, power, and the CO2 and cost of the electricity."""
    level_pct, T0_C, _ = check_inputs(level_pct, T0_C, 0.0)
    start = check_start(start_dk)
    if start < FIRST_DK or start >= LAST_DK:
        raise ValueError(f"start_dk = {start:%Y-%m-%d %H:%M} is outside the grid data, which covers "
                         f"{FIRST_DK:%Y-%m-%d %H:%M} to {LAST_DK:%Y-%m-%d %H:%M} Danish time")
    rec = R.record_run(level_pct, T0_C, start, GRID)
    if rec["end_dk"] > LAST_DK:
        raise ValueError(f"the run would end at {rec['end_dk']:%Y-%m-%d %H:%M:%S}, after the end of the grid data "
                         f"({LAST_DK:%Y-%m-%d %H:%M} Danish time)")
    numbers = ["duration_s", "heat_kWh", "power_start_MW", "power_end_MW", "spot_EUR_MWh", "co2_g_kWh", "cost_EUR", "co2_kg"]
    missing = [name for name in numbers if not math.isfinite(rec[name])]
    if missing:
        raise ValueError(f"no grid data for this run (missing: {', '.join(missing)})")
    result = {
        "start_dk": f"{rec['start_dk']:%Y-%m-%d %H:%M:%S}",
        "end_dk": f"{rec['end_dk']:%Y-%m-%d %H:%M:%S}",
        "T_trip_C": float(rec["T_trip_C"]),
    }
    result.update({name: float(rec[name]) for name in numbers})
    return result
