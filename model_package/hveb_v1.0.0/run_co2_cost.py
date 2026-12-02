"""HVEB fast models: a run to the trip temperature, its energy, CO2 and cost, and runs proposed for a heat amount.

    python run_co2_cost.py                       # example grid data of this folder (DK1, 11 to 17 Nov 2026)
    python run_co2_cost.py <Energinet folder>    # your own files from Energi Data Service

Needs numpy, pandas and xgboost (through predict_example.py). Run it in the handover folder.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import predict_example as M

HERE = Path(__file__).resolve().parent
G = M.G

T_TRIP_C = 179.0        # trip temperature of the mean water temperature (°C)
T_CFD_S = M.F["inputs"]["valid_range"]["t_s"][1]      # 2 s, the end of the CFD runs: model 1 is fitted and tested up to here

# grid data (Energi Data Service)
AREA = "DK1"                      # price area, West Denmark
TIME_ZONE = "Europe/Copenhagen"
STEP_MIN = 5                      # time step of the grid table (the step of the CO2 files)
BAD_HOURS = [("2026-03-29 01:00", "2026-03-29 02:00")]    # UTC, wrong CO2 values in the night of the clock change
MAX_FILL = 24                     # CO2 gaps up to 24 steps (2 h) are filled by straight lines

# tariffs for a connection at 10 to 20 kV in the grid of Konstant Net (Aarhus), levels of 2026, without VAT
KONSTANT = 5790000704842          # GLN number of Konstant Net A/S
B_HOEJ = ["Nettarif B høj", "Rabat på Nettarif B høj - KONSTANT Net A/S", "Rabat Nettarif B høj - KONSTANT Net A/S"]
NEW_CODES_FROM = pd.Timestamp("2026-03-01")    # Konstant changed its charge codes on this day
TRANSMISSION = 0.043              # DKK/kWh, Energinet
SYSTEM = 0.072                    # DKK/kWh, Energinet
ELAFGIFT = 0.008                  # DKK/kWh, electricity tax

GAP_MIN = 15                      # shortest time between two starts (min): the water has to give off its heat first


# ---------------------------------------------------------------- a run to the trip temperature
def heat_capacity(level_pct):
    # m c_p of the water (MJ/K)
    h = M.wetted_length(level_pct)
    volume = G["A_water_m2"] * (G["z_tip_m"] + h - G["z_bottom_m"]) - G["A_rods_m2"] * h
    return G["rho_kgm3"] * G["cp_JkgK"] * volume / 1e6


def power_at_start(level_pct, T0_C):
    # MW at t = 0, from the power response surface of model 1
    return M.S(T0_C) * (M.P_END + M.SLOPE_G * M.wetted_length(level_pct))


def run_state(level_pct, T0_C, t_s):
    """Power (MW), mean water temperature (°C) and energy used (MJ) at the time t_s after the start.

    This is model 1 at every time of the run: P = P0 (1 + gamma t), and T_mean from the energy balance of the water.
    Model 1 is fitted to the first 2 s of the CFD runs. After 2 s it is used outside its tested range.
    As in the CFD runs, the water does not move and no heat leaves it.
    """
    C, P0 = heat_capacity(level_pct), power_at_start(level_pct, T0_C)
    t = np.asarray(t_s, dtype=float)
    energy = P0 * (t + M.GAMMA * t**2 / 2)
    return P0 * (1 + M.GAMMA * t), T0_C + energy / C, energy


def run_to_trip(level_pct, T0_C, T_trip_C=T_TRIP_C):
    # time to the trip temperature (s), heat put into the water (kWh), power at the start and at the end (MW)
    M.check_range(level_pct, T0_C, 0.0)
    if T0_C >= T_trip_C:
        raise ValueError(f"the start temperature {T0_C} °C is not below the trip temperature {T_trip_C} °C")
    C, P0 = heat_capacity(level_pct), power_at_start(level_pct, T0_C)
    at_constant_power = C * (T_trip_C - T0_C) / P0                                # s, run time if the power stayed at P0
    duration = (np.sqrt(1 + 2 * M.GAMMA * at_constant_power) - 1) / M.GAMMA        # T_mean of model 1 = T_trip, solved for t
    return {"duration_s": float(duration), "heat_kWh": C * (T_trip_C - T0_C) / 3.6,
            "power_start_MW": P0, "power_end_MW": float(P0 * (1 + M.GAMMA * duration))}


# ---------------------------------------------------------------- grid data
def read_energinet(folder, name):
    # Energinet files: ";" as separator, decimal comma, UTF-8 with BOM
    return pd.read_csv(Path(folder) / name, sep=";", decimal=",", encoding="utf-8-sig")


def co2_series(folder, name, index):
    # CO2 intensity (g/kWh) on the time steps of index
    co2 = read_energinet(folder, name)
    co2 = co2[co2.PriceArea == AREA]
    co2 = pd.Series(co2.CO2Emission.to_numpy(float), index=pd.to_datetime(co2.Minutes5UTC, utc=True)).sort_index()
    co2 = co2.reindex(index)                                  # missing steps become NaN
    for first, last in BAD_HOURS:
        co2[(co2.index >= pd.Timestamp(first, tz="UTC")) & (co2.index < pd.Timestamp(last, tz="UTC"))] = np.nan
    co2[co2 < 0] = np.nan
    return co2.interpolate(limit=MAX_FILL, limit_area="inside")


def dso_tariff(pricelist, day):
    # DKK/kWh for the 24 hours of one Danish day: tariff plus rebate
    code = "BHFBTNTR" if day >= NEW_CODES_FROM else "151-"
    rows = pricelist[(pricelist.ValidFrom <= day) & (pricelist.ValidTo > day) & pricelist.ChargeTypeCode.str.startswith(code)]
    hours = [f"Price{i}" for i in range(1, 25)]               # Price1 is 00 to 01 Danish time
    return rows[hours].ffill(axis=1).sum().to_numpy()         # a row with only Price1 holds for the whole day


def load_grid_data(folder):
    """One table with a row every 5 min (UTC): spot price, cost and CO2 intensity of the electricity.

    cost = spot price + grid tariffs + electricity tax (EUR/MWh).
    """
    prices = read_energinet(folder, "DayAheadPrices.csv")
    prices = prices[prices.PriceArea == AREA]
    spot = pd.DataFrame({"spot_EUR_MWh": prices.DayAheadPriceEUR.to_numpy(float), "spot_DKK_MWh": prices.DayAheadPriceDKK.to_numpy(float)},
                        index=pd.to_datetime(prices.TimeUTC, utc=True)).sort_index()
    not_small = spot.spot_EUR_MWh.abs() > 1
    dkk_per_eur = (spot.spot_DKK_MWh / spot.spot_EUR_MWh)[not_small].median()    # exchange rate of the price file

    index = pd.date_range(spot.index.min(), spot.index.max() + pd.Timedelta(minutes=15 - STEP_MIN), freq=f"{STEP_MIN}min")
    grid = pd.DataFrame(index=index)
    grid.index.name = "time_utc"
    grid["time_dk"] = grid.index.tz_convert(TIME_ZONE).tz_localize(None)
    grid["spot_EUR_MWh"] = spot.spot_EUR_MWh.reindex(index).ffill(limit=15 // STEP_MIN - 1)    # the price holds for 15 min
    grid["co2_g_kWh"] = co2_series(folder, "CO2Emis.csv", index)
    grid["co2_forecast_g_kWh"] = co2_series(folder, "CO2EmisProg.csv", index)

    pricelist = read_energinet(folder, "DatahubPricelist.csv")
    pricelist = pricelist[(pricelist.GLN_Number == KONSTANT) & (pricelist.ChargeType == "D03") & pricelist.Note.isin(B_HOEJ)].copy()
    pricelist["ValidFrom"] = pd.to_datetime(pricelist.ValidFrom)
    pricelist["ValidTo"] = pd.to_datetime(pricelist.ValidTo)
    days = grid.time_dk.dt.normalize()
    tariff = {day: dso_tariff(pricelist, day) for day in days.unique()}
    known = [day for day in tariff if tariff[day].sum() > 0]
    for day in tariff:    # a day that is not in the file takes the nearest day with the same day of the week
        if tariff[day].sum() == 0:
            same = [other for other in known if other.dayofweek == day.dayofweek]
            tariff[day] = tariff[min(same, key=lambda other: abs(other - day))]
    dso = np.array([tariff[day][hour] for day, hour in zip(days, grid.time_dk.dt.hour)])
    grid["cost_EUR_MWh"] = grid.spot_EUR_MWh + 1000 * (dso + TRANSMISSION + SYSTEM + ELAFGIFT) / dkk_per_eur
    return grid


def to_utc(time_dk):
    # Danish clock time -> UTC
    return pd.Timestamp(time_dk).tz_localize(TIME_ZONE, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


# ---------------------------------------------------------------- record of a run: times, energy, CO2 and cost
def record_run(level_pct, T0_C, start_dk, grid, T_trip_C=T_TRIP_C):
    """One run that starts at the Danish clock time start_dk and stops at the trip temperature."""
    run = run_to_trip(level_pct, T0_C, T_trip_C)
    start = to_utc(start_dk)
    end = start + pd.Timedelta(seconds=run["duration_s"])
    
    # the run must lie inside the grid data
    first = grid.index[0]
    last = grid.index[-1] + pd.Timedelta(minutes=STEP_MIN)
    if start < first or end > last:
        raise ValueError(
            f"the run {start.tz_convert(TIME_ZONE):%Y-%m-%d %H:%M} to {end.tz_convert(TIME_ZONE):%Y-%m-%d %H:%M} "
            f"(Danish time) is outside the grid data, which covers "
            f"{first.tz_convert(TIME_ZONE):%Y-%m-%d %H:%M} to {last.tz_convert(TIME_ZONE):%Y-%m-%d %H:%M}")
            
    # the energy used in each time step of the grid table
    edges = [start] + list(grid.index[(grid.index > start) & (grid.index < end)]) + [end]
    energy_MJ = run_state(level_pct, T0_C, [(edge - start).total_seconds() for edge in edges])[2]
    energy_MWh = np.diff(energy_MJ) / 3600
    rows = grid.reindex([edge.floor(f"{STEP_MIN}min") for edge in edges[:-1]])
    
    # no missing price or CO2 values for this run
    if rows[["spot_EUR_MWh", "co2_g_kWh", "cost_EUR_MWh"]].isna().any().any():
        raise ValueError("no grid data for part of this run (missing price or CO2 values)")
        
    return {
        "start_dk": start.tz_convert(TIME_ZONE).tz_localize(None),
        "end_dk": end.tz_convert(TIME_ZONE).tz_localize(None),
        "level_pct": level_pct, "T0_C": T0_C, "T_trip_C": T_trip_C,
        "duration_s": run["duration_s"],
        "heat_kWh": run["heat_kWh"],
        "power_start_MW": run["power_start_MW"], "power_end_MW": run["power_end_MW"],
        "spot_EUR_MWh": float(rows.spot_EUR_MWh.iloc[0]),
        "co2_g_kWh": float(rows.co2_g_kWh.iloc[0]),
        "cost_EUR": float((energy_MWh * rows.cost_EUR_MWh.to_numpy()).sum()),
        "co2_kg": float((energy_MWh * rows.co2_g_kWh.to_numpy()).sum()),
    }


def record_runs(level_pct, T0_C, starts_dk, grid, T_trip_C=T_TRIP_C):
    # one row per run
    return pd.DataFrame([record_run(level_pct, T0_C, start, grid, T_trip_C) for start in starts_dk])


def totals(runs):
    heat = runs.heat_kWh.sum() / 1000
    return {"runs": len(runs), "level_pct": runs.level_pct.iloc[0], "heat_MWh": heat, "cost_EUR": runs.cost_EUR.sum(), "cost_EUR_MWh": runs.cost_EUR.sum() / heat,
            "co2_kg": runs.co2_kg.sum(), "co2_g_kWh": runs.co2_kg.sum() / heat}


# ---------------------------------------------------------------- runs proposed for a heat amount
def runs_for_heat(heat_MWh, T0_C, T_trip_C=T_TRIP_C):
    # the smallest number of runs that gives the heat, and the lowest level at which they give it
    valid = M.F["inputs"]["valid_range"]["level_pct"]
    per_run_full = heat_capacity(valid[1]) * (T_trip_C - T0_C) / 3600        # MWh of one run at full level
    n = max(1, int(np.ceil(heat_MWh / per_run_full - 1e-9)))
    levels = np.arange(valid[0], valid[1] + 0.05, 0.1)
    enough = [level for level in levels if n * heat_capacity(level) * (T_trip_C - T0_C) / 3600 >= heat_MWh - 1e-9]
    return n, round(float(enough[0]), 1)


def lowest_sum(values, n, spacing):
    # indices of n values with the lowest sum, at least `spacing` steps apart
    values = np.where(np.isfinite(values), values, np.inf)
    best = [np.zeros(len(values))]                                         # best[k][i]: lowest sum of k values up to index i
    take = [None]
    for k in range(1, n + 1):
        before = np.concatenate([np.full(spacing, 0.0 if k == 1 else np.inf), best[k - 1][:-spacing]])
        take.append(values + before)
        best.append(np.minimum.accumulate(take[k]))
    if not np.isfinite(best[n][-1]):
        raise ValueError("the time window is too short for this heat amount")
    chosen, last = [], len(values) - 1
    for k in range(n, 0, -1):
        i = int(np.argmax(take[k][:last + 1] == best[k][last]))            # first index that reaches the lowest sum
        chosen.append(i)
        last = i - spacing
    return sorted(chosen)


def propose_runs(heat_MWh, window_start_dk, window_end_dk, T0_C, grid, objective="cost", gap_min=GAP_MIN, T_trip_C=T_TRIP_C):
    """Runs that give heat_MWh inside the time window with the lowest cost or the lowest CO2.

    objective: "cost", "co2" (chosen with the CO2 forecast) or "at once" (the runs start at the start of the window).
    All runs use one level and start at T0_C. Two starts are at least gap_min apart.
    """
    n, level = runs_for_heat(heat_MWh, T0_C, T_trip_C)
    duration = pd.Timedelta(seconds=run_to_trip(level, T0_C, T_trip_C)["duration_s"])
    spacing = int(np.ceil(max(gap_min, duration.total_seconds() / 60) / STEP_MIN))
    slots = grid[(grid.index >= to_utc(window_start_dk)) & (grid.index + duration <= to_utc(window_end_dk))]
    usable = slots.cost_EUR_MWh.notna() & slots.co2_g_kWh.notna()
    if objective == "at once":
        chosen = list(range(0, n * spacing, spacing))
        if chosen[-1] >= len(slots):
            raise ValueError("the time window is too short for this heat amount")
    else:
        forecast = slots.co2_forecast_g_kWh.fillna(slots.co2_g_kWh)
        # with the same cost the lower CO2 is taken, and the other way round
        values = slots.cost_EUR_MWh + 1e-6 * forecast if objective == "cost" else forecast + 1e-6 * slots.cost_EUR_MWh
        chosen = lowest_sum(values.where(usable).to_numpy(), n, spacing)
    return record_runs(level, T0_C, slots.time_dk.iloc[chosen], grid, T_trip_C)


# ---------------------------------------------------------------- example
if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "grid_data_example"
    grid = load_grid_data(folder)
    last_day = grid.time_dk.dt.normalize().max()
    print(f"grid data: {grid.time_dk.min():%d %b %Y %H:%M} to {grid.time_dk.max():%d %b %Y %H:%M} Danish time, area {AREA}")

    print(f"\n1. one run to the trip temperature of {T_TRIP_C:.0f} °C (level 100 %, T0 145 °C, start {last_day:%d %b %Y} 08:00):")
    for name, value in record_run(100, 145, last_day + pd.Timedelta(hours=8), grid).items():
        print(f"  {name:15s} {value:%Y-%m-%d %H:%M:%S}" if isinstance(value, pd.Timestamp) else f"  {name:15s} {value:10.3f}")

    heat, T0 = 2.0, 145
    print(f"\n2. {heat:.1f} MWh of heat on {last_day:%d %b %Y}, water at {T0} °C at each start:")
    rows, proposals = {}, {}
    for objective in ["at once", "cost", "co2"]:
        proposals[objective] = propose_runs(heat, last_day, last_day + pd.Timedelta(days=1), T0, grid, objective)
        rows[{"at once": "at once", "cost": "lowest cost", "co2": "lowest CO2"}[objective]] = totals(proposals[objective])
    print(pd.DataFrame(rows).T.round(2).to_string())
    print("\nstarts of the runs with the lowest cost:", ", ".join(f"{start:%H:%M}" for start in proposals["cost"].start_dk))
    print("starts of the runs with the lowest CO2: ", ", ".join(f"{start:%H:%M}" for start in proposals["co2"].start_dk))

    log = pd.concat([runs.assign(proposal=objective) for objective, runs in proposals.items()], ignore_index=True)
    log.to_csv(HERE / "run_log.csv", index=False, float_format="%.10g")
    print(f"\nall runs with start and end times are written to run_log.csv ({len(log)} rows)")

    if (HERE / "test_runs.csv").exists() and folder == HERE / "grid_data_example":
        expected = pd.read_csv(HERE / "test_runs.csv", parse_dates=["start_dk", "end_dk"])
        numbers = [name for name in expected.columns if name not in ["start_dk", "end_dk", "proposal"]]
        worst = float((np.abs(log[numbers] - expected[numbers]) / np.maximum(1.0, np.abs(expected[numbers]))).to_numpy().max())
        same_times = bool((log.start_dk == expected.start_dk).all())
        print(f"test_runs.csv: largest relative difference {worst:.1e}, start times {'equal' if same_times else 'differ'} ({'OK' if worst < 1e-6 and same_times else 'CHECK'})")
