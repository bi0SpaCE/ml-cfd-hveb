"""
Operation logic for the HVEB fast models (electrode boiler, bi0SpaCE WP4).

The service wrapper calls execute_operation() for every /invoke request. The field "operation" chooses
what is calculated; without it, the request is predict_hveb (as in the first version of this service).

1) predict_hveb (default)
   INPUT:  {"level_pct": 60, "T0_C": 150, "t_s": 1.0}
           level_pct 20 .. 100 % (of the 1.09 m wetted rod length), T0_C 130 .. 165 degC, t_s 0 .. 2 s
   OUTPUT: power_MW_A, T_mean_C, T_max_C, tip_share_pct, hot_spot_r_m, hot_spot_z_m,
           slice_mean_T_C, slice_T_C (40 x 40 list, null outside the liquid),
           slice_png_base64 (the same slice as a PNG, base64 text; the client saves it locally)

2) run_co2_cost
   INPUT:  {"operation": "run_co2_cost", "level_pct": 100, "T0_C": 145, "start_dk": "2026-11-17 08:00"}
           one heating run from T0_C to the trip temperature (179 degC mean), starting at start_dk
           (Danish clock time; grid data of 11 to 17 November 2026, price area DK1)
   OUTPUT: start_dk, end_dk, T_trip_C, duration_s, heat_kWh, power_start_MW, power_end_MW,
           spot_EUR_MWh, co2_g_kWh, cost_EUR, co2_kg

An invalid input raises ValueError; the wrapper then marks the operation FAILED.
"""
from src.model.common import ProgressReporter
from ml_model.hveb.hveb_predict import predict
from ml_model.hveb.plot_slice import slice_png_base64
from ml_model.hveb.co2_cost import run_co2_cost

OPERATIONS = {
    "predict_hveb": ("level_pct", "T0_C", "t_s"),
    "run_co2_cost": ("level_pct", "T0_C", "start_dk"),
}
EXAMPLES = {
    "predict_hveb": '{"level_pct": 60, "T0_C": 150, "t_s": 1.0}',
    "run_co2_cost": '{"operation": "run_co2_cost", "level_pct": 100, "T0_C": 145, "start_dk": "2026-11-17 08:00"}',
}


def execute_operation(
    input_arguments: dict, reporter: ProgressReporter
) -> dict | list[dict]:
    reporter.progress_status(f"Operation started with arguments: {input_arguments}")
    reporter.progress_percentage(0.1)

    if not isinstance(input_arguments, dict):
        raise ValueError("Input must be a JSON object, e.g. " + EXAMPLES["predict_hveb"])
    operation = input_arguments.get("operation", "predict_hveb")
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation {operation!r}; use one of: {', '.join(OPERATIONS)}")
    inputs, example = OPERATIONS[operation], EXAMPLES[operation]
    missing = [k for k in inputs if k not in input_arguments]
    if missing:
        raise ValueError("Missing input(s): " + ", ".join(missing) + ". Example: " + example)
    unknown = set(input_arguments) - set(inputs) - {"operation"}
    if unknown:
        reporter.warning(f"Ignoring unknown input(s): {sorted(unknown)}")

    if operation == "run_co2_cost":
        reporter.progress_status("Calculating the run to the trip temperature, its CO2 and its cost")
        reporter.progress_percentage(0.3)
        result = run_co2_cost(input_arguments["level_pct"], input_arguments["T0_C"], input_arguments["start_dk"])
        reporter.progress_status(
            f"Finished: run {result['start_dk']} to {result['end_dk']}, heat = {result['heat_kWh']:.1f} kWh, "
            f"CO2 = {result['co2_kg']:.2f} kg, cost = {result['cost_EUR']:.2f} EUR"
        )
        reporter.progress_percentage(1.0)
        return result

    reporter.progress_status("Running HVEB model 1 (scalars) and model 2 (slice)")
    reporter.progress_percentage(0.3)
    result = predict(input_arguments["level_pct"], input_arguments["T0_C"], input_arguments["t_s"])
    reporter.progress_percentage(0.9)

    reporter.progress_status(
        f"Finished: power = {result['power_MW_A']:.4f} MW/A, T_max = {result['T_max_C']:.2f} degC, "
        f"T_mean = {result['T_mean_C']:.2f} degC"
    )
    result["slice_png_base64"] = slice_png_base64(
        result["slice_T_C"],
        float(input_arguments["level_pct"]),
        float(input_arguments["T0_C"]),
        float(input_arguments["t_s"]),
    )
    reporter.progress_percentage(1.0)
    return result
