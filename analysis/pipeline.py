"""Pipeline orchestration and Stage 8 (Export)."""
import json
import platform
import time
from datetime import datetime, timezone

import matplotlib
import numpy as np
import pandas as pd

from . import config, loading, processing, stats, visuals


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _write_tables(results):
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = [{"group": g, "variable": v, "unit": config.VARIABLES[v][1], **s}
            for g, per in results["descriptive"].items() for v, s in per.items()]
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "descriptive_statistics.csv", index=False)
    rows = [{"group": g, **p} for g, per in results["correlations"].items() for p in per]
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "correlations.csv", index=False)
    pd.DataFrame(results["runs"]).to_csv(config.TABLE_DIR / "per_run_summary.csv", index=False)
    rows = [{"group": g, "flag": f, **d} for g, per in results["throttle"].items() for f, d in per["flags"].items()]
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "throttle_flags.csv", index=False)
    cleaning = results["cleaning"]
    pd.DataFrame(cleaning["stages"]).to_csv(config.TABLE_DIR / "cleaning_summary.csv", index=False)


def run_pipeline():
    """Run all stages and return (and cache) the results dictionary."""
    timing, t_all = {}, time.perf_counter()

    def timed(name, func, *args):
        t0 = time.perf_counter()
        value = func(*args)
        timing[name] = round(time.perf_counter() - t0, 3)
        return value

    telemetry, metadata = timed("load_s", loading.load_dataset)
    rows_loaded = len(telemetry)
    standardized, std_report = timed("standardize_s", loading.standardize, telemetry)
    subset, filter_steps = timed("filter_s", processing.apply_filter, standardized)
    cleaned, clean_summary = timed("clean_s", processing.clean_data, subset)

    def analyze():
        desc = stats.describe_groups(cleaned)
        corr, matrices = stats.correlations(cleaned)
        throttle = stats.throttle_summary(cleaned)
        runs = stats.per_run_table(cleaned, metadata)
        thr = stats.throughput_summary(runs)
        return desc, corr, matrices, throttle, runs, thr

    desc, corr, matrices, throttle, runs, thr = timed("analyze_s", analyze)
    text = stats.interpret(desc, corr, throttle, thr, clean_summary)

    def visualize():
        figs = [
            (visuals.plot_temp_vs_clock(cleaned, corr), "Scatter plot",
             "Does a higher GPU temperature coincide with a lower SM clock within each workload?"),
            (visuals.plot_boxplots(cleaned), "Boxplot",
             "How do temperature, SM clock and power differ between the two workloads?"),
            (visuals.plot_time_series(cleaned), "Line plot",
             "How do temperature, clock and power change over time in each run?"),
            (visuals.plot_correlation_heatmap(matrices), "Heatmap",
             "How strongly are the four measured variables associated within each workload?"),
        ]
        a1, n1 = visuals.animate_time_series(cleaned)
        a2, n2 = visuals.animate_cumulative_scatter(cleaned)
        return figs, [(a1, n1), (a2, n2)]

    (figs, anims) = timed("visualize_s", visualize)

    def export():
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(config.CLEANED_FILE, index=False)

    timed("export_s", export)

    stages = [
        {"stage": "1 Load", "description": "Read telemetry_runs.csv (both GPUs, all phases)", "rows_in": rows_loaded, "rows_out": rows_loaded},
        {"stage": "2 Standardize", "description": f"Type conversion; {std_report['total_conversion_failures']} failures recorded", "rows_in": rows_loaded, "rows_out": len(standardized)},
    ]
    for step in filter_steps:
        stages.append({"stage": "3 Filter", "description": step["condition"], "rows_in": step["rows_in"], "rows_out": step["rows_out"]})
    stages += [
        {"stage": "4 Clean", "description": "Missing values (listwise removal)", "rows_in": clean_summary["rows_in"], "rows_out": clean_summary["rows_in"] - clean_summary["rows_removed_missing"]},
        {"stage": "4 Clean", "description": "Exact duplicate rows removed", "rows_in": clean_summary["rows_in"] - clean_summary["rows_removed_missing"], "rows_out": clean_summary["rows_in"] - clean_summary["rows_removed_missing"] - clean_summary["duplicates_removed"]},
        {"stage": "4 Clean", "description": "Invalid values excluded (plausibility bounds)", "rows_in": clean_summary["rows_in"] - clean_summary["rows_removed_missing"] - clean_summary["duplicates_removed"], "rows_out": clean_summary["rows_out"]},
    ]
    clean_summary["stages"] = stages
    clean_summary["standardize"] = std_report

    timing["total_s"] = round(time.perf_counter() - t_all, 3)
    preview_cols = ["run_id", "workload_type", "repeat", "elapsed_s", "temperature_c", "clock_sm_mhz",
                    "utilization_gpu_pct", "power_w", "throttle_reasons", "is_throttled"]
    preview = cleaned[preview_cols].head(25).copy()
    preview["run_id"] = preview["run_id"].str[:8]
    readings = [
        " ".join(text["correlation"].values()),
        " ".join(text["descriptive"].values()),
        text["throttle"] + " Dotted, dashed and solid lines are the three repeats of each workload.",
        (text["constant"] + " " if text["constant"] else "") + "Cells show Pearson r within each workload; a blank n/a cell means the coefficient is undefined.",
    ]
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "topic": config.TOPIC, "source": config.SOURCE,
        "filter": {**config.SUBSET_FILTER, "text": [s["condition"] for s in filter_steps]},
        "n_observations": len(cleaned),
        "groups": {g: int((cleaned[config.GROUP_COLUMN] == g).sum()) for g in config.GROUPS},
        "n_runs": int(cleaned["run_id"].nunique()),
        "cleaning": clean_summary,
        "descriptive": desc, "correlations": corr, "corr_matrix": matrices,
        "throttle": throttle, "runs": runs, "throughput": thr, "interpretation": text,
        "variables": {c: {"label": l, "unit": u} for c, (l, u) in config.VARIABLES.items()},
        "figures": [{"file": f, "type": t, "question": q, "reading": readings[i]}
                    for i, (f, t, q) in enumerate(figs)],
        "animations": [
            {"file": anims[0][0], "frames": anims[0][1],
             "title": "Mean temperature and SM clock revealed over time",
             "explanation": ("Frame variable: elapsed time since workload start, in seconds "
                             f"(every {config.ANIMATION_STEP_S['series']} s). Each line is the mean of the runs in a "
                             "workload after linear interpolation to a common time grid. Axes stay fixed.")},
            {"file": anims[1][0], "frames": anims[1][1],
             "title": "Temperature-versus-clock samples accumulating over time",
             "explanation": ("Frame variable: elapsed time since workload start, in seconds "
                             f"(every {config.ANIMATION_STEP_S['scatter']} s). Each frame shows all samples recorded up "
                             "to that time (cumulative). Axes stay fixed.")},
        ],
        "preview": preview.to_dict(orient="records"),
        "timing": {**timing,
                   "scope": ("Wall-clock time of run_pipeline() on this machine, including graph and animation "
                             "generation and CSV export; excludes Flask request handling."),
                   "rows_loaded": rows_loaded, "rows_analyzed": len(cleaned)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
    }
    results = _jsonable(results)
    _write_tables(results)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def load_cached_results():
    """Return cached results, or None when the analysis has not been run yet."""
    if not config.RESULTS_FILE.exists():
        return None
    try:
        return json.loads(config.RESULTS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
