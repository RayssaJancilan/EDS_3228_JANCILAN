"""Stage 5 (Analyze): NumPy statistics, correlation, groups, throttle evidence."""
import numpy as np
import pandas as pd

from . import config
from .errors import InsufficientDataError


def describe_variable(values, ddof=config.DDOF):
    """Descriptive statistics for one 1-D sample.

    Variance and standard deviation use ``ddof`` (1 = sample). Skewness is the
    moment coefficient g1 = m3 / m2**1.5 (population moments, the same definition as
    scipy.stats.skew(bias=True)). IQR outliers use Tukey fences with k = config.IQR_K.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n == 0:
        raise InsufficientDataError("No valid observations to describe.")
    mean, median = float(np.mean(x)), float(np.median(x))
    q1, q3 = (float(v) for v in np.percentile(x, [25, 75]))
    iqr = q3 - q1
    m2 = float(np.mean((x - mean) ** 2))
    skew = None if m2 == 0 else float(np.mean((x - mean) ** 3) / m2 ** 1.5)
    var = float(np.var(x, ddof=ddof)) if n > ddof else None
    std = float(np.std(x, ddof=ddof)) if n > ddof else None
    low, high = q1 - config.IQR_K * iqr, q3 + config.IQR_K * iqr
    return {
        "count": int(n), "mean": mean, "median": median, "mean_minus_median": mean - median,
        "std": std, "variance": var, "min": float(x.min()), "max": float(x.max()),
        "range": float(x.max() - x.min()), "q1": q1, "q3": q3, "iqr": iqr,
        "skewness": skew, "outliers_iqr": int(((x < low) | (x > high)).sum()),
        "constant": bool(m2 == 0),
    }


def describe_groups(frame):
    return {g: {v: describe_variable(part[v]) for v in config.VARIABLES}
            for g, part in frame.groupby(config.GROUP_COLUMN)}


def _rank(values):
    return pd.Series(values).rank(method="average").to_numpy()


def correlation_pair(x, y):
    """Pearson and Spearman coefficients; None with a reason when undefined."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    result = {"n": int(x.size), "pearson": None, "spearman": None, "note": ""}
    if x.size < 3:
        result["note"] = "Fewer than 3 paired observations."
    elif np.std(x) == 0 or np.std(y) == 0:
        result["note"] = "A variable is constant in this group, so correlation is undefined."
    else:
        result["pearson"] = float(np.corrcoef(x, y)[0, 1])
        result["spearman"] = float(np.corrcoef(_rank(x), _rank(y))[0, 1])
    return result


CORR_PAIRS = [("temperature_c", "clock_sm_mhz"), ("temperature_c", "power_w"),
              ("temperature_c", "utilization_gpu_pct"), ("clock_sm_mhz", "power_w"),
              ("clock_sm_mhz", "utilization_gpu_pct")]


def correlations(frame):
    pairs, matrices = {}, {}
    cols = list(config.VARIABLES)
    for g, part in frame.groupby(config.GROUP_COLUMN):
        pairs[g] = [{"x": a, "y": b, **correlation_pair(part[a], part[b])} for a, b in CORR_PAIRS]
        mat = [[1.0 if a == b and part[a].std() > 0 else
                (correlation_pair(part[a], part[b])["pearson"]) for b in cols] for a in cols]
        matrices[g] = {"variables": cols, "matrix": mat}
    return pairs, matrices


def throttle_summary(frame):
    out = {}
    for g, part in frame.groupby(config.GROUP_COLUMN):
        n = len(part)
        flags = {c: {"label": lab, "active": int(part[c].astype(bool).sum()),
                     "percent": 100.0 * float(part[c].astype(bool).mean())}
                 for c, lab in config.THROTTLE_FLAGS.items()}
        out[g] = {"n": n, "flags": flags,
                  "thermal_any_active": int(part["thermal_flag_any"].sum()),
                  "reason_masks": {str(k): int(v) for k, v in part["throttle_reasons"].value_counts().items()}}
    return out


def per_run_table(frame, metadata):
    rows = []
    for (g, run_id), part in frame.groupby([config.GROUP_COLUMN, "run_id"]):
        meta = metadata[metadata["run_id"] == run_id].iloc[0]
        field, unit = config.THROUGHPUT_FIELDS[g]
        rows.append({"run_id": run_id, "workload": g, "repeat": int(part["repeat"].iloc[0]),
                     "run_order": int(meta["run_order"]), "n": len(part),
                     "median_temp_c": float(part["temperature_c"].median()),
                     "max_temp_c": float(part["temperature_c"].max()),
                     "median_clock_mhz": float(part["clock_sm_mhz"].median()),
                     "median_power_w": float(part["power_w"].median()),
                     "median_util_pct": float(part["utilization_gpu_pct"].median()),
                     "throughput": float(meta[field]) if pd.notna(meta[field]) else None,
                     "throughput_unit": unit})
    return sorted(rows, key=lambda r: (r["workload"], r["repeat"]))


def throughput_summary(runs):
    out = {}
    for g in config.GROUPS:
        vals = np.array([r["throughput"] for r in runs if r["workload"] == g and r["throughput"] is not None])
        if vals.size == 0:
            out[g] = {"runs": 0, "unit": config.THROUGHPUT_FIELDS[g][1]}
            continue
        out[g] = {"runs": int(vals.size), "unit": config.THROUGHPUT_FIELDS[g][1],
                  "mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max()),
                  "spread_percent": float(100 * (vals.max() - vals.min()) / vals.mean())}
    return out


def _strength(r):
    a = abs(r)
    return "weak" if a < 0.3 else ("moderate" if a < 0.7 else "strong")


def interpret(desc, corr, throttle, throughput, cleaning):
    """Build interpretation text from the computed numbers (nothing is hard-coded)."""
    text = {"descriptive": {}, "correlation": {}, "throttle": "", "throughput": "", "outliers": "", "constant": ""}
    for g, v in desc.items():
        t, c = v["temperature_c"], v["clock_sm_mhz"]
        text["descriptive"][g] = (
            f"{config.GROUP_LABELS[g]}: typical temperature {t['median']:.1f} °C (median) with "
            f"s = {t['std']:.2f} °C; typical SM clock {c['median']:.0f} MHz with s = {c['std']:.1f} MHz. "
            f"Mean minus median is {t['mean_minus_median']:+.2f} °C for temperature and "
            f"{c['mean_minus_median']:+.1f} MHz for clock"
            + (", so a few extreme clock readings pull the mean away from the median."
               if abs(c["mean_minus_median"]) > 0.1 * max(c["std"] or 1, 1) else
               ", so the summaries are not dominated by extreme readings."))
        pair = next(p for p in corr[g] if p["x"] == "temperature_c" and p["y"] == "clock_sm_mhz")
        cap = throttle[g]["flags"]["throttle_sw_power_cap"]["percent"]
        if pair["pearson"] is None:
            text["correlation"][g] = f"{config.GROUP_LABELS[g]}: correlation undefined ({pair['note']})"
        else:
            r, rho = pair["pearson"], pair["spearman"]
            sentence = (f"{config.GROUP_LABELS[g]}: temperature and SM clock show a {_strength(r)} "
                        f"{'negative' if r < 0 else 'positive'} association (Pearson r = {r:.2f}, "
                        f"Spearman rho = {rho:.2f}, n = {pair['n']}). ")
            if cap >= 90:
                sentence += (f"The power-cap flag was active in {cap:.1f}% of samples, so clock "
                             "changes cannot be attributed to temperature from this association alone.")
            else:
                sentence += "This is an association within the observed samples, not proof of causation."
            text["correlation"][g] = sentence
    total = sum(v["n"] for v in throttle.values())
    thermal = sum(v["thermal_any_active"] for v in throttle.values())
    cap = sum(v["flags"]["throttle_sw_power_cap"]["active"] for v in throttle.values())
    text["throttle"] = (
        f"Across {total} analysed samples the HW slowdown or thermal-slowdown flags were active in "
        f"{thermal} samples, while the software power-cap flag was active in {cap} samples "
        f"({100 * cap / total:.1f}%). "
        + ("No thermal throttling is recorded in this subset, so any clock reduction is attributed "
           "to power capping, and temperature alone cannot be read as throttling."
           if thermal == 0 else
           "Thermal flags were active in some samples; compare those rows with the power-cap rows "
           "before attributing clock reductions to temperature."))
    parts = []
    for g, v in throughput.items():
        if v.get("runs"):
            parts.append(f"{config.GROUP_LABELS[g]}: {v['mean']:.2f} {v['unit']} mean over {v['runs']} runs "
                         f"(range {v['min']:.2f} to {v['max']:.2f}, spread {v['spread_percent']:.2f}%)")
    text["throughput"] = ("; ".join(parts) + ". Units differ between workloads, so throughput is compared "
                          "within a workload (n = 3 runs) rather than between workloads.")
    consts = [f"{config.VARIABLES[v][0]} in {config.GROUP_LABELS[g]} (always {desc[g][v]['mean']:.4g} {config.VARIABLES[v][1]})"
              for g in desc for v in config.VARIABLES if desc[g][v]["constant"]]
    text["constant"] = ("Constant variables, so skewness and correlation are undefined: " + "; ".join(consts) + "."
                        if consts else "")
    total_out = sum(sum(per.values()) for per in cleaning["outliers_flagged"].values())
    text["outliers"] = (f"{total_out} group-wise IQR outlier flags in total across the four variables. "
                        "Flagged readings are kept; they may reflect operating transients or measurement "
                        "resolution rather than faults.")
    return text
