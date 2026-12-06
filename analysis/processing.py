"""Stage 3 (Filter) and Stage 4 (Clean)."""
import numpy as np
import pandas as pd

from . import config
from .errors import EmptySubsetError, InsufficientDataError


def apply_filter(frame, spec=None):
    """Apply the approved unique filter in Python and log each condition."""
    spec = spec or config.SUBSET_FILTER
    steps = []
    current = frame

    def apply(label, mask):
        nonlocal current
        before = len(current)
        current = current[mask(current)]
        steps.append({"condition": label, "rows_in": before, "rows_out": len(current)})
        if current.empty:
            raise EmptySubsetError(f"No rows remain after the filter condition '{label}'. "
                                   "Check config.SUBSET_FILTER against the data.")

    apply(f"gpu_role == '{spec['gpu_role']}'", lambda d: d["gpu_role"] == spec["gpu_role"])
    apply(f"phase == '{spec['phase']}'", lambda d: d["phase"] == spec["phase"])
    apply(f"workload_type in {spec['workload_type']}",
          lambda d: d["workload_type"].isin(spec["workload_type"]))
    apply(f"elapsed_s >= {spec['min_elapsed_s']:g}", lambda d: d["elapsed_s"] >= spec["min_elapsed_s"])
    return current.copy(), steps


def flag_outliers(frame, variables, group_col):
    """Flag (do not remove) IQR-rule outliers within each group.

    Fences: Q1 - k*IQR and Q3 + k*IQR with k = config.IQR_K.
    """
    out = frame.copy()
    counts = {}
    for variable in variables:
        flag = pd.Series(False, index=out.index)
        for group, part in out.groupby(group_col):
            q1, q3 = np.percentile(part[variable].to_numpy(float), [25, 75])
            iqr = q3 - q1
            low, high = q1 - config.IQR_K * iqr, q3 + config.IQR_K * iqr
            flag.loc[part.index] = (part[variable] < low) | (part[variable] > high)
        out[f"outlier_{variable}"] = flag
        counts[variable] = {str(g): int(flag[out[group_col] == g].sum()) for g in out[group_col].unique()}
    return out, counts


def clean_data(frame):
    """Handle missing values, duplicates and invalid values; flag outliers.

    Rules (documented on the dashboard):
    * Rows missing any analysis variable are removed (listwise deletion). Telemetry is
      measured, so imputing values would fabricate observations.
    * Only exact duplicate rows are removed; repeated (run, GPU, timestamp) keys with
      different values are flagged, not removed.
    * Values outside plausibility bounds are flagged and excluded from the analysis.
    * Statistical outliers are flagged only. They are not excluded.
    """
    summary = {"rows_in": len(frame)}
    variables = list(config.VARIABLES)
    required = variables + ["elapsed_s", "run_id"]
    summary["missing_by_column"] = {c: int(frame[c].isna().sum()) for c in required}

    work = frame.dropna(subset=required)
    summary["rows_removed_missing"] = len(frame) - len(work)

    dup_mask = work.duplicated(keep="first")
    summary["duplicates_removed"] = int(dup_mask.sum())
    work = work[~dup_mask]
    summary["conflicting_key_rows_flagged"] = int(
        work.duplicated(subset=["run_id", "gpu_index", "timestamp"], keep=False).sum())

    invalid = pd.Series(False, index=work.index)
    by_rule = {}
    for col, (low, high) in config.VALID_RANGES.items():
        bad = (work[col] < low) | (work[col] > high)
        by_rule[col] = {"rule": f"{low:g} <= value <= {high:g}", "flagged": int(bad.sum())}
        invalid |= bad
    summary["invalid_by_rule"] = by_rule
    summary["rows_removed_invalid"] = int(invalid.sum())
    work = work[~invalid].copy()

    if work.empty:
        raise EmptySubsetError("Cleaning removed every row; inspect the missing/invalid-value counts.")
    group_sizes = work.groupby(config.GROUP_COLUMN).size()
    for group in config.GROUPS:
        if int(group_sizes.get(group, 0)) < config.MIN_GROUP_ROWS:
            raise InsufficientDataError(
                f"Group '{group}' has {int(group_sizes.get(group, 0))} valid rows; "
                f"at least {config.MIN_GROUP_ROWS} are needed for a meaningful comparison.")

    work["thermal_flag_any"] = work[config.THERMAL_FLAGS].any(axis=1)
    work["power_cap_active"] = work["throttle_sw_power_cap"].astype(bool)
    work, outlier_counts = flag_outliers(work, variables, config.GROUP_COLUMN)
    summary["outliers_flagged"] = outlier_counts
    work = work.sort_values(["workload_type", "repeat", "elapsed_s"]).reset_index(drop=True)
    summary["rows_out"] = len(work)
    summary["rules"] = [
        "Missing analysis values: rows removed (no imputation, to avoid fabricated observations).",
        "Duplicates: only exact duplicate rows removed; conflicting keys are flagged.",
        "Invalid values: flagged by plausibility bounds and excluded from the analysis.",
        f"Outliers: IQR rule (k = {config.IQR_K:g}) per group; flagged, not excluded.",
    ]
    return work, summary
