"""Stage 1 (Load) and Stage 2 (Standardize)."""
import pandas as pd

from . import config
from .errors import DatasetNotFoundError, MissingColumnsError


def _read_csv(path, required, label):
    if not path.exists():
        raise DatasetNotFoundError(f"{label} not found at {path}. Restore the file in data/original/.")
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DatasetNotFoundError(f"{label} could not be read as CSV: {exc}") from exc
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise MissingColumnsError(f"{label} is missing required column(s): {', '.join(missing)}")
    return frame


def load_dataset(telemetry_path=None, metadata_path=None):
    """Read the approved dataset and verify that required columns exist.

    The originals are only read, never written, so they stay untouched.
    """
    telemetry = _read_csv(telemetry_path or config.TELEMETRY_FILE,
                          config.REQUIRED_COLUMNS, "Telemetry file")
    metadata = _read_csv(metadata_path or config.METADATA_FILE,
                         config.REQUIRED_METADATA_COLUMNS, "Run metadata file")
    return telemetry, metadata


def standardize(frame):
    """Convert numeric, date and flag fields and record every conversion failure."""
    out = frame.copy()
    report = {"numeric_failures": {}, "timestamp_failures": 0, "flag_failures": {},
              "unit_normalization": "None required: temperature in °C, clocks in MHz, "
                                    "power in W, utilization in % (already documented units)."}
    for col in config.NUMERIC_COLUMNS:
        was_null = out[col].isna()
        converted = pd.to_numeric(out[col], errors="coerce")
        report["numeric_failures"][col] = int((converted.isna() & ~was_null).sum())
        out[col] = converted

    stamps = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    report["timestamp_failures"] = int((stamps.isna() & out["timestamp"].notna()).sum())
    out["timestamp"] = stamps

    mapping = {"active": True, "not active": False}
    for col in config.THROTTLE_FLAGS:
        text = out[col].astype(str).str.strip().str.lower()
        mapped = text.map(mapping)
        report["flag_failures"][col] = int((mapped.isna() & out[col].notna()).sum())
        out[col] = mapped.astype("boolean")
    out["is_throttled"] = (out["is_throttled"].astype(str).str.strip().str.lower()
                           .map({"true": True, "false": False}).astype("boolean"))
    report["total_conversion_failures"] = (sum(report["numeric_failures"].values())
                                           + report["timestamp_failures"]
                                           + sum(report["flag_failures"].values()))
    return out, report
