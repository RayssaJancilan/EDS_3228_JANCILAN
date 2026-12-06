"""Central configuration for the AIP-02 pipeline (edit the filter here)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ORIGINAL_DIR = DATA_DIR / "original"            # never modified by the pipeline
CLEANED_FILE = DATA_DIR / "cleaned_subset.csv"  # final cleaned dataset
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "static"
ANIMATION_DIR = OUTPUT_DIR / "animations"
TABLE_DIR = OUTPUT_DIR / "tables"
RESULTS_FILE = TABLE_DIR / "results.json"
TELEMETRY_FILE = ORIGINAL_DIR / "telemetry_runs.csv"
METADATA_FILE = ORIGINAL_DIR / "runs_metadata.csv"

TOPIC = {
    "id": "AIP-02",
    "pillar": "Pillar 8: AI Model Performance Metrics",
    "concept": "GPU Thermal Throttling",
    "title": ("Automated Telemetry Analytics and Statistical Throttling "
              "Assessment in Tesla T4 GPU Data Using Python Pipelines"),
    "question": ("Do GPU temperature, SM clock speed, utilization, power draw and "
                 "throughput differ between compute-bound and LLM-inference "
                 "workloads on Tesla T4 GPUs, and do the recorded throttle flags "
                 "indicate thermal throttling or power-cap throttling?"),
}

SOURCE = {
    "name": "T4 GPU Telemetry Baseline (Kaggle)",
    "url": "https://www.kaggle.com/datasets/stanislavkublitskiy/t4-gpu-telemetry-baseline-kaggle",
    "provider": "Kaggle user stanislavkublitskiy",
    "license": "CC BY 4.0",
    "nature": ("Measured nvidia-smi telemetry (about 0.8 Hz) from a Kaggle 2x Tesla T4 "
               "notebook, collected 2026-10-17. Not synthetic."),
}

# ---- Unique subset filter (confirm the exact choice with the instructor) ----
SUBSET_FILTER = {
    "gpu_role": "target",                         # GPU 0 ran the workload; GPU 1 is idle control
    "phase": "load",                              # exclude 'pre' and 'post' recording phases
    "workload_type": ["compute", "inference"],    # the two comparison groups
    "min_elapsed_s": 10.0,                        # skip the first 10 s power-cap ramp
}
GROUP_COLUMN = "workload_type"
GROUPS = SUBSET_FILTER["workload_type"]
GROUP_LABELS = {"compute": "Compute (FP16 matmul)", "inference": "Inference (Qwen2.5-1.5B)"}
GROUP_COLORS = {"compute": "#D9480F", "inference": "#2B6CB0"}
THROUGHPUT_FIELDS = {"compute": ("achieved_tflops", "TFLOPS"),
                     "inference": ("tokens_per_s", "tokens/s")}

# ---- Variables ----
VARIABLES = {  # column: (label, unit)
    "temperature_c": ("GPU temperature", "°C"),
    "clock_sm_mhz": ("SM clock", "MHz"),
    "utilization_gpu_pct": ("GPU utilization", "%"),
    "power_w": ("Power draw", "W"),
}
THROTTLE_FLAGS = {
    "throttle_sw_power_cap": "SW power cap",
    "throttle_hw_slowdown": "HW slowdown",
    "throttle_sw_thermal_slowdown": "SW thermal slowdown",
    "throttle_hw_thermal_slowdown": "HW thermal slowdown",
    "throttle_hw_power_brake_slowdown": "HW power-brake slowdown",
}
THERMAL_FLAGS = ["throttle_hw_slowdown", "throttle_sw_thermal_slowdown",
                 "throttle_hw_thermal_slowdown"]

REQUIRED_COLUMNS = [
    "run_id", "workload_type", "repeat", "gpu_index", "gpu_role", "phase",
    "timestamp", "elapsed_s", "temperature_c", "power_w", "power_limit_w",
    "utilization_gpu_pct", "utilization_memory_pct", "clock_graphics_mhz",
    "clock_sm_mhz", "clock_memory_mhz", "pstate", "throttle_reasons",
    *THROTTLE_FLAGS.keys(), "throttle_mask", "is_throttled",
]
REQUIRED_METADATA_COLUMNS = ["run_id", "run_order", "workload_type", "repeat",
                             "achieved_tflops", "tokens_per_s"]
NUMERIC_COLUMNS = ["repeat", "gpu_index", "elapsed_s", "temperature_c", "power_w",
                   "power_limit_w", "utilization_gpu_pct", "utilization_memory_pct",
                   "clock_graphics_mhz", "clock_sm_mhz", "clock_memory_mhz",
                   "throttle_mask"]

# Plausibility bounds used to FLAG invalid values (documented in the dashboard).
VALID_RANGES = {
    "temperature_c": (0.0, 125.0),
    "clock_sm_mhz": (1.0, 3000.0),
    "utilization_gpu_pct": (0.0, 100.0),
    "power_w": (0.0, 300.0),
}

DDOF = 1          # sample statistics (the subset samples the T4's behaviour)
IQR_K = 1.5       # Tukey fences
MIN_GROUP_ROWS = 30
ANIMATION_STEP_S = {"series": 2, "scatter": 3}
