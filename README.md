# AIP-02: GPU Thermal Throttling Analytics (Flask research application)

**Topic ID:** AIP-02 (Pillar 8, AI Model Performance Metrics; Concept 2, GPU Thermal Throttling)
**Title:** Automated Telemetry Analytics and Statistical Throttling Assessment in Tesla T4 GPU Data Using Python Pipelines
**Course:** Computer Programming 1 final project, TUP Manila

**Research question:** Do GPU temperature, SM clock speed, utilization, power draw and throughput differ between compute-bound and LLM-inference workloads on Tesla T4 GPUs, and do the recorded throttle flags indicate thermal throttling or power-cap throttling?

## Dataset
- Source: [T4 GPU Telemetry Baseline (Kaggle)](https://www.kaggle.com/datasets/stanislavkublitskiy/t4-gpu-telemetry-baseline-kaggle), CC BY 4.0, measured data. Redistribution is permitted with attribution, so the files are in `data/original/`.
- Variables: `temperature_c` (°C), `clock_sm_mhz` (MHz), `utilization_gpu_pct` (%), `power_w` (W), `elapsed_s` (s), `run_id`, five throttle-flag columns, and run-level throughput (TFLOPS or tokens/s) from `runs_metadata.csv`.
- **Unique filter** (set in `analysis/config.py`, applied in Python): `gpu_role == 'target'` (GPU 0), `phase == 'load'`, `workload_type in ['compute', 'inference']`, `elapsed_s >= 10`. Confirm the exact filter with your instructor.

## Retained from Laboratory Activity 10 and new
| Retained | New |
|---|---|
| `app.py`, `models.py`, `forms.py`, Flask-Login, Flask-WTF, Flask-SQLAlchemy (SQLite), the `base.html` header/nav/footer layout with the TUP logo, and the Home, About, Contact, Login and Register pages, password hashing | Research pipeline in `analysis/`, protected dashboard and dataset views, animated auth pages, password confirmation, POST logout with animated sign-out page, protected output downloads, error pages, tests |

If `static/images/TUP.png` exists (as in Activity 10), the logo appears in the header. The About page holds the methodology.

The Activity 10 `Student` model and its list/add/delete routes were removed (the protected student list became the research dashboard).

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
**Secret key:** set the `SECRET_KEY` environment variable (see `.env.example`), or do nothing: on first start the app creates a private key file in `instance/` (git-ignored). No key is stored in source code.
**Database:** `instance/app.db` is created empty on first start (`db.create_all()`). It is git-ignored; no real accounts are included.

## Run
```bash
python app.py
```
Open http://127.0.0.1:5000. (`FLASK_DEBUG=1` enables debug mode.)

## Use
1. **Register:** *Create account*, enter an email and a password (8+ characters with a letter and a number), confirm it.
2. **Sign in:** you are taken to the protected dashboard.
3. **Regenerate the analysis:** click **Run analysis** on the dashboard (about 10 s). It re-runs all stages and rewrites `data/cleaned_subset.csv` and `outputs/`. Cached results from the last run are included so the dashboard works immediately.
4. **Play animations:** the two animations on the dashboard have Play, Pause, step, speed and loop controls under each plot.
5. **Sign out:** the **Sign out** button ends the session and shows the animated confirmation with a link back to Sign in. Opening `/dashboard` afterwards redirects to Sign in.

Run the pipeline without the web app: `python -c "from analysis import run_pipeline; run_pipeline()"`.

## Outputs
`outputs/static/` (4 PNG graphs), `outputs/animations/` (2 self-contained HTML animations), `outputs/tables/` (CSV tables and `results.json`). All are served only through login-protected routes. The public `static/` folder holds CSS and JavaScript only.

## Tests
```bash
python -m unittest discover tests -v
```
`tests/test_pipeline.py` checks statistics, cleaning rules and error handling. `tests/test_app.py` checks registration, login, logout, route protection, CSRF and error pages (it needs the Flask packages).

## Known limitations
- One Kaggle T4 host on one date; three repeats per workload; throughput is one value per run.
- Thermal and hardware slowdown flags are never active in this subset, so the data shows power-cap throttling only.
- Animations are matplotlib HTML files with embedded frames (about 1 to 3 MB each).
- Dependencies: see the comments in `requirements.txt` for which versions were tested.
- Registration has no email verification or rate limiting (out of scope for the course project).
