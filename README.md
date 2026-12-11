# PACE — Predictive Adaptive Carbon-Efficient Scheduler

**Research title:** Intelligent Carbon-Aware Job Scheduling

PACE is a research prototype for studying whether lightweight workload forecasting (LSTM/GRU) can improve carbon-aware scheduling of precedence-constrained computational tasks.

## What is included

- Synthetic hourly workload, carbon-intensity and electricity-price trace generator.
- Synthetic task/job generator with directed acyclic graph (DAG) dependencies.
- LSTM and GRU sequence-regression training in CPU mode.
- FIFO, carbon-aware and predictive carbon-aware scheduling policies.
- Task-level schedule simulation and metrics.
- CSV/JSON experiment outputs and a Streamlit results dashboard.
- Basic DAG unit test.

## Important research limitations

This is an **initial runnable research baseline**, not a validated production scheduler. The current simulator uses a topological, task-level placement model and does not yet enforce concurrent worker CPU/memory capacity or model a real data-center power curve. Carbon intensity, price, task arrivals and energy coefficients are synthetic. The predictor's energy is an estimate based on inference wall time and a configurable CPU wattage; it is reported separately and included in the estimated net-carbon field. These estimates must be replaced or calibrated before reporting real-world savings.

The predictive policy currently uses one-step workload predictions as a congestion signal aligned to the trace. It is not yet a multi-step rolling-horizon optimizer.

## Windows setup (PowerShell)

```powershell
# 1. Open this folder in VS Code / PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, use:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Run the complete pipeline (generates data, trains LSTM + GRU, simulates policies)
python run_pipeline.py

# 3. Open the dashboard
streamlit run dashboard/app.py

# 4. Run tests
pytest -q
```

If Python 3.12 is not installed, install a supported Python 3.11 or 3.12 version. Use a fresh virtual environment; do not reuse the ASTRA environment.

## Output files

```text
data/raw/workload_timeseries.csv
data/raw/tasks.csv
artifacts/lstm_workload_model.pt
artifacts/gru_workload_model.pt
artifacts/*_metrics.json
artifacts/*_predictions.csv
results/comparison.csv
results/schedule_*.csv
```

## Main configuration

Edit `config.yaml` to change:
- workload trace length and number of jobs;
- sequence length, hidden units, epochs and batch size;
- number of simulated workers (reserved for the next simulator extension);
- carbon, price, congestion and delay weights;
- energy-per-CPU-hour and predictor CPU wattage assumptions.

## Reproducible experiment plan

Run each policy over multiple random seeds and workload regimes before drawing conclusions:

1. FIFO baseline.
2. Carbon-aware scheduling without learned forecasts.
3. Predictive carbon-aware scheduling using LSTM.
4. Predictive carbon-aware scheduling using GRU.
5. Historical-mean or moving-average predictor baseline (recommended next extension).

Report forecast MAE/RMSE/WAPE, data-center energy, carbon emissions, electricity cost, makespan, average job completion time, deadline violations, predictor inference time and estimated predictor energy. Use at least five seeds and report mean and standard deviation.

## Repository

Suggested GitHub repository: `kvanax/Intelligent-Carbon-Aware-Job-Scheduling`

Do not commit private datasets, API keys, `.env` files, model checkpoints or large generated outputs. The `.gitignore` excludes generated data, artifacts and results by default.
