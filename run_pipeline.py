"""Reproducible PACE experiment with rolling queue forecasts."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from pace.config import load_config
from pace.data.generate import generate_dataset
from pace.data.features import build_rolling_forecasts
from pace.models.train import train_model, load_model
from pace.simulation.engine import run_simulation


def main():
    parser = argparse.ArgumentParser(description="Run the PACE end-to-end research pipeline.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    d, m, s = cfg["data"], cfg["model"], cfg["simulation"]
    workload, tasks = generate_dataset(
        d["output_dir"], d["hours"], d["jobs"], cfg["project"]["seed"],
        d["tasks_per_job_min"], d["tasks_per_job_max"],
        tail_hours=d.get("simulation_tail_hours", 48)
    )
    Path("results").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    model_metrics = {}
    if not args.skip_training:
        for kind in ["lstm", "gru"]:
            _, model_metrics[kind] = train_model(
                model_type=kind, sequence_length=m["sequence_length"],
                hidden_size=m["hidden_size"], epochs=m["epochs"],
                batch_size=m["batch_size"], learning_rate=m["learning_rate"],
                seed=cfg["project"]["seed"], target=m.get("target", "queue_length"),
                train_cpu_watts=m.get("training_cpu_watts", 45.0)
            )
    forecasts = None
    inference_energy_kwh = 0.0
    inference_seconds = 0.0
    forecast_calls = 0
    if args.skip_training:
        required = [Path("artifacts/lstm_workload_model.pt"), Path("artifacts/lstm_metrics.json"), Path("artifacts/gru_metrics.json")]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("--skip-training requires existing model artifacts: " + ", ".join(missing))
        model_metrics = {
            "lstm": json.loads(Path("artifacts/lstm_metrics.json").read_text(encoding="utf-8")),
            "gru": json.loads(Path("artifacts/gru_metrics.json").read_text(encoding="utf-8")),
        }
    model, checkpoint = load_model("artifacts/lstm_workload_model.pt")
    start = time.perf_counter()
    forecasts = build_rolling_forecasts(
        model, workload, checkpoint["sequence_length"],
        checkpoint["means"], checkpoint["stds"],
        horizon=int(s.get("scheduling_horizon_hours", 12))
    )
    inference_seconds = time.perf_counter() - start
    forecast_calls = max(0, len(workload) - checkpoint["sequence_length"]) * int(s.get("scheduling_horizon_hours", 12))
    inference_energy_kwh = inference_seconds * float(s.get("predictor_cpu_watts", 15.0)) / 3_600_000.0
    training_energy_all_models = sum(v.get("training_energy_kwh_estimate", 0.0) for v in model_metrics.values())
    deployed_training_energy = model_metrics.get("lstm", {}).get("training_energy_kwh_estimate", 0.0)
    predictor_total_energy = deployed_training_energy + inference_energy_kwh
    outputs, metrics = [], []
    for policy in ["fifo", "carbon_aware", "predictive_carbon_aware"]:
        pred = forecasts if policy == "predictive_carbon_aware" else None
        schedule, result = run_simulation(
            tasks, workload, policy, s,
            predicted_queue_forecasts=pred,
            predictor_energy_kwh=predictor_total_energy if policy == "predictive_carbon_aware" else 0.0
        )
        schedule.to_csv(f"results/schedule_{policy}.csv", index=False)
        metrics.append(result)
    pd.DataFrame(metrics).to_csv("results/comparison.csv", index=False)
    Path("results/model_metrics.json").write_text(json.dumps(model_metrics, indent=2), encoding="utf-8")
    predictor_report = {
        "training_energy_kwh_estimate_all_trained_models": training_energy_all_models,
        "deployed_lstm_training_energy_kwh_estimate": deployed_training_energy,
        "rolling_inference_wall_seconds": inference_seconds,
        "rolling_forecast_calls_estimate": forecast_calls,
        "inference_cpu_watts_assumption": float(s.get("predictor_cpu_watts", 15.0)),
        "inference_energy_kwh_estimate": inference_energy_kwh,
        "predictor_total_energy_kwh_estimate": predictor_total_energy,
        "energy_method": "CPU power assumption multiplied by measured wall-clock runtime; estimate, not hardware telemetry."
    }
    Path("results/predictor_energy.json").write_text(json.dumps(predictor_report, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print("\nPredictor energy estimate:", json.dumps(predictor_report, indent=2))
    print("\nPipeline complete. See results/ and artifacts/.")


if __name__ == "__main__":
    main()
