import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from pace.config import load_config
from pace.data.generate import generate_dataset
from pace.models.train import train_model, load_model
from pace.simulation.engine import run_simulation

def main():
    parser = argparse.ArgumentParser(description="Run the PACE end-to-end research pipeline.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    d, m, s = cfg["data"], cfg["model"], cfg["simulation"]
    workload, tasks = generate_dataset(d["output_dir"], d["hours"], d["jobs"], cfg["project"]["seed"],
                                       d["tasks_per_job_min"], d["tasks_per_job_max"])
    Path("results").mkdir(exist_ok=True); Path("artifacts").mkdir(exist_ok=True)
    model_metrics = {}
    if not args.skip_training:
        for kind in ["lstm", "gru"]:
            _, model_metrics[kind] = train_model(
                model_type=kind, sequence_length=m["sequence_length"], hidden_size=m["hidden_size"],
                epochs=m["epochs"], batch_size=m["batch_size"], learning_rate=m["learning_rate"],
                seed=cfg["project"]["seed"])
    # Inference on the observed sequence is used as a simple one-step-ahead queue-pressure signal.
    # Baseline policies do not consume predictions.
    prediction = workload["arrivals"].to_numpy(float)
    predictor_energy = 0.0
    if not args.skip_training:
        model, checkpoint = load_model("artifacts/lstm_workload_model.pt")
        from pace.data.features import make_sequences
        X, _, _, _ = make_sequences(workload, m["sequence_length"])
        import torch, time
        start = time.perf_counter()
        with torch.no_grad():
            pred = model(torch.tensor(X)).numpy()
        inference_time = time.perf_counter()-start
        predictor_energy = (inference_time * s["predictor_cpu_watts"])/3_600_000
        # Align forecast output to its matching timestamps; use observed values before the first prediction.
        prediction = workload["arrivals"].to_numpy(float).copy()
        prediction[m["sequence_length"]:] = np.maximum(0, pred)
    outputs, metrics = [], []
    for policy in ["fifo", "carbon_aware", "predictive_carbon_aware"]:
        p = policy
        pred = prediction if policy == "predictive_carbon_aware" else None
        schedule, result = run_simulation(tasks, workload, p, s, pred,
                                          predictor_energy if policy == "predictive_carbon_aware" else 0)
        schedule.to_csv(f"results/schedule_{policy}.csv", index=False)
        metrics.append(result)
    pd.DataFrame(metrics).to_csv("results/comparison.csv", index=False)
    Path("results/model_metrics.json").write_text(json.dumps(model_metrics, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print("\nPipeline complete. See results/ and artifacts/.")

if __name__ == "__main__":
    main()
