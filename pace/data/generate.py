from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

def generate_dataset(out_dir="data", hours=720, n_jobs=500, seed=42, min_tasks=2, max_tasks=5):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "processed").mkdir(parents=True, exist_ok=True)
    timestamps = pd.date_range("2025-01-01", periods=hours, freq="h", tz="UTC")
    h = np.arange(hours)
    daily = 0.5 + 0.5 * np.sin(2 * np.pi * (h % 24) / 24 - 1.0)
    weekly = 0.5 + 0.5 * np.sin(2 * np.pi * h / (24 * 7))
    arrivals = rng.poisson(2.5 + 3.0 * daily + 1.0 * weekly).astype(int)
    carbon = np.clip(390 + 115*np.sin(2*np.pi*(h%24)/24 + 0.7) + 55*np.sin(2*np.pi*h/(24*7)) + rng.normal(0, 22, hours), 100, 850)
    price = np.clip(0.11 + 0.045*daily + 0.018*np.sin(2*np.pi*h/24 + 2) + rng.normal(0, .008, hours), .04, .35)
    cpu = np.clip(18 + arrivals*5 + rng.normal(0, 8, hours), 2, 100)
    memory = np.clip(20 + arrivals*3 + rng.normal(0, 6, hours), 2, 100)
    workload = pd.DataFrame({"timestamp": timestamps, "arrivals": arrivals, "cpu_utilization": cpu,
                             "memory_utilization": memory, "queue_length": np.maximum(0, arrivals*2 + rng.normal(0, 2, hours)),
                             "carbon_intensity": carbon, "electricity_price": price})
    workload.to_csv(out / "raw" / "workload_timeseries.csv", index=False)

    rows = []
    job_hours = rng.integers(0, hours, size=n_jobs)
    for j, arrival in enumerate(job_hours):
        n = int(rng.integers(min_tasks, max_tasks + 1))
        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))
        # Forward-only edges guarantee a DAG; each task after the first has a chance of dependency.
        for node in range(1, n):
            if rng.random() < .75:
                graph.add_edge(int(rng.integers(0, node)), node)
        for node in range(n):
            parents = sorted(graph.predecessors(node))
            rows.append({
                "task_id": f"J{j:05d}_T{node}", "job_id": f"J{j:05d}",
                "arrival_hour": int(arrival), "duration_hours": round(float(rng.uniform(.15, 1.8)), 3),
                "cpu_cores": int(rng.integers(1, 5)), "memory_gb": int(rng.integers(1, 9)),
                "parents": ";".join(f"J{j:05d}_T{p}" for p in parents),
                "deadline_hour": int(min(hours + 48, arrival + rng.integers(8, 48)))
            })
    tasks = pd.DataFrame(rows)
    tasks.to_csv(out / "raw" / "tasks.csv", index=False)
    return workload, tasks

if __name__ == "__main__":
    generate_dataset()
