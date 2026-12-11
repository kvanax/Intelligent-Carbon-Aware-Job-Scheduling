
"""Synthetic workload and task generation for PACE."""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def _generate_workload_segment(hours, start_hour, rng):
    """Generate one deterministic workload segment."""
    h = np.arange(start_hour, start_hour + hours)

    daily = 0.5 + 0.5 * np.sin(
        2 * np.pi * (h % 24) / 24 - 1.0
    )
    weekly = 0.5 + 0.5 * np.sin(
        2 * np.pi * h / (24 * 7)
    )

    arrivals = rng.poisson(
        2.5 + 3.0 * daily + 1.0 * weekly
    ).astype(int)

    carbon = np.clip(
        390
        + 115 * np.sin(2 * np.pi * (h % 24) / 24 + 0.7)
        + 55 * np.sin(2 * np.pi * h / (24 * 7))
        + rng.normal(0, 22, hours),
        100,
        850,
    )

    price = np.clip(
        0.11
        + 0.045 * daily
        + 0.018 * np.sin(2 * np.pi * h / 24 + 2)
        + rng.normal(0, 0.008, hours),
        0.04,
        0.35,
    )

    cpu = np.clip(
        18 + arrivals * 5 + rng.normal(0, 8, hours),
        2,
        100,
    )

    memory = np.clip(
        20 + arrivals * 3 + rng.normal(0, 6, hours),
        2,
        100,
    )

    queue_length = np.maximum(
        0,
        arrivals * 2 + rng.normal(0, 2, hours),
    )

    return pd.DataFrame({
        "arrivals": arrivals,
        "cpu_utilization": cpu,
        "memory_utilization": memory,
        "queue_length": queue_length,
        "carbon_intensity": carbon,
        "electricity_price": price,
    })


def generate_dataset(
    out_dir="data",
    hours=720,
    n_jobs=500,
    seed=42,
    min_tasks=2,
    max_tasks=5,
    tail_hours=48,
):
    """
    Generate workload time series and a dependent task DAG.

    Args:
        out_dir: Output directory.
        hours: Main workload observation period.
        n_jobs: Number of generated jobs.
        seed: Reproducibility seed.
        min_tasks: Minimum tasks per job.
        max_tasks: Maximum tasks per job.
        tail_hours: Additional simulation horizon.

    The task generator uses its own random stream. Consequently,
    changing tail_hours does not change generated tasks.

    The simulation tail also uses a separate random stream, so
    extending the horizon does not change the original workload rows.
    """
    if not isinstance(hours, (int, np.integer)) or hours <= 0:
        raise ValueError("hours must be a positive integer")

    if not isinstance(tail_hours, (int, np.integer)) or tail_hours < 0:
        raise ValueError("tail_hours must be a non-negative integer")

    if not isinstance(n_jobs, (int, np.integer)) or n_jobs < 0:
        raise ValueError("n_jobs must be a non-negative integer")

    if min_tasks < 1 or max_tasks < min_tasks:
        raise ValueError("Task limits must satisfy 1 <= min_tasks <= max_tasks")

    out = Path(out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "processed").mkdir(parents=True, exist_ok=True)

    # Independent random streams keep workload, tail, and task
    # generation reproducible and independent of one another.
    seed_sequence = np.random.SeedSequence(seed)
    workload_seed, tail_seed, task_seed = seed_sequence.spawn(3)

    workload_rng = np.random.default_rng(workload_seed)
    tail_rng = np.random.default_rng(tail_seed)
    task_rng = np.random.default_rng(task_seed)

    # Generate the original observation period.
    base_workload = _generate_workload_segment(
        hours=hours,
        start_hour=0,
        rng=workload_rng,
    )

    # Generate the optional simulation tail independently.
    if tail_hours:
        tail_workload = _generate_workload_segment(
            hours=tail_hours,
            start_hour=hours,
            rng=tail_rng,
        )

        workload_values = pd.concat(
            [base_workload, tail_workload],
            ignore_index=True,
        )
    else:
        workload_values = base_workload

    timestamps = pd.date_range(
        "2025-01-01",
        periods=hours + tail_hours,
        freq="h",
        tz="UTC",
    )

    workload = workload_values.copy()
    workload.insert(0, "timestamp", timestamps)

    workload.to_csv(
        out / "raw" / "workload_timeseries.csv",
        index=False,
    )

    # Generate tasks using a separate random stream.
    rows = []

    job_hours = task_rng.integers(
        0,
        hours,
        size=n_jobs,
    )

    for j, arrival in enumerate(job_hours):
        n = int(
            task_rng.integers(min_tasks, max_tasks + 1)
        )

        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))

        # Forward-only edges guarantee an acyclic dependency graph.
        for node in range(1, n):
            if task_rng.random() < 0.75:
                parent = int(task_rng.integers(0, node))
                graph.add_edge(parent, node)

        for node in range(n):
            parents = sorted(graph.predecessors(node))

            deadline_offset = int(
                task_rng.integers(8, 48)
            )

            rows.append({
                "task_id": f"J{j:05d}_T{node}",
                "job_id": f"J{j:05d}",
                "arrival_hour": int(arrival),
                "duration_hours": round(
                    float(task_rng.uniform(0.15, 1.8)),
                    3,
                ),
                "cpu_cores": int(
                    task_rng.integers(1, 5)
                ),
                "memory_gb": int(
                    task_rng.integers(1, 9)
                ),
                "parents": ";".join(
                    f"J{j:05d}_T{parent}"
                    for parent in parents
                ),
                # Keep task generation independent of tail_hours.
                "deadline_hour": int(
                    min(hours + 48, arrival + deadline_offset)
                ),
            })

    task_columns = [
        "task_id",
        "job_id",
        "arrival_hour",
        "duration_hours",
        "cpu_cores",
        "memory_gb",
        "parents",
        "deadline_hour",
    ]

    tasks = pd.DataFrame(rows, columns=task_columns)

    tasks.to_csv(
        out / "raw" / "tasks.csv",
        index=False,
    )

    return workload, tasks


if __name__ == "__main__":
    generate_dataset()
