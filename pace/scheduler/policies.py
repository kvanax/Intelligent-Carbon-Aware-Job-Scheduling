"""Dispatch decisions for the resource-constrained PACE simulator."""
from __future__ import annotations

import math
import numpy as np


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = float(np.ptp(values))
    return np.zeros_like(values) if span == 0 else (values - float(values.min())) / span


def choose_dispatch(ready_tasks, workload, current_time, config, policy, predicted_arrivals=None):
    """Return (task_id, planned_start_hour) for one currently ready task."""
    if not ready_tasks:
        return None
    if policy not in {"fifo", "carbon_aware", "predictive_carbon_aware"}:
        raise ValueError("policy must be fifo, carbon_aware, or predictive_carbon_aware")

    ordered = sorted(ready_tasks, key=lambda t: (float(t["arrival_hour"]), str(t["task_id"])))
    if policy == "fifo":
        return str(ordered[0]["task_id"]), float(current_time)

    horizon = max(0, int(config.get("scheduling_horizon_hours", 12)))
    delay_penalty = float(config.get("delay_penalty", 0.04))
    carbon_weight = float(config.get("carbon_weight", 0.65))
    price_weight = float(config.get("price_weight", 0.20))
    congestion_weight = float(config.get("congestion_weight", 0.15))
    carbon = workload["carbon_intensity"].to_numpy(dtype=float)
    price = workload["electricity_price"].to_numpy(dtype=float)
    observed = workload["queue_length"].to_numpy(dtype=float)
    congestion = observed.copy()
    if policy == "predictive_carbon_aware" and predicted_arrivals is not None:
        pred = np.asarray(predicted_arrivals, dtype=float).reshape(-1)
        if pred.size:
            if pred.size < len(workload):
                pred = np.pad(pred, (0, len(workload) - pred.size), mode="edge")
            congestion = np.maximum(0.0, pred[:len(workload)])

    first = max(0, int(math.ceil(current_time)))
    last = min(len(workload) - 1, first + horizon)
    candidates = np.arange(first, last + 1, dtype=int)
    if candidates.size == 0:
        candidates = np.array([min(max(first, 0), len(workload) - 1)], dtype=int)

    best = None
    for task in ordered:
        duration = max(0.0, float(task["duration_hours"]))
        deadline = float(task["deadline_hour"])
        feasible = candidates[(candidates + duration) <= deadline]
        task_candidates = feasible if feasible.size else candidates[:1]
        idx = np.clip(task_candidates, 0, len(workload) - 1)
        score = (
            carbon_weight * _normalise(carbon[idx])
            + price_weight * _normalise(price[idx])
            + congestion_weight * _normalise(congestion[idx])
            + delay_penalty * np.maximum(0.0, task_candidates - current_time)
        )
        pos = int(np.argmin(score))
        start = float(task_candidates[pos])
        candidate = (float(score[pos]), start, float(task["arrival_hour"]), str(task["task_id"]))
        if best is None or candidate < best:
            best = candidate
    return best[3], best[1]
