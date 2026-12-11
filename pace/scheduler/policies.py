
"""Deadline-aware dispatch decisions for the PACE simulator."""

from __future__ import annotations

import math
import numpy as np


def _normalise(values):
    """Normalize values to the range [0, 1]."""
    values = np.asarray(values, dtype=float)
    span = float(np.ptp(values))

    return (
        np.zeros_like(values)
        if span == 0
        else (values - float(values.min())) / span
    )


def _queue_forecast_for_origin(
    predicted_queue_forecasts,
    origin,
    candidate_hours,
    queue_signal,
):
    """
    Replace observed queue values with forecasts for the current origin.

    Supports:
    1. Dictionary: {origin: forecast_array}
    2. Two-dimensional NumPy array: [origin, forecast_offset]
    3. One-dimensional legacy forecast array.
    """
    if predicted_queue_forecasts is None:
        return queue_signal

    # New format: dictionary returned by build_rolling_forecasts().
    if isinstance(predicted_queue_forecasts, dict):
        origin_forecast = predicted_queue_forecasts.get(origin)

        if origin_forecast is None:
            return queue_signal

        origin_forecast = np.asarray(
            origin_forecast,
            dtype=float,
        ).reshape(-1)

        for j, candidate_hour in enumerate(candidate_hours):
            # Forecast index 0 predicts origin + 1.
            offset = int(candidate_hour) - origin - 1

            if 0 <= offset < len(origin_forecast):
                value = origin_forecast[offset]

                if np.isfinite(value):
                    queue_signal[j] = max(0.0, float(value))

        return queue_signal

    forecasts = np.asarray(
        predicted_queue_forecasts,
        dtype=float,
    )

    # Legacy two-dimensional format: [origin, forecast_offset].
    if forecasts.ndim == 2:
        if 0 <= origin < forecasts.shape[0]:
            for j, candidate_hour in enumerate(candidate_hours):
                offset = int(candidate_hour) - origin - 1

                if 0 <= offset < forecasts.shape[1]:
                    value = forecasts[origin, offset]

                    if np.isfinite(value):
                        queue_signal[j] = max(0.0, float(value))

    # Legacy one-dimensional format.
    elif forecasts.ndim == 1 and forecasts.size:
        indices = np.clip(
            candidate_hours,
            0,
            len(forecasts) - 1,
        )
        values = forecasts[indices]
        valid = np.isfinite(values)

        queue_signal[valid] = np.maximum(
            0.0,
            values[valid],
        )

    return queue_signal


def choose_dispatch(
    ready_tasks,
    workload,
    current_time,
    config,
    policy,
    predicted_queue_forecasts=None,
    predicted_arrivals=None,
):
    """
    Return (task_id, planned_start_hour).

    Predictive forecasts are selected using the current simulation
    hour as their forecast origin.
    """
    if not ready_tasks:
        return None

    if policy not in {
        "fifo",
        "carbon_aware",
        "predictive_carbon_aware",
    }:
        raise ValueError(
            "policy must be fifo, carbon_aware, or predictive_carbon_aware"
        )

    ordered = sorted(
        ready_tasks,
        key=lambda task: (
            float(task["arrival_hour"]),
            str(task["task_id"]),
        ),
    )

    if policy == "fifo":
        return str(ordered[0]["task_id"]), float(current_time)

    cfg = config or {}

    horizon = max(
        0,
        int(cfg.get("scheduling_horizon_hours", 12)),
    )

    delay_penalty = float(cfg.get("delay_penalty", 0.04))
    carbon_weight = float(cfg.get("carbon_weight", 0.55))
    price_weight = float(cfg.get("price_weight", 0.15))
    congestion_weight = float(cfg.get("congestion_weight", 0.15))
    deadline_weight = float(cfg.get("deadline_weight", 0.15))

    carbon = workload["carbon_intensity"].to_numpy(dtype=float)
    price = workload["electricity_price"].to_numpy(dtype=float)
    observed_queue = workload["queue_length"].to_numpy(dtype=float)

    # Backward-compatible argument.
    if predicted_queue_forecasts is None and predicted_arrivals is not None:
        predicted_queue_forecasts = predicted_arrivals

    first = max(
        0,
        int(math.ceil(current_time)),
    )

    last = min(
        len(workload) - 1,
        first + horizon,
    )

    candidates = np.arange(
        first,
        last + 1,
        dtype=int,
    )

    if candidates.size == 0:
        candidates = np.array([
            min(first, len(workload) - 1)
        ])

    # The dictionary returned by build_rolling_forecasts()
    # is indexed by the integer forecast-origin hour.
    origin = min(
        max(int(math.floor(current_time)), 0),
        len(workload) - 1,
    )

    best = None

    for task in ordered:
        duration = max(
            0.0,
            float(task["duration_hours"]),
        )

        deadline = float(task["deadline_hour"])

        feasible = candidates[
            (candidates + duration) <= deadline + 1e-9
        ]

        task_candidates = (
            feasible
            if feasible.size
            else candidates[:1]
        )

        idx = np.clip(
            task_candidates,
            0,
            len(workload) - 1,
        )

        # Start with observed queue values.
        queue_signal = observed_queue[idx].copy()

        # Replace them with the forecast for this decision origin.
        if policy == "predictive_carbon_aware":
            queue_signal = _queue_forecast_for_origin(
                predicted_queue_forecasts,
                origin,
                task_candidates,
                queue_signal,
            )

        carbon_score = _normalise(carbon[idx])
        price_score = _normalise(price[idx])
        queue_score = _normalise(queue_signal)

        delay = np.maximum(
            0.0,
            task_candidates - current_time,
        )

        slack_now = max(
            0.0,
            deadline - (current_time + duration),
        )

        urgency = 1.0 / (1.0 + slack_now)

        # Infeasible tasks are explicitly penalized.
        infeasible_penalty = (
            1000.0
            if not feasible.size
            else 0.0
        )

        score = (
            carbon_weight * carbon_score
            + price_weight * price_score
            + congestion_weight * queue_score
            + delay_penalty * delay
            + deadline_weight * (1.0 - urgency)
            + infeasible_penalty
        )

        pos = int(np.argmin(score))
        start = float(task_candidates[pos])

        candidate = (
            float(score[pos]),
            start,
            float(task["deadline_hour"]),
            float(task["arrival_hour"]),
            str(task["task_id"]),
        )

        if best is None or candidate < best:
            best = candidate

    return best[4], best[1]
