import numpy as np
import pandas as pd

from pace.scheduler.dag import build_dag, topological_tasks


def schedule_tasks(
    tasks,
    workload,
    policy="fifo",
    config=None,
    predicted_arrivals=None,
):
    """
    Schedule DAG tasks using FIFO or carbon-aware placement.

    Policies:
      - fifo: start each task as soon as its dependencies and arrival time allow.
      - carbon_aware: choose a lower-carbon / lower-price slot using observed
        workload signals.
      - predictive_carbon_aware: use predicted arrivals as the congestion signal.

    The workload trace is finite. If a task becomes ready after the final
    trace hour, its scheduling time is retained, while the final available
    carbon/price/congestion observation is used for scoring and accounting.
    """
    if workload is None or len(workload) == 0:
        raise ValueError("workload must contain at least one hourly record.")

    required_workload = {"carbon_intensity", "electricity_price", "queue_length", "arrivals"}
    missing_workload = required_workload.difference(workload.columns)
    if missing_workload:
        raise ValueError(f"workload is missing columns: {sorted(missing_workload)}")

    required_tasks = {
        "task_id", "job_id", "arrival_hour", "duration_hours",
        "cpu_cores", "deadline_hour", "parents"
    }
    missing_tasks = required_tasks.difference(tasks.columns)
    if missing_tasks:
        raise ValueError(f"tasks is missing columns: {sorted(missing_tasks)}")

    cfg = config or {}
    carbon_w = float(cfg.get("carbon_weight", 0.65))
    price_w = float(cfg.get("price_weight", 0.20))
    congestion_w = float(cfg.get("congestion_weight", 0.15))
    horizon = max(0, int(cfg.get("scheduling_horizon_hours", 12)))
    delay_penalty = float(cfg.get("delay_penalty", 0.04))
    energy_factor = float(cfg.get("energy_kwh_per_cpu_hour", 0.18))
    carbon_default = float(cfg.get("carbon_intensity_g_per_kwh", 420.0))

    carbon = workload["carbon_intensity"].to_numpy(dtype=float)
    price = workload["electricity_price"].to_numpy(dtype=float)
    observed_queue = workload["queue_length"].to_numpy(dtype=float)

    if predicted_arrivals is None:
        congestion = observed_queue
    else:
        congestion = np.asarray(predicted_arrivals, dtype=float).reshape(-1)
        if congestion.size == 0:
            congestion = observed_queue.copy()
        elif congestion.size < len(workload):
            congestion = np.pad(
                congestion,
                (0, len(workload) - congestion.size),
                mode="edge",
            )
        else:
            congestion = congestion[:len(workload)]

    graph = build_dag(tasks)
    ordered_task_ids = topological_tasks(graph)
    task_map = tasks.set_index("task_id").to_dict("index")

    finish_times = {}
    scheduled_rows = []
    trace_last_index = len(workload) - 1

    for task_id in ordered_task_ids:
        task = task_map[task_id]
        parents = [
            parent
            for parent in str(task.get("parents", "")).split(";")
            if parent
        ]

        ready_time = max(
            [float(task["arrival_hour"])]
            + [finish_times[parent] for parent in parents]
        )

        duration = max(0.0, float(task["duration_hours"]))
        deadline = float(task["deadline_hour"])

        earliest = max(0, int(np.floor(ready_time)))
        latest = min(
            trace_last_index,
            int(min(deadline - duration, ready_time + horizon)),
        )

        if latest < earliest:
            # No feasible candidate remains inside the trace/horizon.
            # Keep the task's earliest dependency-safe start time.
            candidates = [earliest]
        else:
            candidates = list(range(earliest, latest + 1))

        if policy == "fifo":
            chosen = earliest

        elif policy in {"carbon_aware", "predictive_carbon_aware"}:
            # Candidate times can exceed the finite trace. Clamp only the
            # observation lookup; do not alter the actual chosen start time.
            candidate_indices = np.clip(
                np.asarray(candidates, dtype=int),
                0,
                trace_last_index,
            )

            candidate_carbon = carbon[candidate_indices]
            candidate_price = price[candidate_indices]
            candidate_congestion = congestion[candidate_indices]

            def normalize(values):
                values = np.asarray(values, dtype=float)
                span = float(np.ptp(values))
                if span == 0.0:
                    return np.zeros_like(values)
                return (values - float(values.min())) / span

            score = (
                carbon_w * normalize(candidate_carbon)
                + price_w * normalize(candidate_price)
                + congestion_w * normalize(candidate_congestion)
            )

            waiting_hours = np.asarray(candidates, dtype=float) - ready_time
            score = score + delay_penalty * waiting_hours

            chosen = candidates[int(np.argmin(score))]

        else:
            raise ValueError(
                "Unknown policy. Use 'fifo', 'carbon_aware', "
                "or 'predictive_carbon_aware'."
            )

        # Clamp the data lookup, not the scheduled timestamp.
        lookup_index = min(max(int(chosen), 0), trace_last_index)
        intensity = (
            float(carbon[lookup_index])
            if np.isfinite(carbon[lookup_index])
            else carbon_default
        )
        electricity_price = float(price[lookup_index])
        if not np.isfinite(electricity_price):
            electricity_price = 0.15

        cpu_hours = float(task["cpu_cores"]) * duration
        energy_kwh = cpu_hours * energy_factor
        finish_time = float(chosen) + duration

        finish_times[task_id] = finish_time

        scheduled_rows.append(
            {
                "task_id": task_id,
                "job_id": task["job_id"],
                "start_hour": float(chosen),
                "finish_hour": float(finish_time),
                "ready_hour": float(ready_time),
                "wait_hours": max(0.0, float(chosen) - ready_time),
                "duration_hours": duration,
                "energy_kwh": energy_kwh,
                "carbon_intensity": intensity,
                "carbon_g": energy_kwh * intensity,
                "electricity_cost": energy_kwh * electricity_price,
                "deadline_hour": deadline,
                "deadline_missed": finish_time > deadline,
            }
        )

    return pd.DataFrame(scheduled_rows)
