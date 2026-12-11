"""Discrete-event, resource-constrained simulation for PACE."""
from __future__ import annotations
import heapq
import math
import numpy as np
import pandas as pd
from pace.scheduler.dag import build_dag
from pace.scheduler.policies import choose_dispatch

REQUIRED_TASK_COLUMNS = {
    "task_id", "job_id", "arrival_hour", "duration_hours", "cpu_cores",
    "memory_gb", "deadline_hour", "parents"
}
REQUIRED_WORKLOAD_COLUMNS = {"carbon_intensity", "electricity_price", "queue_length"}


def _task_power_watts(task, cfg):
    cpu_fraction = min(1.0, max(0.0, float(task["cpu_cores"]) / float(cfg["worker_cpu_cores"])))
    mem_fraction = min(1.0, max(0.0, float(task["memory_gb"]) / float(cfg["worker_memory_gb"])))
    utilization = 0.8 * cpu_fraction + 0.2 * mem_fraction
    idle, peak = float(cfg["worker_idle_watts"]), float(cfg["worker_peak_watts"])
    return idle + (peak - idle) * utilization ** float(cfg["power_curve_exponent"])


def _integrate_energy(schedule, workload, cfg, makespan):
    """Integrate idle plus task incremental power; never silently extend data."""
    if makespan <= 0:
        return 0.0, 0.0, 0.0
    if makespan > len(workload) + 1e-9:
        raise ValueError(
            f"Simulation makespan ({makespan:.3f}h) exceeds supplied workload horizon "
            f"({len(workload)}h); provide explicit tail records."
        )
    workers, idle = int(cfg["workers"]), float(cfg["worker_idle_watts"])
    energy_total = carbon_total = cost_total = 0.0
    for hour in range(int(math.ceil(makespan))):
        left, right = float(hour), min(float(hour + 1), makespan)
        span = right - left
        if span <= 0:
            continue
        power = workers * idle
        for row in schedule.itertuples(index=False):
            overlap = max(0.0, min(right, row.finish_hour) - max(left, row.start_hour))
            if overlap:
                power += max(0.0, row.active_power_watts - idle)
        energy = power * span / 1000.0
        intensity = float(workload.iloc[hour]["carbon_intensity"])
        price = float(workload.iloc[hour]["electricity_price"])
        energy_total += energy
        carbon_total += energy * intensity
        cost_total += energy * price
    return energy_total, carbon_total, cost_total


def run_simulation(tasks, workload, policy, config=None, predicted_queue_forecasts=None,
                   predictor_energy_kwh=0.0, predicted_arrivals=None):
    if tasks is None or tasks.empty:
        raise ValueError("tasks must contain at least one task")
    if workload is None or workload.empty:
        raise ValueError("workload must contain at least one hourly record")
    missing_t = REQUIRED_TASK_COLUMNS - set(tasks.columns)
    missing_w = REQUIRED_WORKLOAD_COLUMNS - set(workload.columns)
    if missing_t:
        raise ValueError(f"tasks missing columns: {sorted(missing_t)}")
    if missing_w:
        raise ValueError(f"workload missing columns: {sorted(missing_w)}")
    cfg = {
        "workers": 8, "worker_cpu_cores": 16, "worker_memory_gb": 64,
        "worker_idle_watts": 120.0, "worker_peak_watts": 300.0,
        "power_curve_exponent": 1.4, "scheduling_horizon_hours": 12,
        "carbon_weight": 0.55, "price_weight": 0.15,
        "congestion_weight": 0.15, "deadline_weight": 0.15,
        "delay_penalty": 0.04,
    }
    cfg.update(config or {})
    for key in ("workers", "worker_cpu_cores", "worker_memory_gb"):
        if float(cfg[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(cfg["worker_peak_watts"]) < float(cfg["worker_idle_watts"]):
        raise ValueError("worker_peak_watts must be >= worker_idle_watts")
    if predicted_queue_forecasts is None:
        predicted_queue_forecasts = predicted_arrivals

    graph = build_dag(tasks)
    records = tasks.to_dict("records")
    task_map = {str(r["task_id"]): r for r in records}
    if len(task_map) != len(records):
        raise ValueError("task_id values must be unique")
    for row in records:
        if float(row["cpu_cores"]) > float(cfg["worker_cpu_cores"]) or float(row["memory_gb"]) > float(cfg["worker_memory_gb"]):
            raise ValueError(f"Task {row['task_id']} exceeds every worker's CPU or memory capacity")
        if float(row["duration_hours"]) < 0:
            raise ValueError(f"Task {row['task_id']} has a negative duration")
        if float(row["arrival_hour"]) < 0:
            raise ValueError("Task arrival_hour cannot be negative")

    parents = {str(n): {str(p) for p in graph.predecessors(n)} for n in graph.nodes}
    unscheduled, completed = set(task_map), set()
    worker_count = int(cfg["workers"])
    worker_free = [0.0] * worker_count
    events, rows, finish_by_task = [], [], {}
    current = min(float(r["arrival_hour"]) for r in records)

    while unscheduled or events:
        while events and events[0][0] <= current + 1e-10:
            finish, worker_id, task_id = heapq.heappop(events)
            completed.add(task_id)
        ready = [task_map[t] for t in unscheduled
                 if parents[t].issubset(completed)
                 and float(task_map[t]["arrival_hour"]) <= current + 1e-10]
        free_workers = [i for i, free_at in enumerate(worker_free) if free_at <= current + 1e-10]
        dispatched = False
        for worker_id in free_workers:
            if not ready:
                break
            choice = choose_dispatch(
                ready, workload, current, cfg, policy,
                predicted_queue_forecasts=predicted_queue_forecasts
            )
            if choice is None:
                break
            task_id, planned_start = choice
            task = task_map[task_id]
            start = max(current, float(planned_start))
            finish = start + float(task["duration_hours"])
            worker_free[worker_id] = finish
            heapq.heappush(events, (finish, worker_id, task_id))
            rows.append({
                "task_id": task_id, "job_id": task["job_id"], "worker_id": worker_id,
                "start_hour": start, "finish_hour": finish,
                "ready_hour": max(float(task["arrival_hour"]),
                    max([0.0] + [finish_by_task[p] for p in parents[task_id]])),
                "wait_hours": max(0.0, start - float(task["arrival_hour"])),
                "duration_hours": float(task["duration_hours"]),
                "cpu_cores": float(task["cpu_cores"]), "memory_gb": float(task["memory_gb"]),
                "active_power_watts": _task_power_watts(task, cfg),
                "deadline_hour": float(task["deadline_hour"]),
                "deadline_missed": finish > float(task["deadline_hour"]),
                "deadline_feasible_at_dispatch": current + float(task["duration_hours"]) <= float(task["deadline_hour"]),
            })
            finish_by_task[task_id] = finish
            unscheduled.remove(task_id)
            ready = [r for r in ready if str(r["task_id"]) != task_id]
            dispatched = True
        if events:
            next_finish = events[0][0]
            if dispatched:
                current = min(next_finish, min((t for t in worker_free if t > current), default=next_finish))
            else:
                next_arrival = min((float(task_map[t]["arrival_hour"]) for t in unscheduled
                                    if parents[t].issubset(completed)), default=float("inf"))
                current = min(next_finish, next_arrival)
        elif unscheduled:
            next_arrival = min((float(task_map[t]["arrival_hour"]) for t in unscheduled
                                if parents[t].issubset(completed)), default=float("inf"))
            if not math.isfinite(next_arrival):
                raise RuntimeError("Simulation stalled: unresolved dependencies or scheduling deadlock")
            current = max(current, next_arrival)
        else:
            break

    schedule = pd.DataFrame(rows).sort_values(["start_hour", "worker_id", "task_id"]).reset_index(drop=True)
    makespan = float(schedule["finish_hour"].max())
    energy, carbon, cost = _integrate_energy(schedule, workload, cfg, makespan)
    job_finish = schedule.groupby("job_id")["finish_hour"].max()
    job_arrival = tasks.groupby("job_id")["arrival_hour"].min()
    joined = pd.concat([job_finish.rename("finish"), job_arrival.rename("arrival")], axis=1).dropna()
    completion = joined["finish"] - joined["arrival"]
    predictor_energy = max(0.0, float(predictor_energy_kwh))
    mean_intensity = float(workload["carbon_intensity"].mean())
    metrics = {
        "policy": policy, "tasks": int(len(schedule)), "jobs": int(schedule["job_id"].nunique()),
        "workers": worker_count, "data_center_energy_kwh": energy,
        "data_center_carbon_g": carbon,
        "predictor_energy_kwh_estimate": predictor_energy,
        "net_carbon_g_including_predictor_estimate": carbon + predictor_energy * mean_intensity,
        "electricity_cost": cost, "makespan_hours": makespan,
        "average_job_completion_hours": float(completion.mean()),
        "deadline_violations": int(schedule["deadline_missed"].sum()),
        "deadline_infeasible_at_dispatch": int((~schedule["deadline_feasible_at_dispatch"]).sum()),
        "average_wait_hours": float(schedule["wait_hours"].mean()),
        "worker_idle_power_watts_each": float(cfg["worker_idle_watts"]),
        "worker_peak_power_watts_each": float(cfg["worker_peak_watts"]),
    }
    return schedule, metrics
