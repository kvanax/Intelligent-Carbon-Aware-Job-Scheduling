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
    cpu_capacity = float(cfg["worker_cpu_cores"])
    memory_capacity = float(cfg["worker_memory_gb"])
    cpu_fraction = min(1.0, max(0.0, float(task["cpu_cores"]) / cpu_capacity))
    mem_fraction = min(1.0, max(0.0, float(task["memory_gb"]) / memory_capacity))
    utilization = 0.8 * cpu_fraction + 0.2 * mem_fraction
    idle = float(cfg["worker_idle_watts"])
    peak = float(cfg["worker_peak_watts"])
    exponent = float(cfg["power_curve_exponent"])
    return idle + (peak - idle) * (utilization ** exponent)


def _integrate_energy(schedule, workload, cfg, makespan):
    """Integrate worker idle + active power over hourly intervals."""
    if makespan <= 0:
        return 0.0, 0.0, 0.0
    workers = int(cfg["workers"])
    idle_watts = float(cfg["worker_idle_watts"])
    total_energy = total_carbon = total_cost = 0.0
    for hour in range(max(1, int(math.ceil(makespan)))):
        left, right = float(hour), min(float(hour + 1), makespan)
        span = max(0.0, right - left)
        if span == 0:
            continue
        power = workers * idle_watts
        for row in schedule.itertuples(index=False):
            overlap = max(0.0, min(right, row.finish_hour) - max(left, row.start_hour))
            if overlap > 0:
                power += max(0.0, row.active_power_watts - idle_watts)
        energy = power * span / 1000.0
        idx = min(hour, len(workload) - 1)
        intensity = float(workload.iloc[idx]["carbon_intensity"])
        price = float(workload.iloc[idx]["electricity_price"])
        total_energy += energy
        total_carbon += energy * intensity
        total_cost += energy * price
    return total_energy, total_carbon, total_cost


def run_simulation(tasks, workload, policy, config=None, predicted_arrivals=None, predictor_energy_kwh=0.0):
    """Run FIFO or carbon-aware dispatch on a finite worker pool.

    Each worker executes at most one task at a time. CPU and memory capacities
    are enforced per worker. A task becomes eligible only after every parent
    has completed and its job arrival time has been reached.
    """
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
        "carbon_weight": 0.65, "price_weight": 0.20,
        "congestion_weight": 0.15, "delay_penalty": 0.04,
    }
    cfg.update(config or {})
    for key in ("workers", "worker_cpu_cores", "worker_memory_gb"):
        if float(cfg[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(cfg["worker_peak_watts"]) < float(cfg["worker_idle_watts"]):
        raise ValueError("worker_peak_watts must be >= worker_idle_watts")

    graph = build_dag(tasks)
    records = tasks.to_dict("records")
    task_map = {str(row["task_id"]): row for row in records}
    if len(task_map) != len(records):
        raise ValueError("task_id values must be unique")
    cpu_cap, mem_cap = float(cfg["worker_cpu_cores"]), float(cfg["worker_memory_gb"])
    for row in records:
        if float(row["cpu_cores"]) > cpu_cap or float(row["memory_gb"]) > mem_cap:
            raise ValueError(f"Task {row['task_id']} exceeds every worker's CPU or memory capacity")
        if float(row["duration_hours"]) < 0:
            raise ValueError(f"Task {row['task_id']} has a negative duration")

    parents = {str(node): {str(p) for p in graph.predecessors(node)} for node in graph.nodes}
    unscheduled = set(task_map)
    completed = set()
    worker_count = int(cfg["workers"])
    worker_free = [0.0] * worker_count
    events = []  # (finish, worker_id, task_id)
    rows = []
    finish_by_task = {}
    current = min(0.0, min(float(r["arrival_hour"]) for r in records))

    while unscheduled or events:
        while events and events[0][0] <= current + 1e-10:
            finish, worker_id, task_id = heapq.heappop(events)
            completed.add(task_id)

        ready = [task_map[tid] for tid in unscheduled
                 if parents[tid].issubset(completed)
                 and float(task_map[tid]["arrival_hour"]) <= current + 1e-10]
        free_workers = [i for i, free_at in enumerate(worker_free) if free_at <= current + 1e-10]
        dispatched = False
        for worker_id in free_workers:
            if not ready:
                break
            choice = choose_dispatch(ready, workload, current, cfg, policy, predicted_arrivals)
            if choice is None:
                break
            task_id, planned_start = choice
            task = task_map[task_id]
            start = max(current, float(planned_start))
            finish = start + float(task["duration_hours"])
            worker_free[worker_id] = finish
            heapq.heappush(events, (finish, worker_id, task_id))
            power = _task_power_watts(task, cfg)
            rows.append({
                "task_id": task_id, "job_id": task["job_id"], "worker_id": worker_id,
                "start_hour": start, "finish_hour": finish,
                "ready_hour": max(float(task["arrival_hour"]),
                                   max([0.0] + [finish_by_task[p] for p in parents[task_id]])),
                "wait_hours": max(0.0, start - float(task["arrival_hour"])),
                "duration_hours": float(task["duration_hours"]),
                "cpu_cores": float(task["cpu_cores"]), "memory_gb": float(task["memory_gb"]),
                "active_power_watts": power, "deadline_hour": float(task["deadline_hour"]),
                "deadline_missed": finish > float(task["deadline_hour"]),
            })
            finish_by_task[task_id] = finish
            unscheduled.remove(task_id)
            ready = [r for r in ready if str(r["task_id"]) != task_id]
            dispatched = True

        if events:
            next_finish = events[0][0]
            if dispatched:
                # A future carbon-aware reservation may be the next event.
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
    makespan = float(schedule["finish_hour"].max()) if not schedule.empty else 0.0
    energy, carbon, cost = _integrate_energy(schedule, workload, cfg, makespan)
    job_finish = schedule.groupby("job_id")["finish_hour"].max()
    job_arrival = tasks.groupby("job_id")["arrival_hour"].min()
    joined = pd.concat([job_finish.rename("finish"), job_arrival.rename("arrival")], axis=1).dropna()
    completion = joined["finish"] - joined["arrival"]
    mean_intensity = float(workload["carbon_intensity"].mean())
    predictor_energy = max(0.0, float(predictor_energy_kwh))
    metrics = {
        "policy": policy,
        "tasks": int(len(schedule)),
        "jobs": int(schedule["job_id"].nunique()),
        "workers": worker_count,
        "data_center_energy_kwh": energy,
        "data_center_carbon_g": carbon,
        "predictor_energy_kwh_estimate": predictor_energy,
        "net_carbon_g_including_predictor_estimate": carbon + predictor_energy * mean_intensity,
        "electricity_cost": cost,
        "makespan_hours": makespan,
        "average_job_completion_hours": float(completion.mean()) if len(completion) else 0.0,
        "deadline_violations": int(schedule["deadline_missed"].sum()),
        "average_wait_hours": float(schedule["wait_hours"].mean()) if len(schedule) else 0.0,
        "worker_idle_power_watts_each": float(cfg["worker_idle_watts"]),
        "worker_peak_power_watts_each": float(cfg["worker_peak_watts"]),
    }
    return schedule, metrics
