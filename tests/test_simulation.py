import pandas as pd
import pytest
from pace.simulation.engine import run_simulation, _integrate_energy


def sample_workload(n=12):
    return pd.DataFrame({
        "carbon_intensity": [400, 300, 250, 350, 450, 500] * (n // 6) + [400] * (n % 6),
        "electricity_price": [0.15, 0.12, 0.10, 0.13, 0.16, 0.18] * (n // 6) + [0.15] * (n % 6),
        "queue_length": [2, 3, 2, 4, 3, 2] * (n // 6) + [2] * (n % 6),
    })


def sample_tasks():
    return pd.DataFrame([
        {"task_id": "a", "job_id": "j1", "arrival_hour": 0, "duration_hours": 2,
         "cpu_cores": 2, "memory_gb": 4, "deadline_hour": 8, "parents": ""},
        {"task_id": "b", "job_id": "j1", "arrival_hour": 0, "duration_hours": 1,
         "cpu_cores": 2, "memory_gb": 4, "deadline_hour": 8, "parents": "a"},
        {"task_id": "c", "job_id": "j2", "arrival_hour": 0, "duration_hours": 1,
         "cpu_cores": 2, "memory_gb": 4, "deadline_hour": 8, "parents": ""},
    ])


def cfg():
    return {"workers": 2, "worker_cpu_cores": 4, "worker_memory_gb": 8}


def test_dependencies_and_concurrent_execution():
    schedule, metrics = run_simulation(sample_tasks(), sample_workload(), "fifo", cfg())
    indexed = schedule.set_index("task_id")
    assert indexed.loc["b", "start_hour"] >= indexed.loc["a", "finish_hour"]
    assert indexed.loc["c", "start_hour"] == 0
    assert indexed.loc["a", "worker_id"] != indexed.loc["c", "worker_id"]
    assert metrics["tasks"] == 3


def test_cpu_capacity_is_enforced():
    tasks = sample_tasks()
    tasks.loc[0, "cpu_cores"] = 8
    with pytest.raises(ValueError, match="exceeds every worker"):
        run_simulation(tasks, sample_workload(), "fifo", cfg())


def test_memory_capacity_is_enforced():
    tasks = sample_tasks()
    tasks.loc[0, "memory_gb"] = 16
    with pytest.raises(ValueError, match="exceeds every worker"):
        run_simulation(tasks, sample_workload(), "fifo", cfg())


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="policy"):
        run_simulation(sample_tasks(), sample_workload(), "random", cfg())


def test_predictor_energy_is_added_to_net_carbon():
    _, metrics = run_simulation(sample_tasks(), sample_workload(), "fifo", cfg(),
                                predictor_energy_kwh=0.1)
    assert metrics["net_carbon_g_including_predictor_estimate"] > metrics["data_center_carbon_g"]


def test_deadline_violation_is_recorded():
    tasks = sample_tasks().iloc[[0]].copy()
    tasks["deadline_hour"] = 0.5
    schedule, metrics = run_simulation(tasks, sample_workload(), "fifo", cfg())
    assert bool(schedule.iloc[0]["deadline_missed"])
    assert metrics["deadline_violations"] == 1
    assert metrics["deadline_infeasible_at_dispatch"] == 1


def test_nonpositive_worker_count_is_rejected():
    with pytest.raises(ValueError, match="workers"):
        run_simulation(sample_tasks(), sample_workload(), "fifo", {"workers": 0})


def test_negative_duration_is_rejected():
    tasks = sample_tasks()
    tasks.loc[0, "duration_hours"] = -1
    with pytest.raises(ValueError, match="negative duration"):
        run_simulation(tasks, sample_workload(), "fifo", cfg())


def test_duplicate_task_ids_are_rejected():
    tasks = sample_tasks()
    tasks.loc[1, "task_id"] = tasks.loc[0, "task_id"]
    tasks.loc[1, "parents"] = ""
    with pytest.raises(ValueError, match="unique"):
        run_simulation(tasks, sample_workload(), "fifo", cfg())


def test_workload_horizon_is_not_silently_extended():
    tasks = sample_tasks().iloc[[0]].copy()
    tasks.loc[:, "arrival_hour"] = 5
    tasks.loc[:, "duration_hours"] = 2
    with pytest.raises(ValueError, match="exceeds supplied workload horizon"):
        run_simulation(tasks, sample_workload(n=6), "fifo", cfg())


def test_idle_energy_carbon_and_cost_are_integrated():
    schedule = pd.DataFrame(columns=["start_hour", "finish_hour", "active_power_watts"])
    workload = pd.DataFrame({"carbon_intensity": [400], "electricity_price": [0.15]})
    energy, carbon, cost = _integrate_energy(schedule, workload,
        {"workers": 2, "worker_idle_watts": 120}, 1.0)
    assert energy == pytest.approx(0.24)
    assert carbon == pytest.approx(96.0)
    assert cost == pytest.approx(0.036)
