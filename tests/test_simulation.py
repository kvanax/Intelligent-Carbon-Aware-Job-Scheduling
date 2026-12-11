import pandas as pd
import pytest
from pace.simulation.engine import run_simulation


def sample_workload():
    return pd.DataFrame({
        "carbon_intensity": [400, 300, 250, 350, 450, 500],
        "electricity_price": [0.15, 0.12, 0.10, 0.13, 0.16, 0.18],
        "queue_length": [2, 3, 2, 4, 3, 2],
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


def test_dependencies_and_concurrent_execution():
    schedule, metrics = run_simulation(sample_tasks(), sample_workload(), "fifo", {
        "workers": 2, "worker_cpu_cores": 4, "worker_memory_gb": 8,
    })
    a = schedule.set_index("task_id").loc["a"]
    b = schedule.set_index("task_id").loc["b"]
    c = schedule.set_index("task_id").loc["c"]
    assert b.start_hour >= a.finish_hour
    assert c.start_hour == 0
    assert a.worker_id != c.worker_id
    assert metrics["tasks"] == 3


def test_worker_capacity_is_enforced():
    tasks = sample_tasks()
    tasks.loc[0, "cpu_cores"] = 8
    with pytest.raises(ValueError, match="exceeds every worker"):
        run_simulation(tasks, sample_workload(), "fifo", {
            "workers": 2, "worker_cpu_cores": 4, "worker_memory_gb": 8,
        })


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="policy"):
        run_simulation(sample_tasks(), sample_workload(), "random")


def test_predictor_energy_is_added_to_net_carbon():
    _, metrics = run_simulation(sample_tasks(), sample_workload(), "fifo", {
        "workers": 2, "worker_cpu_cores": 4, "worker_memory_gb": 8,
    }, predictor_energy_kwh=0.1)
    assert metrics["net_carbon_g_including_predictor_estimate"] > metrics["data_center_carbon_g"]
