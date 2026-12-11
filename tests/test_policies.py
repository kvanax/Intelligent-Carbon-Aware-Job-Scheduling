
import numpy as np
import pandas as pd
import pytest

from pace.scheduler.policies import choose_dispatch


def make_workload():
    return pd.DataFrame({
        "carbon_intensity": [500, 400, 100, 300, 200],
        "electricity_price": [0.10, 0.10, 0.10, 0.10, 0.10],
        "queue_length": [5, 5, 5, 5, 5],
    })


def make_task(task_id="T1", arrival=0, duration=1, deadline=10):
    return {
        "task_id": task_id,
        "job_id": "J1",
        "arrival_hour": arrival,
        "duration_hours": duration,
        "deadline_hour": deadline,
    }


def test_fifo_selects_earliest_arrival_then_task_id():
    tasks = [
        make_task("T2", arrival=0),
        make_task("T1", arrival=0),
        make_task("T3", arrival=1),
    ]

    result = choose_dispatch(
        tasks, make_workload(), 0, {}, "fifo"
    )

    assert result == ("T1", 0.0)


def test_carbon_aware_selects_low_carbon_candidate():
    workload = make_workload()
    task = make_task()

    config = {
        "scheduling_horizon_hours": 2,
        "carbon_weight": 1.0,
        "price_weight": 0.0,
        "congestion_weight": 0.0,
        "deadline_weight": 0.0,
        "delay_penalty": 0.0,
    }

    result = choose_dispatch(
        [task], workload, 0, config, "carbon_aware"
    )

    assert result == ("T1", 2.0)


def test_predictive_policy_uses_origin_specific_queue_forecast():
    workload = make_workload()
    task = make_task()

    config = {
        "scheduling_horizon_hours": 2,
        "carbon_weight": 0.0,
        "price_weight": 0.0,
        "congestion_weight": 1.0,
        "deadline_weight": 0.0,
        "delay_penalty": 0.0,
    }

    forecasts = {
        0: np.array([10.0, 0.0, 0.0])
    }

    result = choose_dispatch(
        [task],
        workload,
        0,
        config,
        "predictive_carbon_aware",
        predicted_queue_forecasts=forecasts,
    )

    assert result == ("T1", 2.0)


def test_predictive_policy_handles_missing_forecast_origin():
    workload = make_workload()
    task = make_task()

    result = choose_dispatch(
        [task],
        workload,
        0,
        {"scheduling_horizon_hours": 2},
        "predictive_carbon_aware",
        predicted_queue_forecasts={},
    )

    assert result is not None
    assert result[0] == "T1"


def test_deadline_infeasible_task_is_not_delayed_for_carbon():
    workload = make_workload()
    task = make_task(duration=2, deadline=1)

    config = {
        "scheduling_horizon_hours": 2,
        "carbon_weight": 1.0,
        "price_weight": 0.0,
        "congestion_weight": 0.0,
        "deadline_weight": 0.0,
        "delay_penalty": 0.0,
    }

    result = choose_dispatch(
        [task], workload, 0, config, "carbon_aware"
    )

    assert result == ("T1", 0.0)


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="policy must be"):
        choose_dispatch(
            [make_task()],
            make_workload(),
            0,
            {},
            "unknown_policy",
        )
