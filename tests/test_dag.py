import pandas as pd
import pytest
from pace.scheduler.dag import build_dag, topological_tasks


def make_tasks(parents):
    rows = []
    for task_id, parent in parents:
        rows.append({"task_id": task_id, "job_id": "j", "parents": parent,
                     "arrival_hour": 0, "duration_hours": 1, "cpu_cores": 1,
                     "memory_gb": 1, "deadline_hour": 5})
    return pd.DataFrame(rows)


def test_build_dag_adds_dependency_edge():
    graph = build_dag(make_tasks([("a", ""), ("b", "a")]))
    assert graph.has_edge("a", "b")


def test_topological_order_places_parent_before_child():
    graph = build_dag(make_tasks([("a", ""), ("b", "a")]))
    order = topological_tasks(graph)
    assert order.index("a") < order.index("b")


def test_missing_parent_is_rejected():
    with pytest.raises(ValueError, match="Missing parent"):
        build_dag(make_tasks([("a", "missing")]))


def test_circular_dependency_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        build_dag(make_tasks([("a", "b"), ("b", "a")]))


def test_self_dependency_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        build_dag(make_tasks([("a", "a")]))
