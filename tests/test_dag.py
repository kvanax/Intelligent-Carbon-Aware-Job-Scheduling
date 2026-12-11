import pandas as pd
from pace.scheduler.dag import build_dag

def test_build_dag():
    tasks = pd.DataFrame([
        {"task_id":"a","job_id":"j","parents":"","arrival_hour":0,"duration_hours":1,"cpu_cores":1,"memory_gb":1,"deadline_hour":5},
        {"task_id":"b","job_id":"j","parents":"a","arrival_hour":0,"duration_hours":1,"cpu_cores":1,"memory_gb":1,"deadline_hour":5},
    ])
    graph = build_dag(tasks)
    assert graph.has_edge("a", "b")
