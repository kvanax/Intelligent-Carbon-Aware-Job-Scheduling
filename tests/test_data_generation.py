import pandas as pd
from pace.data.generate import generate_dataset


def test_adding_simulation_tail_does_not_change_generated_tasks(tmp_path):
    _, tasks_without_tail = generate_dataset(
        tmp_path / "without_tail", hours=48, n_jobs=20, seed=17, tail_hours=0
    )
    workload_with_tail, tasks_with_tail = generate_dataset(
        tmp_path / "with_tail", hours=48, n_jobs=20, seed=17, tail_hours=12
    )
    pd.testing.assert_frame_equal(tasks_without_tail, tasks_with_tail)
    assert len(workload_with_tail) == 60
