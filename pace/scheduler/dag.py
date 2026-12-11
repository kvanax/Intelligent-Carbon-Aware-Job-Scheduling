"""DAG construction and validation for task dependencies."""
import networkx as nx


def build_dag(tasks):
    graph = nx.DiGraph()
    records = tasks.to_dict("records")
    task_ids = [str(row["task_id"]) for row in records]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task_id values must be unique")
    for row in records:
        graph.add_node(str(row["task_id"]), **row)
    for row in records:
        child = str(row["task_id"])
        parents = [p.strip() for p in str(row.get("parents", "")).split(";") if p.strip()]
        for parent in parents:
            if parent not in graph:
                raise ValueError(f"Missing parent task {parent}")
            graph.add_edge(parent, child)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Task dependency graph contains a cycle.")
    return graph


def topological_tasks(graph):
    return list(nx.topological_sort(graph))
