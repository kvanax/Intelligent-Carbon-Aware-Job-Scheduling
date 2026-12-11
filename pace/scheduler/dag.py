import networkx as nx


def build_dag(tasks):
    graph = nx.DiGraph()
    for row in tasks.to_dict("records"):
        graph.add_node(row["task_id"], **row)
    for row in tasks.to_dict("records"):
        parents = [p for p in str(row.get("parents", "")).split(";") if p]
        for parent in parents:
            if parent not in graph:
                raise ValueError(f"Missing parent task {parent}")
            graph.add_edge(parent, row["task_id"])
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Task dependency graph contains a cycle.")
    return graph


def topological_tasks(graph):
    return list(nx.topological_sort(graph))
