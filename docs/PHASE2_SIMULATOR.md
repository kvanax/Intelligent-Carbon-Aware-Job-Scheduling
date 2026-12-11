# PACE Phase 2: Resource-Constrained Simulation

This patch replaces the original sequential task-time estimator with a discrete-event worker-pool simulator.

## Files in this patch

- `pace/scheduler/policies.py` — FIFO, carbon-aware, and predictive carbon-aware dispatch decisions.
- `pace/simulation/engine.py` — dependency-aware scheduling, worker assignment, CPU/memory admission checks, and energy/carbon/cost integration.
- `config.yaml` — worker capacities and power-model assumptions.
- `tests/test_simulation.py` — tests for dependencies, concurrency, capacity rejection, policy validation, and predictor-carbon accounting.

## Model assumptions

- Workers are homogeneous and each worker runs at most one task at a time.
- Every worker has the configured CPU-core and memory capacity.
- Tasks are non-preemptive.
- Worker idle power is charged for every provisioned worker over the simulation makespan.
- Active power is estimated with a utilization curve. Utilization is a weighted combination of task CPU and memory demand relative to worker capacity.
- Carbon intensity and electricity price are sampled from the synthetic hourly trace; values beyond the trace use its final observation.
- Carbon-aware scheduling can reserve a worker for a lower-scoring future hourly slot. This is a simplified scheduling heuristic, not an optimizer with a global optimality guarantee.
- All workload and power inputs remain synthetic assumptions until calibrated against measured infrastructure data.

## Apply the patch

Copy the patch's `pace` and `tests` folders into the project, allowing the two listed Python files to be replaced. Replace the root `config.yaml` with the supplied version. Keep your existing `run_pipeline.py`, model files, dashboard, and data generator unchanged.

From the project root, run:

```powershell
python -m pytest -q
python run_pipeline.py
streamlit run dashboard/app.py
```

The existing pipeline interface is preserved. The simulation results will change substantially because worker concurrency, resource limits, and idle/active power are now modeled.

## Important interpretation

This is a more realistic *simulation*, not evidence of real data-center energy savings. Report the power curve, worker count, capacities, and carbon-trace assumptions in any research results. Run multiple random seeds before drawing conclusions.
