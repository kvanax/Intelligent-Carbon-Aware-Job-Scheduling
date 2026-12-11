# PACE Phase 2 Corrective Batch

## Scope

This batch addresses the Phase 2 inspection findings concerning time-series
normalization, queue forecasting, deadline-aware dispatch, predictor energy
estimation, and workload-horizon handling.

## Forecasting method

- The supervised target is `queue_length`.
- Input features remain arrivals, CPU utilization, memory utilization,
  queue length, carbon intensity, and electricity price.
- The chronological split is performed before fitting the scaler.
- Scaler statistics are fitted only on rows available to the final training
  input window and are stored in the model checkpoint.
- The forecast matrix is origin-specific. Each origin uses only its historical
  sequence. Queue forecasts are rolled recursively; non-target covariates are
  held at the latest observed values.
- The scheduler uses the forecast row associated with its current decision
  hour. Before enough history exists, observed queue length is used.

## Exogenous scheduling signals

The current synthetic experiment supplies the carbon-intensity and electricity
price time series to the scheduler as known scenario inputs over the planning
window. This is a perfect-foresight assumption for those two exogenous signals,
not a claim that a real scheduler knows future grid conditions. A future study
should replace these scenario inputs with separate carbon and price forecasts.

## Deadline behavior

The carbon-aware policies score candidate start hours using carbon, price,
queue pressure, delay, and deadline urgency. If no candidate can meet a task's
deadline, the scheduler records that the deadline was infeasible at dispatch
and still schedules the task rather than silently dropping it. Actual deadline
misses are reported separately.

## Energy accounting

Training and inference energy are estimates based on assumed CPU power multiplied
by measured wall-clock runtime. The deployed LSTM's training estimate and the
rolling inference estimate are attributed to predictive scheduling. GRU training
energy is reported separately as experiment/model-comparison overhead. These are
not hardware telemetry measurements.

## Workload horizon

The synthetic generator creates an explicit tail period (default 48 hours)
beyond the job-arrival observation period. The simulator raises an error if
makespan exceeds the supplied workload rows; it no longer silently holds the
last carbon and price values beyond the data horizon.

## Limitations

- The generated queue length remains a synthetic proxy derived from arrivals
  and noise, not a queue reconstructed from actual task execution events.
- The future carbon and electricity-price trajectories are supplied as known
  scenario inputs during scheduling.
- CPU power is an assumed constant used for energy estimation.
- Results from this synthetic workload must not be presented as measured
  real-world data-center savings.


## Corrective batch verification (model-side environment)

The source batch was exercised in an isolated working directory using the
repository's unchanged `pace/models/network.py` and `pace/config.py` support
modules.

- Automated tests: 27 passed after adding the data-generation reproducibility test.
- Python compilation: passed.
- Full `python run_pipeline.py`: completed successfully.
- `python run_pipeline.py --skip-training`: completed successfully using existing
  model checkpoints and metrics.
- The simulation workload includes a 48-hour explicit tail beyond the 720-hour
  job-arrival period.
- Extending the tail uses a separate random-number stream so the generated task
  dataset for the original observation period remains reproducible.

The definitive full-run result for the final source snapshot (synthetic data,
seed 42, 720-hour observation period plus 48-hour tail):

| Metric | FIFO | Carbon-aware | Predictive carbon-aware |
|---|---:|---:|---:|
| Tasks | 1,746 | 1,746 | 1,746 |
| Data-center energy (kWh) | 731.874 | 726.742 | 727.702 |
| Data-center carbon (g) | 287,403.354 | 284,988.650 | 285,496.040 |
| Electricity cost | 96.689 | 95.954 | 96.071 |
| Makespan (hours) | 723.034 | 724.790 | 725.790 |
| Deadline violations | 0 | 25 | 13 |
| Average wait (hours) | 0.895 | 4.986 | 4.274 |

Against FIFO, predictive carbon-aware scheduling in this run reduced
data-center energy by approximately 0.57%, carbon by approximately 0.66%,
and electricity cost by approximately 0.64%. It recorded 13 deadline
violations compared with FIFO's zero, so this remains a measurable trade-off.
The carbon-aware policy had 25 deadline violations.

The predictor energy estimate for the predictive run was approximately
0.00002123 kWh. This estimate uses assumed CPU wattage multiplied by measured
wall-clock runtime; it is not hardware telemetry. The GRU training energy is
reported as model-comparison overhead, while the deployed LSTM training and
rolling inference estimates are attributed to predictive scheduling.

The queue-length series remains a synthetic proxy. Carbon intensity and
electricity-price trajectories are supplied as known scenario inputs over
the scheduling horizon; this is a perfect-foresight assumption for those
exogenous signals and must be disclosed in any research presentation.
