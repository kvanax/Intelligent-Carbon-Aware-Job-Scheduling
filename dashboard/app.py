from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PACE | Carbon-Aware Scheduling",
    page_icon="🌱",
    layout="wide",
)

st.title("PACE | Predictive Adaptive Carbon-Efficient Scheduler")
st.caption(
    "Research prototype • Synthetic workloads • Simulated data-center energy "
    "and carbon estimates"
)

RESULTS = Path("results")
comparison_path = RESULTS / "comparison.csv"

if not comparison_path.exists():
    st.warning("No experiment results found. Run `python run_pipeline.py` first.")
    st.stop()

comparison = pd.read_csv(comparison_path)

required = {
    "policy",
    "data_center_energy_kwh",
    "data_center_carbon_g",
    "net_carbon_g_including_predictor_estimate",
    "electricity_cost",
    "makespan_hours",
    "average_job_completion_hours",
    "deadline_violations",
    "average_wait_hours",
}
missing = required.difference(comparison.columns)
if missing:
    st.error(f"The comparison file is missing columns: {', '.join(sorted(missing))}")
    st.stop()

policy_labels = {
    "fifo": "FIFO",
    "carbon_aware": "Carbon-aware",
    "predictive_carbon_aware": "Predictive carbon-aware",
}
comparison["Policy"] = comparison["policy"].map(policy_labels).fillna(comparison["policy"])

fifo_rows = comparison[comparison["policy"] == "fifo"]
if fifo_rows.empty:
    st.error("The results do not contain the FIFO baseline.")
    st.stop()

baseline = fifo_rows.iloc[0]
best_carbon_row = comparison.loc[comparison["net_carbon_g_including_predictor_estimate"].idxmin()]
best_cost_row = comparison.loc[comparison["electricity_cost"].idxmin()]
best_deadline_row = comparison.loc[comparison["deadline_violations"].idxmin()]

def reduction_percent(reference, candidate):
    if reference == 0:
        return None
    return (reference - candidate) / abs(reference) * 100

carbon_reduction = reduction_percent(
    float(baseline["net_carbon_g_including_predictor_estimate"]),
    float(best_carbon_row["net_carbon_g_including_predictor_estimate"]),
)

st.subheader("Experiment overview")
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Lowest estimated net carbon",
    f"{best_carbon_row['net_carbon_g_including_predictor_estimate']:,.2f} g",
    f"{best_carbon_row['Policy']}",
)
k2.metric(
    "Carbon reduction vs FIFO",
    f"{carbon_reduction:.2f}%" if carbon_reduction is not None else "N/A",
    "Based on current synthetic run",
)
k3.metric(
    "Lowest electricity cost",
    f"{best_cost_row['electricity_cost']:,.2f}",
    f"{best_cost_row['Policy']}",
)
k4.metric(
    "Fewest deadline violations",
    f"{int(best_deadline_row['deadline_violations'])}",
    f"{best_deadline_row['Policy']}",
)

st.info(
    "Interpretation note: these are synthetic simulation results. The current "
    "simulator uses a fixed energy-per-CPU-hour coefficient, so equal energy "
    "totals across policies are expected. Carbon and cost vary because the "
    "scheduled tasks are assigned different time-varying grid intensity and "
    "electricity-price values."
)

st.subheader("Policy comparison")
display_columns = {
    "Policy": "Policy",
    "tasks": "Tasks",
    "jobs": "Jobs",
    "data_center_energy_kwh": "Data-center energy (kWh)",
    "data_center_carbon_g": "Data-center carbon (g)",
    "predictor_energy_kwh_estimate": "Predictor energy estimate (kWh)",
    "net_carbon_g_including_predictor_estimate": "Estimated net carbon (g)",
    "electricity_cost": "Electricity cost",
    "makespan_hours": "Makespan (h)",
    "average_job_completion_hours": "Average job completion (h)",
    "deadline_violations": "Deadline violations",
    "average_wait_hours": "Average wait (h)",
}
available_display = [c for c in display_columns if c in comparison.columns]
table = comparison[available_display].rename(columns=display_columns)
st.dataframe(table, use_container_width=True, hide_index=True)

st.subheader("Carbon emissions by scheduling policy")
carbon_plot = comparison[["Policy", "data_center_carbon_g"]].rename(
    columns={"data_center_carbon_g": "Data-center carbon (gCO₂e)"}
).set_index("Policy")
st.bar_chart(carbon_plot, use_container_width=True)

st.subheader("Electricity cost by scheduling policy")
cost_plot = comparison[["Policy", "electricity_cost"]].rename(
    columns={"electricity_cost": "Electricity cost"}
).set_index("Policy")
st.bar_chart(cost_plot, use_container_width=True)

st.subheader("Execution and deadline trade-offs")
tradeoff_cols = [
    "Policy",
    "average_job_completion_hours",
    "makespan_hours",
    "deadline_violations",
    "average_wait_hours",
]
tradeoff = comparison[tradeoff_cols].set_index("Policy")
st.dataframe(
    tradeoff.rename(
        columns={
            "average_job_completion_hours": "Average job completion (h)",
            "makespan_hours": "Makespan (h)",
            "deadline_violations": "Deadline violations",
            "average_wait_hours": "Average wait (h)",
        }
    ),
    use_container_width=True,
)

st.divider()
st.subheader("Inspect individual task schedules")
schedule_options = {
    "FIFO": RESULTS / "schedule_fifo.csv",
    "Carbon-aware": RESULTS / "schedule_carbon_aware.csv",
    "Predictive carbon-aware": RESULTS / "schedule_predictive_carbon_aware.csv",
}
selected_schedule = st.selectbox("Choose a scheduling policy", list(schedule_options))
schedule_path = schedule_options[selected_schedule]

if schedule_path.exists():
    schedule = pd.read_csv(schedule_path)
    st.caption(f"{len(schedule):,} scheduled tasks")
    if "job_id" in schedule.columns:
        jobs = ["All jobs"] + sorted(schedule["job_id"].dropna().unique().tolist())
        selected_job = st.selectbox("Filter by job", jobs)
        if selected_job != "All jobs":
            schedule = schedule[schedule["job_id"] == selected_job]
    st.dataframe(schedule, use_container_width=True, hide_index=True, height=420)
else:
    st.warning(f"Schedule file not found: {schedule_path}")

st.divider()
st.subheader("Research limitations and interpretation")
st.markdown(
    """
    - Workload arrivals, task durations, carbon intensity and electricity prices
      are currently synthetic.
    - Data-center energy is calculated from a fixed CPU-hour coefficient; the
      current simulator does not yet model concurrent worker capacity or
      dynamic server power states.
    - Predictor energy is an estimate based on inference wall time and a
      configured CPU wattage. It does not include model training energy.
    - Carbon-aware policies may trade longer waiting or more deadline
      violations for lower estimated emissions. Compare all metrics together.
    - Do not present these prototype outputs as measured real-world savings.
    """
)
