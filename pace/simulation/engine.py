import pandas as pd
from pace.scheduler.policies import schedule_tasks

def run_simulation(tasks, workload, policy, config=None, predicted_arrivals=None, predictor_energy_kwh=0.0):
    schedule = schedule_tasks(tasks, workload, policy, config, predicted_arrivals)
    total_energy = float(schedule["energy_kwh"].sum())
    total_carbon = float(schedule["carbon_g"].sum())
    total_cost = float(schedule["electricity_cost"].sum())
    job_finish = schedule.groupby("job_id")["finish_hour"].max()
    job_arrival = tasks.groupby("job_id")["arrival_hour"].min()
    joined = pd.concat([job_finish.rename("finish"), job_arrival.rename("arrival")], axis=1).dropna()
    jct = joined["finish"] - joined["arrival"]
    metrics = {
        "policy": policy, "tasks": int(len(schedule)), "jobs": int(schedule["job_id"].nunique()),
        "data_center_energy_kwh": total_energy, "data_center_carbon_g": total_carbon,
        "predictor_energy_kwh_estimate": float(predictor_energy_kwh),
        "net_carbon_g_including_predictor_estimate": total_carbon,
        "electricity_cost": total_cost, "makespan_hours": float(schedule["finish_hour"].max()-schedule["start_hour"].min()) if len(schedule) else 0,
        "average_job_completion_hours": float(jct.mean()) if len(jct) else 0,
        "deadline_violations": int(schedule["deadline_missed"].sum()),
        "average_wait_hours": float(schedule["wait_hours"].mean()) if len(schedule) else 0
    }
    # Predictor electricity is reported separately and converted to carbon with the workload's mean intensity.
    mean_carbon = float(workload["carbon_intensity"].mean())
    metrics["net_carbon_g_including_predictor_estimate"] = total_carbon + predictor_energy_kwh*mean_carbon
    return schedule, metrics
