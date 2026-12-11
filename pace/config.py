from pathlib import Path
import yaml

DEFAULTS = {
    "project": {"seed": 42},
    "data": {"hours": 720, "jobs": 500, "tasks_per_job_min": 2, "tasks_per_job_max": 5, "output_dir": "data"},
    "model": {"sequence_length": 24, "hidden_size": 32, "epochs": 12, "batch_size": 32, "learning_rate": 0.001, "model_type": "lstm"},
    "simulation": {"workers": 8, "scheduling_horizon_hours": 12, "carbon_weight": 0.65, "price_weight": 0.20, "congestion_weight": 0.15, "delay_penalty": 0.04, "carbon_intensity_g_per_kwh": 420, "energy_kwh_per_cpu_hour": 0.18, "predictor_cpu_watts": 15},
}

def load_config(path="config.yaml"):
    path = Path(path)
    if not path.exists():
        return DEFAULTS
    with path.open("r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    def merge(base, extra):
        out = dict(base)
        for k, v in extra.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(DEFAULTS, user)
