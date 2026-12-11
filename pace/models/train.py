"""Chronological LSTM/GRU training with training-only feature scaling."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error

from pace.data.features import FEATURES, fit_feature_scaler, make_sequences
from pace.models.network import SequenceRegressor


def train_model(workload_path="data/raw/workload_timeseries.csv", model_type="lstm",
                sequence_length=24, hidden_size=32, epochs=12, batch_size=32,
                learning_rate=.001, artifact_dir="artifacts", seed=42,
                target="queue_length", train_cpu_watts=45.0):
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    frame = pd.read_csv(workload_path)
    if len(frame) <= sequence_length + 1:
        raise ValueError("Workload is too short for chronological train/test evaluation")
    sample_count = len(frame) - sequence_length
    train_count = int(sample_count * 0.8)
    if train_count < 1 or train_count >= sample_count:
        raise ValueError("Need non-empty chronological training and test partitions")
    # Training targets end at row sequence_length + train_count - 1.
    # Fit only on rows available to the final training input window.
    scaler_end = sequence_length + train_count - 1
    means, stds = fit_feature_scaler(frame, scaler_end)
    X, y, means, stds = make_sequences(
        frame, sequence_length, target=target, means=means, stds=stds
    )
    X_train, X_test = X[:train_count], X[train_count:]
    y_train, y_test = y[:train_count], y[train_count:]
    if len(X_test) == 0:
        raise ValueError("Chronological test partition is empty; increase workload length")
    model = SequenceRegressor(X.shape[-1], hidden_size, model_type).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size, shuffle=False
    )
    started = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    train_seconds = time.perf_counter() - started
    model.eval()
    infer_start = time.perf_counter()
    with torch.no_grad():
        preds = model(torch.tensor(X_test)).numpy()
    test_inference_seconds = time.perf_counter() - infer_start
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    train_energy = train_seconds * float(train_cpu_watts) / 3_600_000.0
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(), "model_type": model_type,
        "hidden_size": hidden_size, "input_size": X.shape[-1],
        "sequence_length": sequence_length, "target": target,
        "features": FEATURES, "means": means.tolist(), "stds": stds.tolist(),
        "scaler_fit_end_exclusive": scaler_end,
    }
    torch.save(checkpoint, out / f"{model_type}_workload_model.pt")
    metrics = {
        "model": model_type, "target": target, "mae": mae, "rmse": rmse,
        "train_seconds": train_seconds,
        "training_cpu_watts_assumption": float(train_cpu_watts),
        "training_energy_kwh_estimate": train_energy,
        "test_inference_seconds": test_inference_seconds,
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
        "chronological_split": True,
        "scaler_fit_end_exclusive": scaler_end,
    }
    (out / f"{model_type}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame({
        f"actual_{target}": y_test, f"predicted_{target}": preds
    }).to_csv(out / f"{model_type}_predictions.csv", index=False)
    return model, metrics


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SequenceRegressor(
        checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["model_type"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
