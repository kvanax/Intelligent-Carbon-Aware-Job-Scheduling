from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pace.data.features import make_sequences
from pace.models.network import SequenceRegressor

def train_model(workload_path="data/raw/workload_timeseries.csv", model_type="lstm",
                sequence_length=24, hidden_size=32, epochs=12, batch_size=32, learning_rate=.001,
                artifact_dir="artifacts", seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    frame = pd.read_csv(workload_path)
    X, y, means, stds = make_sequences(frame, sequence_length)
    split = max(1, int(len(X)*.8))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    if len(X_test) == 0:
        X_test, y_test = X_train[-1:], y_train[-1:]
    device = torch.device("cpu")
    model = SequenceRegressor(X.shape[-1], hidden_size, model_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                        batch_size=batch_size, shuffle=True)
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
    inference_seconds = time.perf_counter() - infer_start
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    out = Path(artifact_dir); out.mkdir(parents=True, exist_ok=True)
    checkpoint = {"state_dict": model.state_dict(), "model_type": model_type, "hidden_size": hidden_size,
                  "input_size": X.shape[-1], "sequence_length": sequence_length,
                  "means": means.tolist(), "stds": stds.tolist()}
    torch.save(checkpoint, out / f"{model_type}_workload_model.pt")
    metrics = {"model": model_type, "mae": mae, "rmse": rmse, "train_seconds": train_seconds,
               "test_inference_seconds": inference_seconds, "test_samples": int(len(y_test))}
    (out / f"{model_type}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_arrivals": y_test, "predicted_arrivals": preds}).to_csv(out / f"{model_type}_predictions.csv", index=False)
    return model, metrics

def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SequenceRegressor(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["model_type"])
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model, checkpoint
