import numpy as np
import pandas as pd

FEATURES = ["arrivals", "cpu_utilization", "memory_utilization", "queue_length", "carbon_intensity", "electricity_price"]

def make_sequences(frame, sequence_length=24, target="arrivals"):
    x = frame[FEATURES].astype(float).to_numpy()
    y = frame[target].astype(float).to_numpy()
    means = x.mean(axis=0)
    stds = x.std(axis=0)
    stds[stds == 0] = 1
    x = (x - means) / stds
    X, Y = [], []
    for i in range(sequence_length, len(frame)):
        X.append(x[i-sequence_length:i])
        Y.append(y[i])
    if not X:
        raise ValueError("Not enough time-series rows for the selected sequence length.")
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32), means, stds
