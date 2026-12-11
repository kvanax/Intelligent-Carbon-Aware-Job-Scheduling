
"""Feature preparation and leakage-safe rolling forecasts for PACE."""

import numpy as np
import pandas as pd

FEATURES = [
    "arrivals",
    "cpu_utilization",
    "memory_utilization",
    "queue_length",
    "carbon_intensity",
    "electricity_price",
]


def _validate_frame(frame, target=None):
    """Check that the required columns exist and contain numeric data."""
    required = list(FEATURES)

    if target is not None and target not in required:
        required.append(target)

    missing = [column for column in required if column not in frame.columns]

    if missing:
        raise ValueError(f"Missing required workload columns: {missing}")

    if frame.empty:
        raise ValueError("Workload dataframe cannot be empty")

    values = frame[required].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Workload features contain NaN or infinite values")


def fit_feature_scaler(frame, fit_end):
    """
    Fit feature scaling statistics using only rows before fit_end.

    fit_end is exclusive:
    fit_end=20 means rows 0 through 19 are used.
    """
    _validate_frame(frame)

    if not isinstance(fit_end, (int, np.integer)):
        raise TypeError("fit_end must be an integer")

    if fit_end <= 0 or fit_end > len(frame):
        raise ValueError("fit_end must be between 1 and the dataframe length")

    training_features = frame.iloc[:fit_end][FEATURES].astype(float).to_numpy()

    means = training_features.mean(axis=0)
    stds = training_features.std(axis=0)

    # Avoid division by zero for constant features.
    stds[stds == 0] = 1.0

    return means, stds


def make_sequences(
    frame,
    sequence_length=24,
    target="queue_length",
    means=None,
    stds=None,
):
    """
    Create model input sequences using an explicitly fitted training scaler.

    The target remains in its original units. Only input features are scaled.
    """
    _validate_frame(frame, target)

    if means is None or stds is None:
        raise ValueError(
            "A training-only scaler is required. "
            "Call fit_feature_scaler() on the training prefix first."
        )

    if not isinstance(sequence_length, (int, np.integer)) or sequence_length <= 0:
        raise ValueError("sequence_length must be a positive integer")

    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)

    if means.shape != (len(FEATURES),) or stds.shape != (len(FEATURES),):
        raise ValueError("Scaler means and standard deviations have invalid shapes")

    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("Scaler statistics must be finite")

    if np.any(stds <= 0):
        raise ValueError("Scaler standard deviations must be positive")

    x = frame[FEATURES].astype(float).to_numpy()
    y = frame[target].astype(float).to_numpy()

    scaled_x = (x - means) / stds

    X, Y = [], []

    for i in range(sequence_length, len(frame)):
        X.append(scaled_x[i - sequence_length:i])
        Y.append(y[i])

    if not X:
        raise ValueError(
            "Not enough time-series rows for the selected sequence length."
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32),
        means,
        stds,
    )


def build_rolling_forecasts(
    model,
    frame,
    sequence_length,
    means,
    stds,
    horizon=24,
):
    """
    Generate recursive forecasts at each available forecast origin.

    At each origin:
    - Only historical observations up to that origin are used.
    - Future exogenous features are held at their last observed values.
    - Predicted queue length is fed back into the next forecast step.

    Returns:
        Dictionary mapping each forecast-origin row index to a NumPy
        array containing `horizon` predicted queue-length values.
    """
    import torch

    _validate_frame(frame, target="queue_length")

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")

    if horizon <= 0:
        raise ValueError("horizon must be positive")

    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)

    if means.shape != (len(FEATURES),) or stds.shape != (len(FEATURES),):
        raise ValueError("Scaler means and standard deviations have invalid shapes")

    if np.any(stds <= 0):
        raise ValueError("Scaler standard deviations must be positive")

    observed = frame[FEATURES].astype(float).to_numpy()

    forecasts = {}

    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for origin in range(sequence_length, len(frame)):
                # Use only observations available before this origin.
                history = observed[:origin].copy()

                # Start with the latest observed sequence.
                window = history[-sequence_length:].copy()

                predictions = []

                for _ in range(horizon):
                    scaled_window = (window - means) / stds

                    model_input = torch.tensor(
                        scaled_window[np.newaxis, :, :],
                        dtype=torch.float32,
                    )

                    prediction = model(model_input)

                    predicted_queue = float(
                        prediction.detach().cpu().numpy().reshape(-1)[0]
                    )

                    if not np.isfinite(predicted_queue):
                        raise ValueError(
                            f"Model produced a non-finite forecast at origin {origin}"
                        )

                    predictions.append(predicted_queue)

                    # Future exogenous features are unknown.
                    # Carry forward their most recently observed values.
                    next_row = window[-1].copy()

                    # Feed the predicted queue length into the next step.
                    queue_index = FEATURES.index("queue_length")
                    next_row[queue_index] = predicted_queue

                    window = np.vstack([window[1:], next_row])

                forecasts[origin] = np.asarray(
                    predictions,
                    dtype=np.float32,
                )

    finally:
        model.train(was_training)

    return forecasts
