import numpy as np
import pandas as pd
import pytest
from pace.data.features import FEATURES, fit_feature_scaler, make_sequences


def frame(n=40):
    data = {name: np.arange(n, dtype=float) for name in FEATURES}
    data["queue_length"] = np.arange(n, dtype=float) * 2
    return pd.DataFrame(data)


def test_scaler_uses_only_requested_training_prefix():
    f = frame()
    means, stds = fit_feature_scaler(f, 20)
    assert means[0] == pytest.approx(np.mean(np.arange(20)))
    changed = f.copy()
    changed.loc[20:, FEATURES] = 100000
    means_changed, _ = fit_feature_scaler(changed, 20)
    np.testing.assert_allclose(means, means_changed)


def test_make_sequences_requires_explicit_training_scaler():
    with pytest.raises(ValueError, match="training-only"):
        make_sequences(frame(), sequence_length=5)


def test_default_target_is_queue_length_and_shapes_are_valid():
    f = frame()
    means, stds = fit_feature_scaler(f, 25)
    X, y, _, _ = make_sequences(f, 5, means=means, stds=stds)
    assert X.shape == (35, 5, len(FEATURES))
    assert y[0] == pytest.approx(10.0)



def test_rolling_forecast_for_an_origin_ignores_future_observations():
    import torch
    from pace.data.features import build_rolling_forecasts

    class ConstantQueueModel(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0],), 7.0)

    original = frame(40)
    changed = original.copy()
    changed.loc[30:, FEATURES] = 999999.0
    means, stds = fit_feature_scaler(original, 25)
    a = build_rolling_forecasts(ConstantQueueModel(), original, 5, means, stds, horizon=3)
    b = build_rolling_forecasts(ConstantQueueModel(), changed, 5, means, stds, horizon=3)
    np.testing.assert_allclose(a[25], b[25])
