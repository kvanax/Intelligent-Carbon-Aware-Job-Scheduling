import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def forecast_metrics(actual, predicted):
    actual = np.asarray(actual); predicted = np.asarray(predicted)
    denom = np.sum(np.abs(actual))
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "wape": float(np.sum(np.abs(actual-predicted))/denom) if denom else 0.0}

def relative_change(baseline, candidate):
    if baseline == 0: return None
    return float((candidate-baseline)/abs(baseline)*100)
