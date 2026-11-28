import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
RAW_PATH = os.path.join(DATA_DIR, "btc_raw.csv")
HORIZON = 7
LAGS = 14
MAPE_THRESHOLD = float(os.getenv("MAPE_THRESHOLD", "20"))


def feature_row(h):
    """Scale-free features from a price history (most recent value last)."""
    last = h[-1]
    lags = h[-LAGS:-1][::-1] / last
    ma7 = h[-7:].mean() / last
    ma30 = h[-30:].mean() / last
    ret = np.diff(h[-8:]) / h[-8:-1]
    return np.concatenate([lags, [ma7, ma30, ret.std()]])


def build_xy(close):
    X, y = [], []
    for i in range(30, len(close)):
        X.append(feature_row(close[:i]))
        y.append(close[i] / close[i - 1])
    return np.array(X), np.array(y)


def fit_model(close):
    X, y = build_xy(close)
    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05)
    return model.fit(X, y)


def forecast(model, history, days=HORIZON):
    h = list(history)
    out = []
    for _ in range(days):
        x = feature_row(np.array(h)).reshape(1, -1)
        p = float(h[-1] * model.predict(x)[0])
        out.append(p)
        h.append(p)
    return out


def main():
    df = pd.read_csv(RAW_PATH, parse_dates=["Date"]).sort_values("Date")
    close = df["Close"].astype(float).values
    if len(close) < 120:
        raise RuntimeError("Not enough data to train")

    # evaluate on the latest 7-day window
    train, test = close[:-HORIZON], close[-HORIZON:]
    preds = np.array(forecast(fit_model(train), train))
    mae = float(np.mean(np.abs(test - preds)))
    rmse = float(np.sqrt(np.mean((test - preds) ** 2)))
    mape = float(np.mean(np.abs((test - preds) / test)) * 100)
    passed = mape <= MAPE_THRESHOLD

    metrics = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "passed": passed,
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    if not passed:
        print("Model failed threshold, not registering.")
        sys.exit(1)

    # retrain on all data and register artifacts
    joblib.dump(fit_model(close), os.path.join(MODEL_DIR, "model.joblib"))
    history = {
        "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "closes": close[-60:].tolist(),
    }
    with open(os.path.join(MODEL_DIR, "history.json"), "w") as f:
        json.dump(history, f)
    print("Model registered.")


if __name__ == "__main__":
    main()
