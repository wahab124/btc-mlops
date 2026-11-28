import json
import os
import sys
import time
from datetime import datetime, timedelta

import joblib
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from src.train_forecast import forecast  # noqa: E402

app = Flask(__name__)
START_TIME = time.time()
STATE = {"model": None, "history": None, "metrics": None, "version": None}


def model_dir():
    return os.getenv("MODEL_DIR", "models")


def load_model():
    """(Re)load model artifacts from disk. Returns True on success."""
    d = model_dir()
    try:
        model = joblib.load(os.path.join(d, "model.joblib"))
        with open(os.path.join(d, "history.json")) as f:
            history = json.load(f)
        with open(os.path.join(d, "metrics.json")) as f:
            metrics = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return False
    STATE.update(
        model=model, history=history, metrics=metrics, version=metrics["version"]
    )
    return True


load_model()


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    app.logger.exception("Unhandled error")
    return jsonify(error="internal server error"), 500


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        uptime_seconds=round(time.time() - START_TIME, 1),
        model_version=STATE["version"],
        model_loaded=STATE["model"] is not None,
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return jsonify(error="JSON body must be an object"), 400

    days = payload.get("forecast_days", 7)
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 30:
        return jsonify(error="forecast_days must be an integer between 1 and 30"), 400

    history = payload.get("history")
    if history is not None:
        ok = isinstance(history, list) and len(history) >= 30
        ok = ok and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
            for x in history
        )
        if not ok:
            return jsonify(error="history must be a list of >=30 positive numbers"), 400

    if STATE["model"] is None and not load_model():
        return jsonify(error="model not available"), 503

    if history is not None:
        start = datetime.utcnow().date()
    else:
        history = STATE["history"]["closes"]
        start = datetime.strptime(STATE["history"]["last_date"], "%Y-%m-%d").date()

    preds = forecast(STATE["model"], history, days)
    return jsonify(
        model_version=STATE["version"],
        forecast=[
            {
                "date": (start + timedelta(days=i + 1)).isoformat(),
                "predicted_close": round(p, 2),
            }
            for i, p in enumerate(preds)
        ],
    )


@app.get("/metrics")
def metrics():
    if STATE["metrics"] is None and not load_model():
        return jsonify(error="metrics not available"), 503
    return jsonify(STATE["metrics"])


@app.post("/reload")
def reload_model():
    if not load_model():
        return jsonify(error="could not load model artifacts"), 503
    return jsonify(status="reloaded", model_version=STATE["version"])
