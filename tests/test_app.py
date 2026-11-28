import numpy as np
import pytest

import app as app_module
from src.train_forecast import fit_model
import joblib
import json


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    close = 30000 * np.cumprod(1 + rng.normal(0, 0.02, 250))
    joblib.dump(fit_model(close), tmp_path / "model.joblib")
    (tmp_path / "history.json").write_text(
        json.dumps({"last_date": "2025-01-01", "closes": close[-60:].tolist()})
    )
    (tmp_path / "metrics.json").write_text(
        json.dumps({"version": "test1", "mae": 1.0, "rmse": 2.0, "mape": 3.0})
    )
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    assert app_module.load_model()
    return app_module.app.test_client()


@pytest.fixture
def client_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    app_module.STATE.update(model=None, history=None, metrics=None, version=None)
    return app_module.app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"
    assert r.get_json()["model_version"] == "test1"


def test_predict_default_7_days(client):
    r = client.post("/predict")
    assert r.status_code == 200
    fc = r.get_json()["forecast"]
    assert len(fc) == 7
    assert fc[0]["date"] == "2025-01-02"


def test_predict_custom_days(client):
    r = client.post("/predict", json={"forecast_days": 3})
    assert len(r.get_json()["forecast"]) == 3


def test_predict_custom_history(client):
    r = client.post("/predict", json={"history": [100.0 + i for i in range(40)]})
    assert r.status_code == 200


def test_predict_bad_days(client):
    assert client.post("/predict", json={"forecast_days": 99}).status_code == 400
    assert client.post("/predict", json={"forecast_days": "x"}).status_code == 400


def test_predict_bad_body(client):
    assert client.post("/predict", json=[1, 2, 3]).status_code == 400
    assert client.post("/predict", json={"history": [1, 2]}).status_code == 400


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.get_json()["mape"] == 3.0


def test_no_model_returns_503(client_no_model):
    assert client_no_model.post("/predict").status_code == 503


def test_unknown_route_is_json_404(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert "error" in r.get_json()
