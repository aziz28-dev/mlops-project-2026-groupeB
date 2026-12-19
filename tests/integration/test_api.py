from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas import EXAMPLE_CLIENT


@pytest.fixture
def client(model_file: Path) -> Iterator[TestClient]:
    # « with » déclenche le lifespan : le modèle factice est chargé comme au vrai démarrage
    with TestClient(create_app(model_path=model_file)) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_path=tmp_path / "absent.joblib")) as c:
        yield c


def test_health_ok_when_model_loaded(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_type": "LogisticRegression"}


def test_health_503_when_model_missing(client_without_model: TestClient):
    r = client_without_model.get("/health")
    assert r.status_code == 503
    assert r.json()["model_loaded"] is False


def test_predict_returns_probability_decision_threshold(client: TestClient):
    r = client.post("/predict", json=EXAMPLE_CLIENT)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"probability", "decision", "threshold"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] == ("yes" if body["probability"] >= body["threshold"] else "no")


def test_predict_503_when_model_missing(client_without_model: TestClient):
    r = client_without_model.post("/predict", json=EXAMPLE_CLIENT)
    assert r.status_code == 503
    assert "dvc repro" in r.json()["detail"]


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"duration": 261}, "duration"),
        ({"job": "astronaut"}, "job"),
        ({"age": "quarante"}, "age"),
    ],
)
def test_predict_422_on_invalid_input(client: TestClient, changes: dict, field: str):
    r = client.post("/predict", json={**EXAMPLE_CLIENT, **changes})
    assert r.status_code == 422
    assert field in {str(e["loc"][-1]) for e in r.json()["detail"]}


def test_swagger_and_openapi_are_served(client: TestClient):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict"} <= set(schema["paths"])
