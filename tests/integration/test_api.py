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
    assert {"/health", "/predict", "/predict/batch"} <= set(schema["paths"])


def test_batch_returns_one_answer_per_client_in_order(client: TestClient):
    ages = [25, 40, 60, 80]
    batch = {"clients": [{**EXAMPLE_CLIENT, "age": a} for a in ages]}
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == len(ages)

    # même résultat qu'un appel /predict par client, dans le même ordre
    for age, pred in zip(ages, preds, strict=True):
        single = client.post("/predict", json={**EXAMPLE_CLIENT, "age": age}).json()
        assert pred == single


def test_batch_422_on_empty_list(client: TestClient):
    r = client.post("/predict/batch", json={"clients": []})
    assert r.status_code == 422


def test_batch_422_points_to_the_invalid_client(client: TestClient):
    batch = {"clients": [EXAMPLE_CLIENT, {**EXAMPLE_CLIENT, "job": "astronaut"}]}
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 422
    # l'erreur désigne le 2e client (index 1) et le champ fautif
    assert [e["loc"] for e in r.json()["detail"]] == [["body", "clients", 1, "job"]]


def test_batch_503_when_model_missing(client_without_model: TestClient):
    r = client_without_model.post("/predict/batch", json={"clients": [EXAMPLE_CLIENT]})
    assert r.status_code == 503
