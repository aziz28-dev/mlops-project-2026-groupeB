"""Flow d'entraînement : ordre des étapes, retries d'ingest, arrêt sur échec.

Les ``main()`` des modules sont remplacés par des fonctions factices : ni réseau, ni vraies données.
Prefect tourne sur un serveur temporaire local (base SQLite jetable).
"""

import pytest
from prefect.testing.utilities import prefect_test_harness

from pipelines import training_flow as tf


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Remplace chaque ``main()`` par un enregistreur ; supprime l'attente entre les retries."""
    log: list[str] = []
    for name, module in {
        "ingest": tf.ingest,
        "validate": tf.validate,
        "prepare": tf.prepare,
        "train": tf.train,
    }.items():
        monkeypatch.setattr(module, "main", lambda name=name: log.append(name))
    monkeypatch.setattr(tf, "ingest_task", tf.ingest_task.with_options(retry_delay_seconds=0))
    return log


def test_ingest_task_is_configured_to_retry():
    assert tf.ingest_task.retries == 3
    assert tf.validate_task.retries == 0


def test_flow_runs_the_four_steps_in_order(calls: list[str]):
    tf.training_flow()

    assert calls == ["ingest", "validate", "prepare", "train"]


def test_ingest_failure_is_retried_then_flow_completes(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
):
    attempts = {"n": 0}

    def flaky_ingest() -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("coupure réseau simulée")
        calls.append("ingest")

    monkeypatch.setattr(tf.ingest, "main", flaky_ingest)

    state = tf.training_flow(return_state=True)

    assert state.is_completed()
    assert attempts["n"] == 2  # 1 échec + 1 retry réussi
    assert calls == ["ingest", "validate", "prepare", "train"]


def test_flow_stops_when_ingest_keeps_failing(calls: list[str], monkeypatch: pytest.MonkeyPatch):
    attempts = {"n": 0}

    def broken_ingest() -> None:
        attempts["n"] += 1
        raise ConnectionError("serveur UCI injoignable")

    monkeypatch.setattr(tf.ingest, "main", broken_ingest)

    state = tf.training_flow(return_state=True)

    assert state.is_failed()
    assert attempts["n"] == 4  # 1 essai + 3 retries
    assert calls == []  # validate, prepare et train n'ont pas tourné
