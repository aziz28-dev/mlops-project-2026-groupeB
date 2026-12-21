"""Flow de monitoring : les trois scénarios, sur des données factices écrites dans ``tmp_path``.

Ni réseau ni vraies données : ``load_params`` est remplacé pour lire les Parquet factices, et
``retrain`` par un faux qui enregistre ses appels (le vrai écraserait ``models/model.joblib``).
Les résultats réels (0/19, 10/19, 7/19) se vérifient par une exécution locale, pas ici.
"""

from pathlib import Path

import pandas as pd
import pytest

from bankmlops.config import load_params, resolve_path
from bankmlops.features.build import feature_columns
from bankmlops.monitoring.drift_simulator import DriftSimulator
from bankmlops.monitoring.drift_stats import compute_drift
from pipelines import monitoring_flow as mf

PARAMS = load_params()
NUMERIC, CATEGORICAL = feature_columns(PARAMS["data"]["drop_columns"])


@pytest.fixture
def frames(synthetic_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / test de même distribution ; production = mêmes lignes, toutes les variables changées.

    Numériques décalées de +1000, catégorielles remplacées par une modalité nouvelle.
    """
    df = synthetic_df.drop(columns=PARAMS["data"]["drop_columns"])
    production = df.copy()
    production[NUMERIC] = production[NUMERIC] + 1000
    production[CATEGORICAL] = "nouvelle_modalite"
    return {
        "train": df.iloc[::2].reset_index(drop=True),
        "test": df.iloc[1::2].reset_index(drop=True),
        "production": production,
    }


@pytest.fixture
def retrain_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Remplace ``retrain`` : aucun vrai réentraînement, chaque appel est enregistré."""
    calls: list[dict] = []

    def fake_retrain(params, reference, production, **paths):
        calls.append({"reference": reference, "production": production, **paths})
        return {"promoted": True}

    monkeypatch.setattr(mf, "retrain", fake_retrain)
    return calls


@pytest.fixture
def fake_project(
    tmp_path: Path,
    frames: dict[str, pd.DataFrame],
    retrain_calls: list[dict],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, pd.DataFrame]:
    """Parquet factices dans ``tmp_path``, ``data.processed_dir`` redirigé, ``retrain`` factice."""
    for name, frame in frames.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    params = load_params()
    params["data"]["processed_dir"] = str(tmp_path)  # absolu : resolve_path le garde tel quel
    monkeypatch.setattr(mf, "load_params", lambda: params)
    return frames


# ---------------------------------------------------------------- build_batch (sans Prefect)
def test_controle_compares_train_with_test(frames):
    reference, current = mf.build_batch.fn("controle", frames, PARAMS)

    assert reference is frames["train"]
    assert current is frames["test"]


def test_naturel_compares_reference_with_production(frames):
    reference, current = mf.build_batch.fn("naturel", frames, PARAMS)

    assert len(reference) == len(frames["train"]) + len(frames["test"])
    assert current is frames["production"]


def test_simule_shifts_only_the_simulated_columns(frames):
    sim = PARAMS["drift"]["simulation"]

    reference, current = mf.build_batch.fn("simule", frames, PARAMS)

    assert reference is frames["test"]
    assert current.shape == reference.shape
    assert not current["age"].equals(reference["age"])  # colonne simulée
    simulated = sim["numeric_columns"] + sim["categorical_columns"]
    untouched = [c for c in reference.columns if c not in simulated]
    pd.testing.assert_frame_equal(current[untouched], reference[untouched])


# ---------------------------------------------------------------- flow complet (serveur Prefect)
@pytest.mark.usefixtures("prefect_server")
def test_flow_controle_detects_no_drift_and_does_not_retrain(fake_project, retrain_calls):
    result = mf.monitoring_flow("controle")

    assert result["scenario"] == "controle"
    assert result["n_features"] == 19
    assert result["drifted"] is False
    assert result["retraining"] is None
    assert retrain_calls == []


@pytest.mark.usefixtures("prefect_server")
def test_flow_naturel_detects_drift_and_retrains(fake_project, retrain_calls):
    result = mf.monitoring_flow("naturel")

    # Toutes les variables dérivent, y compris les 6 numériques à 2 valeurs distinctes dans les
    # données factices (pdays, previous, …) : psi_numeric donne à chaque valeur fréquente sa propre
    # classe, donc le décalage de +1000 se voit aussi dans le PSI.
    drifted = {c for c, f in result["features"].items() if f["drifted"]}
    assert drifted == set(NUMERIC + CATEGORICAL)
    assert result["n_drifted"] == 19
    assert result["n_features"] == 19
    assert result["drifted"] is True  # 19/19 = 1,00 >= seuil 0,30

    assert result["retraining"] == {"promoted": True}
    assert len(retrain_calls) == 1
    call = retrain_calls[0]
    assert len(call["reference"]) == len(fake_project["train"]) + len(fake_project["test"])
    pd.testing.assert_frame_equal(call["production"], fake_project["production"])
    assert call["model_path"] == resolve_path(PARAMS["train"]["model_path"])
    assert call["metrics_path"] == resolve_path(PARAMS["retraining"]["metrics_path"])


@pytest.mark.usefixtures("prefect_server")
def test_flow_simule_matches_direct_computation(fake_project, retrain_calls):
    sim = PARAMS["drift"]["simulation"]
    test = fake_project["test"]
    simulated = DriftSimulator(
        sim["numeric_columns"], sim["categorical_columns"], PARAMS["seed"]
    ).simulate(test, sim["intensity"])
    expected = compute_drift(test, simulated, NUMERIC, CATEGORICAL, PARAMS["drift"])

    result = mf.monitoring_flow("simule")

    retraining = {"promoted": True} if expected["drifted"] else None
    assert result == {"scenario": "simule", **expected, "retraining": retraining}
    # Le lot simulé déclenche l'alerte, mais le réentraînement se fait sur la vraie production.
    for call in retrain_calls:
        pd.testing.assert_frame_equal(call["production"], fake_project["production"])


@pytest.mark.usefixtures("prefect_server")
def test_flow_rejects_unknown_scenario(fake_project, retrain_calls):
    state = mf.monitoring_flow("inconnu", return_state=True)

    assert state.is_failed()
    assert retrain_calls == []
