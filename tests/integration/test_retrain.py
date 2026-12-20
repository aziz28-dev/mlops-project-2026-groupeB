"""Réentraînement : le challenger n'est promu que s'il bat le champion sur les données récentes."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from bankmlops.data.prepare import drop_leakage_columns, temporal_split
from bankmlops.training.retrain import retrain


class FixedProba:
    """Faux champion : renvoie des probabilités choisies à l'avance."""

    def __init__(self, proba: np.ndarray) -> None:
        self.proba = proba

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([1 - self.proba, self.proba])


@pytest.mark.parametrize("champion_is_perfect", [False, True])
def test_challenger_is_promoted_only_if_better(
    synthetic_df: pd.DataFrame, test_params: dict, tmp_path: Path, champion_is_perfect: bool
):
    clean = drop_leakage_columns(synthetic_df, ["duration"])
    reference, production = temporal_split(clean, 0.6)
    _, holdout = temporal_split(production, test_params["retraining"]["recent_ratio"])
    truth = (holdout["y"] == "yes").to_numpy(dtype=float)
    model_path = tmp_path / "model.joblib"
    joblib.dump(FixedProba(truth if champion_is_perfect else 1 - truth), model_path)
    before = model_path.read_bytes()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    summary = retrain(
        test_params,
        reference,
        production,
        tracking_uri=uri,
        model_path=model_path,
        metrics_path=tmp_path / "retraining.json",
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )

    mlf = test_params["mlflow"]
    client = MlflowClient(uri)
    assert summary["n_holdout"] == len(holdout)
    assert not (tmp_path / "candidate.joblib").exists()
    if champion_is_perfect:
        assert summary["promoted"] is False
        assert model_path.read_bytes() == before  # le modèle en service n'a pas bougé
        with pytest.raises(MlflowException):
            client.get_model_version_by_alias(mlf["registered_model_name"], mlf["champion_alias"])
    else:
        assert summary["promoted"] is True
        assert model_path.read_bytes() != before
        assert client.get_model_version_by_alias(
            mlf["registered_model_name"], mlf["champion_alias"]
        )
