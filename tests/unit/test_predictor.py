from pathlib import Path

import pandas as pd
import pytest

from bankmlops.config import load_params
from bankmlops.inference.predictor import Prediction, Predictor


@pytest.fixture
def predictor(model_file: Path) -> Predictor:
    return Predictor.from_params(model_path=model_file)


def test_from_params_reads_threshold_and_19_features(predictor: Predictor):
    params = load_params()
    assert predictor.threshold == params["train"]["decision_threshold"]
    assert len(predictor.features) == 19
    assert "duration" not in predictor.features


def test_predict_returns_one_probability_per_row(predictor: Predictor, synthetic_df: pd.DataFrame):
    preds = predictor.predict(synthetic_df.head(5))
    assert len(preds) == 5
    for p in preds:
        assert isinstance(p, Prediction)
        assert 0.0 <= p.probability <= 1.0
        # même règle qu'à l'évaluation : probabilité >= seuil -> "yes"
        assert p.decision == ("yes" if p.probability >= predictor.threshold else "no")


def test_threshold_drives_the_decision(model_file: Path, synthetic_df: pd.DataFrame):
    always_yes = Predictor.from_params(model_path=model_file)
    always_yes.threshold = 0.0
    never_yes = Predictor.from_params(model_path=model_file)
    never_yes.threshold = 1.0 + 1e-9  # impossible via le constructeur : on force pour le test

    rows = synthetic_df.head(10)
    assert {p.decision for p in always_yes.predict(rows)} == {"yes"}
    assert {p.decision for p in never_yes.predict(rows)} == {"no"}


def test_extra_columns_and_column_order_are_ignored(
    predictor: Predictor, synthetic_df: pd.DataFrame
):
    rows = synthetic_df.head(3)  # contient aussi duration et y
    shuffled = rows[list(reversed(rows.columns))]
    assert predictor.predict(rows) == predictor.predict(shuffled)


def test_missing_column_raises(predictor: Predictor, synthetic_df: pd.DataFrame):
    with pytest.raises(ValueError, match="euribor3m"):
        predictor.predict(synthetic_df.head(2).drop(columns=["euribor3m"]))


def test_missing_model_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="dvc repro"):
        Predictor.from_params(model_path=tmp_path / "absent.joblib")


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_threshold_outside_0_1_is_rejected(model_file: Path, threshold: float):
    good = Predictor.from_params(model_path=model_file)
    with pytest.raises(ValueError, match="seuil"):
        Predictor(good.pipeline, threshold, good.features)
