import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from bankmlops.config import load_params
from bankmlops.features.build import feature_columns
from bankmlops.inference.predictor import Prediction, Predictor
from bankmlops.training.train import build_pipeline, split_xy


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


def _fit_and_dump(pipeline, df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Entraîne ``pipeline`` sur ``df``, l'exporte dans ``path`` et renvoie les features X."""
    numeric, categorical = feature_columns(load_params()["data"]["drop_columns"])
    X, y = split_xy(df, numeric + categorical, "y", "yes")
    pipeline.fit(X, y)
    joblib.dump(pipeline, path)
    return X


@pytest.mark.parametrize(
    ("name", "hyperparams"),
    [("random_forest", {"n_estimators": 20}), ("xgboost", {"n_estimators": 20})],
)
def test_loaded_model_predicts_on_one_thread(
    tmp_path: Path, synthetic_df: pd.DataFrame, name: str, hyperparams: dict
):
    # Un seul client par requête : lancer des threads coûte plus cher que le calcul (latence).
    numeric, categorical = feature_columns(load_params()["data"]["drop_columns"])
    pipeline = build_pipeline(name, hyperparams, 0, numeric, categorical)
    X = _fit_and_dump(pipeline, synthetic_df, tmp_path / "model.joblib")

    predictor = Predictor.from_params(model_path=tmp_path / "model.joblib")

    model = predictor.pipeline[-1]
    assert model.n_jobs == 1
    if name == "xgboost":  # le booster déjà entraîné doit aussi passer à 1 thread
        config = json.loads(model.get_booster().save_config())
        assert config["learner"]["generic_param"]["nthread"] == "1"
    # même modèle, mêmes probabilités : seul le nombre de threads change
    expected = pipeline.predict_proba(X)[:, 1]
    assert [p.probability for p in predictor.predict(synthetic_df)] == pytest.approx(expected)


def test_model_without_n_jobs_still_loads(tmp_path: Path, synthetic_df: pd.DataFrame):
    numeric, categorical = feature_columns(load_params()["data"]["drop_columns"])
    pipeline = build_pipeline("logreg", {}, 0, numeric, categorical)
    pipeline.steps[-1] = ("model", DecisionTreeClassifier(random_state=0))  # pas de n_jobs
    _fit_and_dump(pipeline, synthetic_df, tmp_path / "model.joblib")

    predictor = Predictor.from_params(model_path=tmp_path / "model.joblib")

    assert not hasattr(predictor.pipeline[-1], "n_jobs")
    assert len(predictor.predict(synthetic_df.head(3))) == 3


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_threshold_outside_0_1_is_rejected(model_file: Path, threshold: float):
    good = Predictor.from_params(model_path=model_file)
    with pytest.raises(ValueError, match="seuil"):
        Predictor(good.pipeline, threshold, good.features)
