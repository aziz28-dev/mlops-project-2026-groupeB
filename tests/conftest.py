"""Fixtures partagées : petites données factices, sans réseau ni vrai dataset (CI-friendly)."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from bankmlops.config import load_params
from bankmlops.data.validate import EXPECTED_COLUMNS
from bankmlops.features.build import feature_columns
from bankmlops.training.train import build_pipeline, split_xy


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Quatre lignes au format exact de bank-additional-full.csv."""
    rows = [
        [56, "housemaid", "married", "basic.4y", "no", "no", "no", "telephone", "may", "mon",
         261, 1, 999, 0, "nonexistent", 1.1, 93.994, -36.4, 4.857, 5191.0, "no"],
        [37, "services", "married", "high.school", "no", "yes", "no", "telephone", "may", "mon",
         226, 1, 999, 0, "nonexistent", 1.1, 93.994, -36.4, 4.857, 5191.0, "no"],
        [40, "admin.", "single", "unknown", "unknown", "no", "no", "cellular", "nov", "fri",
         139, 2, 6, 1, "success", -1.1, 94.767, -50.8, 1.028, 4963.6, "yes"],
        [74, "retired", "married", "professional.course", "no", "yes", "no", "cellular", "nov",
         "fri", 239, 3, 999, 1, "failure", -1.1, 94.767, -50.8, 1.028, 4963.6, "no"],
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


@pytest.fixture
def synthetic_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """200 lignes factices au format brut, 25 % de « yes » (assez pour stratifier et entraîner)."""
    rng = np.random.default_rng(0)
    df = raw_df.sample(n=200, replace=True, random_state=0).reset_index(drop=True)
    df["age"] = rng.integers(18, 90, size=len(df))
    df["campaign"] = rng.integers(1, 10, size=len(df))
    df["euribor3m"] = rng.uniform(0.6, 5.0, size=len(df))
    df["y"] = np.where(np.arange(len(df)) % 4 == 0, "yes", "no")
    return df


@pytest.fixture
def model_file(tmp_path: Path, synthetic_df: pd.DataFrame) -> Path:
    """Petit pipeline LogReg entraîné sur ``synthetic_df`` et exporté comme ``models/model.joblib``.

    Remplace le vrai modèle (absent en CI, car produit par ``dvc repro``) dans les tests d'inférence
    et de l'API.
    """
    params = load_params()
    numeric, categorical = feature_columns(params["data"]["drop_columns"])
    pipeline = build_pipeline("logreg", {"max_iter": 1000}, 0, numeric, categorical)
    X, y = split_xy(synthetic_df, numeric + categorical, "y", "yes")
    pipeline.fit(X, y)

    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    return path


@pytest.fixture
def test_params() -> dict:
    """Paramètres réels du projet, réduits pour des tests rapides."""
    params = load_params()
    params["train"]["models_enabled"] = ["logreg", "random_forest", "xgboost"]
    params["train"]["models"]["random_forest"]["n_estimators"] = 10
    params["train"]["models"]["xgboost"]["n_estimators"] = 10
    return params


@pytest.fixture(scope="session")
def prefect_server():
    """Serveur Prefect temporaire local (base SQLite jetable), démarré une fois pour la session.

    Sans réseau : il écoute sur 127.0.0.1 et ne touche pas à ``~/.prefect``.
    """
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield
