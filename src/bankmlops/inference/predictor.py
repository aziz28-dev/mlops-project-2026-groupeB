"""Chargement du modèle exporté et prédiction (utilisé par l'API, réutilisable par Prefect).

Le modèle est ``models/model.joblib`` (``train.model_path``) : un ``Pipeline`` scikit-learn
complet (prétraitement + modèle) exporté par ``training/train.py`` (décision D3). Il prend un
DataFrame aux noms de colonnes d'origine (``emp.var.rate``…) et ``predict_proba(df)[:, 1]``
donne la probabilité de « yes ».

La règle de décision est la même qu'à l'évaluation (``evaluation/metrics.py``) :
``probabilité >= train.decision_threshold``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from bankmlops.config import load_params, resolve_path
from bankmlops.features.build import feature_columns


@dataclass(frozen=True)
class Prediction:
    """Résultat pour un client.

    Attributes:
        probability: Probabilité estimée que le client souscrive (classe positive).
        decision: Libellé prédit : ``positive_label`` (``"yes"``) si la probabilité atteint
            le seuil, ``"no"`` sinon.
    """

    probability: float
    decision: str


class Predictor:
    """Enveloppe le pipeline entraîné, le seuil et la liste des features attendues."""

    def __init__(
        self,
        pipeline: Pipeline,
        threshold: float,
        features: list[str],
        positive_label: str = "yes",
        negative_label: str = "no",
    ) -> None:
        """Crée un prédicteur à partir d'un pipeline déjà chargé.

        Args:
            pipeline: Pipeline scikit-learn entraîné (prétraitement + modèle).
            threshold: Seuil de décision dans ``[0, 1]``.
            features: Colonnes attendues, dans l'ordre de l'entraînement.
            positive_label: Libellé renvoyé quand la probabilité atteint le seuil.
            negative_label: Libellé renvoyé sinon.

        Raises:
            ValueError: Si le seuil n'est pas dans ``[0, 1]``.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Le seuil doit être dans [0, 1], reçu : {threshold}")
        self.pipeline = pipeline
        self.threshold = threshold
        self.features = features
        self.positive_label = positive_label
        self.negative_label = negative_label

    @classmethod
    def from_params(
        cls, params: dict[str, Any] | None = None, model_path: Path | str | None = None
    ) -> Predictor:
        """Charge le modèle exporté et lit seuil et features dans ``params.yaml``.

        Le modèle chargé prédit sur un seul thread (``n_jobs=1``) quand il a ce réglage.

        Args:
            params: Paramètres du projet. Par défaut, ``params.yaml``.
            model_path: Chemin du modèle. Par défaut, ``train.model_path`` (relatif à la racine).

        Returns:
            Le prédicteur prêt à l'emploi.

        Raises:
            FileNotFoundError: Si le fichier du modèle n'existe pas (lancer ``dvc repro``).
        """
        params = params if params is not None else load_params()
        path = Path(model_path) if model_path is not None else params["train"]["model_path"]
        path = resolve_path(path)  # un chemin absolu reste inchangé
        if not path.is_file():
            raise FileNotFoundError(f"Modèle introuvable : {path} (lancer `dvc repro`)")

        # joblib = pickle : charger un fichier exécute son code. Acceptable seulement parce
        # que model.joblib est produit par notre pipeline (dvc repro), jamais reçu de dehors.
        pipeline = joblib.load(path)
        # Entraîné avec n_jobs=-1 (tous les cœurs). Pour un seul client par requête, lancer les
        # threads coûte plus cher que le calcul : on prédit sur 1 thread. set_params (et non
        # setattr) car XGBoost recopie alors le réglage dans son booster déjà entraîné.
        model = pipeline[-1]
        if hasattr(model, "n_jobs"):
            model.set_params(n_jobs=1)

        numeric, categorical = feature_columns(params["data"]["drop_columns"])
        return cls(
            pipeline=pipeline,
            threshold=float(params["train"]["decision_threshold"]),
            features=numeric + categorical,
            positive_label=params["data"]["positive_label"],
        )

    def predict(self, df: pd.DataFrame) -> list[Prediction]:
        """Prédit pour chaque ligne du DataFrame.

        Les colonnes en trop (``duration``, ``y``…) sont ignorées et l'ordre des colonnes n'a pas
        d'importance : seules les features attendues sont passées au modèle, dans le bon ordre.

        Args:
            df: Une ligne par client, avec les noms de colonnes d'origine.

        Returns:
            Une ``Prediction`` par ligne, dans le même ordre.

        Raises:
            ValueError: S'il manque des colonnes attendues.
        """
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")

        proba = self.pipeline.predict_proba(df[self.features])[:, 1]
        return [
            Prediction(
                probability=float(p),
                decision=self.positive_label if p >= self.threshold else self.negative_label,
            )
            for p in proba
        ]
