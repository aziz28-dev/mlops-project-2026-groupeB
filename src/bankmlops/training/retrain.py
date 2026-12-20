"""Réentraînement déclenché par le drift, avec promotion conditionnelle du modèle.

La production est triée par date. On la coupe en deux, sans mélange :
- ``recent`` : les lignes les plus anciennes, dont on suppose l'issue déjà connue ; elles rejoignent
  la référence pour entraîner les nouveaux modèles ;
- ``holdout`` : les lignes les plus récentes, jamais vues à l'entraînement ni à la sélection ; elles
  départagent le champion en place et le challenger.

Le challenger ne prend l'alias ``@champion`` et ``models/model.joblib`` que s'il fait mieux que le
champion sur ``holdout``. Sinon, le modèle en service ne change pas.

À appeler depuis le ``monitoring_flow`` Prefect quand ``compute_drift(...)["drifted"]`` est vrai.

Usage : ``python -m bankmlops.training.retrain``
"""

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from mlflow import MlflowClient

from bankmlops.config import load_params, resolve_path
from bankmlops.data.prepare import stratified_train_test, temporal_split
from bankmlops.evaluation.metrics import compute_metrics
from bankmlops.features.build import feature_columns
from bankmlops.training.train import run_training, split_xy


def retrain(
    params: dict[str, Any],
    reference: pd.DataFrame,
    production: pd.DataFrame,
    tracking_uri: str,
    model_path: Path,
    metrics_path: Path,
    artifact_location: str | None = None,
) -> dict[str, Any]:
    """Entraîne un challenger sur des données plus récentes et le promeut s'il est meilleur.

    Args:
        params: Contenu de ``params.yaml``.
        reference: Données de référence (train + test).
        production: Données de production étiquetées, triées par date.
        tracking_uri: URI MLflow.
        model_path: Modèle en service (champion), remplacé seulement en cas de promotion.
        metrics_path: Où écrire le résultat de la comparaison (JSON).
        artifact_location: Emplacement des artefacts MLflow si l'expérience doit être créée.

    Returns:
        Le résumé : scores du champion et du challenger sur ``holdout``, et ``promoted``.
    """
    data, train_cfg, mlf = params["data"], params["train"], params["mlflow"]
    selection = train_cfg["selection_metric"]
    champion = joblib.load(model_path)

    recent, holdout = temporal_split(production, params["retraining"]["recent_ratio"])
    train, test = stratified_train_test(
        pd.concat([reference, recent], ignore_index=True),
        data["target"],
        params["split"]["test_size"],
        params["seed"],
    )

    candidate_path = model_path.with_name("candidate.joblib")
    candidate = run_training(
        params,
        train,
        test,
        holdout,
        tracking_uri=tracking_uri,
        model_path=candidate_path,
        metrics_path=metrics_path,
        artifact_location=artifact_location,
        promote=False,
    )
    challenger_scores = candidate["production"]  # ici, « production » = holdout

    numeric, categorical = feature_columns(data["drop_columns"])
    x, y = split_xy(holdout, numeric + categorical, data["target"], data["positive_label"])
    champion_scores = compute_metrics(
        y.to_numpy(), champion.predict_proba(x)[:, 1], train_cfg["decision_threshold"]
    )

    promoted = challenger_scores[selection] > champion_scores[selection]
    if promoted:
        shutil.copyfile(candidate_path, model_path)
        MlflowClient(tracking_uri).set_registered_model_alias(
            mlf["registered_model_name"],
            mlf["champion_alias"],
            str(candidate["registered_version"]),
        )
    candidate_path.unlink()

    summary = {
        "promoted": promoted,
        "selection_metric": selection,
        "n_train": len(train),
        "n_recent": len(recent),
        "n_holdout": len(holdout),
        "holdout_positive_rate": round(float(y.mean()), 4),
        "champion": champion_scores,
        "challenger": {"model": candidate["champion"], **challenger_scores},
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    decision = "challenger promu" if promoted else "champion conservé"
    print(
        f"{selection} sur holdout : champion {champion_scores[selection]:.4f}, "
        f"challenger {challenger_scores[selection]:.4f} → {decision}"
    )
    return summary


def main() -> None:
    """Réentraîne avec les données préparées et les chemins de ``params.yaml``."""
    params = load_params()
    processed = resolve_path(params["data"]["processed_dir"])
    train, test, production = (
        pd.read_parquet(processed / f"{name}.parquet") for name in ("train", "test", "production")
    )
    retrain(
        params,
        pd.concat([train, test], ignore_index=True),
        production,
        tracking_uri=params["mlflow"]["tracking_uri"],
        model_path=resolve_path(params["train"]["model_path"]),
        metrics_path=resolve_path(params["retraining"]["metrics_path"]),
    )


if __name__ == "__main__":
    main()
