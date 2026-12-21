"""Flow Prefect de monitoring : charge un lot, mesure la dérive, réentraîne si elle est trop forte.

Trois scénarios, les mêmes que le stage DVC ``drift`` (``bankmlops.monitoring.run_drift``) :

- ``controle`` : train vs test, même période → aucune dérive attendue ;
- ``naturel``  : référence (train + test) vs production → dérive réelle (crise 2008-2010) ;
- ``simule``   : test vs le même test passé dans le ``DriftSimulator``.

La dérive est calculée par ``compute_drift`` avec les seuils de ``params.yaml`` (section ``drift``).
Si ``drifted`` est vrai, le flow appelle ``retrain`` (``bankmlops.training.retrain``) : il entraîne
un challenger avec la moitié la plus ancienne de la production et ne le promeut (``@champion`` et
``models/model.joblib``) que s'il bat le champion sur la moitié la plus récente. Le réentraînement
utilise toujours la vraie production étiquetée : le lot simulé déclenche l'alerte, sans entraîner.

À lancer depuis la racine du dépôt : ``mlflow.tracking_uri`` est un chemin relatif.

Lancement local : ``poetry run python pipelines/monitoring_flow.py [controle|naturel|simule]``.
"""

import sys
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from bankmlops.config import load_params, resolve_path
from bankmlops.features.build import feature_columns
from bankmlops.monitoring.drift_simulator import DriftSimulator
from bankmlops.monitoring.drift_stats import compute_drift
from bankmlops.training.retrain import retrain

Scenario = Literal["controle", "naturel", "simule"]


# NO_CACHE : par défaut, Prefect hache les entrées des tasks pour son cache. Sur des DataFrames de
# dizaines de milliers de lignes, ce hachage coûte du temps sans rien apporter ici.
@task(cache_policy=NO_CACHE)
def load_processed(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Lit train / test / production (Parquet) produits par le stage ``prepare``."""
    return {
        name: pd.read_parquet(processed_dir / f"{name}.parquet")
        for name in ("train", "test", "production")
    }


@task(cache_policy=NO_CACHE)
def build_batch(
    scenario: Scenario, frames: dict[str, pd.DataFrame], params: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie ``(référence, lot courant)`` pour le scénario demandé."""
    train, test, production = frames["train"], frames["test"], frames["production"]
    if scenario == "controle":
        return train, test
    if scenario == "naturel":
        return pd.concat([train, test], ignore_index=True), production
    sim = params["drift"]["simulation"]
    simulator = DriftSimulator(sim["numeric_columns"], sim["categorical_columns"], params["seed"])
    return test, simulator.simulate(test, sim["intensity"])


@task(cache_policy=NO_CACHE)
def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, params: dict[str, Any]
) -> dict[str, Any]:
    """Mesure la dérive variable par variable (KS / χ² + PSI) avec ``compute_drift``."""
    numeric, categorical = feature_columns(params["data"]["drop_columns"])
    return compute_drift(reference, current, numeric, categorical, params["drift"])


@task(cache_policy=NO_CACHE)
def retrain_model(frames: dict[str, pd.DataFrame], params: dict[str, Any]) -> dict[str, Any]:
    """Réentraîne sur référence + production ancienne ; promotion seulement si meilleur."""
    return retrain(
        params,
        pd.concat([frames["train"], frames["test"]], ignore_index=True),
        frames["production"],
        tracking_uri=params["mlflow"]["tracking_uri"],
        model_path=resolve_path(params["train"]["model_path"]),
        metrics_path=resolve_path(params["retraining"]["metrics_path"]),
    )


@flow(name="monitoring-flow", log_prints=True)
def monitoring_flow(scenario: Scenario = "naturel") -> dict[str, Any]:
    """Mesure la dérive d'un scénario et réentraîne si ``drifted`` est vrai.

    Args:
        scenario: ``controle``, ``naturel`` (lot de production réel) ou ``simule``.

    Returns:
        Le résultat de ``compute_drift``, plus ``scenario`` et ``retraining`` : le résumé de
        ``retrain`` (dont ``promoted``), ou ``None`` sans réentraînement.
    """
    params = load_params()
    frames = load_processed(resolve_path(params["data"]["processed_dir"]))
    reference, current = build_batch(scenario, frames, params)
    result = detect_drift(reference, current, params)

    print(
        f"{scenario} : {result['n_drifted']}/{result['n_features']} variables en dérive "
        f"(drift_share = {result['drift_share']:.2f}, seuil = "
        f"{params['drift']['drift_share_threshold']:.2f}) → "
        f"réentraînement : {'OUI' if result['drifted'] else 'non'}"
    )
    retraining = retrain_model(frames, params) if result["drifted"] else None
    return {"scenario": scenario, **result, "retraining": retraining}


if __name__ == "__main__":
    monitoring_flow(*sys.argv[1:2])
