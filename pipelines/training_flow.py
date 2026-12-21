"""Flow Prefect d'entraînement : ingest → validate → prepare → train.

Chaque task appelle le ``main()`` du module, comme les stages de ``dvc.yaml`` : les chemins et les
paramètres viennent de ``params.yaml``. Les tasks s'enchaînent dans l'ordre ; si l'une échoue, le
flow s'arrête et les suivantes ne tournent pas.

Lancement local : ``poetry run python pipelines/training_flow.py``.
"""

from prefect import flow, task

from bankmlops.data import ingest, prepare, validate
from bankmlops.training import train


# Seul ingest touche le réseau (téléchargement UCI) : une coupure passagère se règle en réessayant.
# Les autres étapes sont déterministes : réessayer donnerait la même erreur.
@task(retries=3, retry_delay_seconds=[10, 30, 60])
def ingest_task() -> None:
    """Télécharge l'archive UCI dans ``data/raw/``."""
    ingest.main()


@task
def validate_task() -> None:
    """Valide le CSV brut et écrit ``reports/validation.json``."""
    validate.main()


@task
def prepare_task() -> None:
    """Écrit train / test / production en Parquet dans ``data/processed/``."""
    prepare.main()


@task
def train_task() -> None:
    """Entraîne les modèles, enregistre le champion dans MLflow, exporte ``models/model.joblib``."""
    train.main()


@flow(name="training-flow", log_prints=True)
def training_flow() -> None:
    """Rejoue la chaîne complète, des données brutes au modèle exporté."""
    ingest_task()
    validate_task()
    prepare_task()
    train_task()


if __name__ == "__main__":
    training_flow()
