"""API FastAPI de scoring : un client en entrée, sa probabilité de souscription en sortie.

Le modèle (``models/model.joblib``, décision D3) est chargé une seule fois au démarrage
(``lifespan``), puis partagé par toutes les requêtes. S'il manque, l'API démarre quand même :
``/health`` répond 503 et ``/predict`` aussi, pour qu'un orchestrateur (Docker HEALTHCHECK)
voie que le service n'est pas prêt au lieu de le voir planter.

Lancer : ``poetry run uvicorn api.main:app --reload`` puis ouvrir http://127.0.0.1:8000/docs
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, status

from api.schemas import (
    BatchRequest,
    BatchResponse,
    ClientFeatures,
    HealthResponse,
    PredictionResponse,
    clients_to_frame,
)
from bankmlops.inference.predictor import Prediction, Predictor

logger = logging.getLogger("api")

MODEL_UNAVAILABLE = "Modèle non chargé : lancer `dvc repro` pour produire models/model.joblib."


def create_app(model_path: Path | str | None = None) -> FastAPI:
    """Construit l'application.

    Args:
        model_path: Chemin du modèle. Par défaut, ``train.model_path`` de ``params.yaml``.
            Les tests passent ici un petit modèle factice.

    Returns:
        L'application FastAPI.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.predictor = Predictor.from_params(model_path=model_path)
            logger.info("Modèle chargé : %s", type(app.state.predictor.pipeline[-1]).__name__)
        except FileNotFoundError as exc:
            app.state.predictor = None
            logger.warning("%s", exc)
        yield

    app = FastAPI(
        title="Bank Marketing — API de scoring",
        description="Probabilité qu'un client souscrive un dépôt à terme (UCI Bank Marketing).",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_predictor(request: Request) -> Predictor:
        predictor: Predictor | None = request.app.state.predictor
        if predictor is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=MODEL_UNAVAILABLE)
        return predictor

    def to_response(prediction: Prediction, threshold: float) -> PredictionResponse:
        return PredictionResponse(
            probability=prediction.probability,
            decision=prediction.decision,
            threshold=threshold,
        )

    @app.get("/health", response_model=HealthResponse, tags=["monitoring"])
    def health(request: Request, response: Response) -> HealthResponse:
        """État du service : 200 si le modèle est chargé, 503 sinon."""
        predictor: Predictor | None = request.app.state.predictor
        if predictor is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(status="unavailable", model_loaded=False)
        return HealthResponse(
            status="ok", model_loaded=True, model_type=type(predictor.pipeline[-1]).__name__
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["prédiction"])
    def predict(client: ClientFeatures, request: Request) -> PredictionResponse:
        """Score un client : probabilité de souscription, décision et seuil utilisé."""
        predictor = get_predictor(request)
        [prediction] = predictor.predict(clients_to_frame([client]))
        return to_response(prediction, predictor.threshold)

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prédiction"])
    def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
        """Score plusieurs clients (1 à 1000) en un seul appel, dans l'ordre de la requête."""
        predictor = get_predictor(request)
        # un seul DataFrame, un seul predict_proba : bien plus rapide que N appels à /predict
        predictions = predictor.predict(clients_to_frame(batch.clients))
        return BatchResponse(predictions=[to_response(p, predictor.threshold) for p in predictions])

    return app


app = create_app()
"""Application utilisée par uvicorn (``api.main:app``) et par Docker."""
