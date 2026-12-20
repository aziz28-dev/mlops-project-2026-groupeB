# Image de l'API de scoring (FastAPI + modèle champion).
# Prérequis : `dvc repro` pour produire models/model.joblib (pas dans Git).
# Build : docker build -t bankmlops-api .

# ---------------------------------------------------------------- étape 1 : dépendances
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Environnement virtuel isolé, copié tel quel dans l'image finale.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# --no-deps : requirements.txt (exporté de poetry.lock) liste déjà toutes les dépendances
# transitives ; sans ce drapeau, pip réinstallerait nvidia-nccl-cu12, retiré exprès (README).
COPY requirements.txt .
RUN pip install --no-deps -r requirements.txt

# ---------------------------------------------------------------- étape 2 : exécution
FROM python:3.11-slim AS runtime

# Package non installé : config.py trouve la racine (/app, avec params.yaml) via parents[2],
# d'où PYTHONPATH vers /app/src (bankmlops) et /app (api).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src:/app"

# Utilisateur système sans droits ni dossier personnel : l'API ne tourne jamais en root.
RUN groupadd --system app && useradd --system --gid app --no-create-home app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# Fichiers laissés à root : l'utilisateur app peut les lire, pas les modifier.
COPY params.yaml ./
COPY src/bankmlops/ ./src/bankmlops/
COPY api/ ./api/
COPY models/model.joblib ./models/model.joblib

USER app
EXPOSE 8000

# /health répond 503 si le modèle n'a pas pu être chargé : urlopen lève alors une erreur et le
# conteneur passe « unhealthy ». Python plutôt que curl, absent de l'image slim.
# start-period : laisse le temps de charger le modèle (~13 Mo) avant de compter les échecs.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
