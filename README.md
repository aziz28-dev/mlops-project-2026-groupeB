# Plateforme MLOps — ciblage des campagnes de télémarketing bancaire

[![CI](https://github.com/aziz28-dev/mlops-project-2026-groupeB/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aziz28-dev/mlops-project-2026-groupeB/actions/workflows/ci.yml)

Projet de fin de module **MLOps & Industrialisation de l'IA** (TEK-UP, 2026-2027), binôme.

## Contexte

Une banque portugaise mène des campagnes de télémarketing pour vendre des dépôts à terme ; la
majorité des appels n'aboutit pas. Le modèle estime, pour chaque client, la probabilité de
souscription (`y` = yes/no) afin d'appeler en priorité les clients les plus prometteurs.

- **Dataset :** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) —
  `bank-additional-full.csv`, 41 188 lignes, 20 variables, licence CC BY 4.0.
- **Tâche :** classification binaire déséquilibrée (métriques : PR-AUC, F1, ROC-AUC, recall).
- **Variable exclue :** `duration` (fuite de données, voir ci-dessous).

## Données

Source officielle : `bank-additional-names.txt`, fourni dans le zip UCI et versionné avec DVC dans
`data/raw/`.

- **Ordre chronologique.** Le fichier contient « *all examples, ordered by date (from May 2008 to
  November 2010)* ». On ne mélange donc pas les lignes avant le split : les premières servent de
  référence, les dernières jouent la « production ».
- **`duration` est exclue.** Note officielle : « *the duration is not known before a call is performed.
  Also, after the end of the call y is obviously known. Thus, this input should only be included for
  benchmark purposes and should be discarded if the intention is to have a realistic predictive
  model.* »
- **Valeurs manquantes.** Elles sont codées `"unknown"` dans les catégorielles ; le traitement retenu
  sera documenté en phase 3. `pdays = 999` signifie « jamais contacté auparavant ».
- **Validation** (`reports/validation.json`) : 41 188 lignes, 21 colonnes, 11,27 % de `y = "yes"`.

## Pipeline de données (DVC)

```bash
poetry run dvc repro     # ingest -> validate -> prepare -> train
poetry run dvc dag       # affiche le DAG
poetry run dvc push      # envoie données et modèle vers le remote DVC
poetry run dvc pull      # les récupère depuis le remote
```

**Remote DVC.** Le remote est un dossier local, `dvc-storage`, situé à côté du clone (déclaré dans
`.dvc/config` avec un chemin relatif) ; le guide du module autorise un remote local ou cloud. Sur un PC
neuf ou en CI, le stockage est vide : `poetry run dvc repro` recrée données et modèle à l'identique à
partir du zip officiel UCI (environ 1 minute).

## Expériences (MLflow)

Le stage `train` enregistre les runs dans `mlflow.db` (SQLite, non versionné). Pour les consulter :

```bash
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # http://127.0.0.1:5000
```

Le meilleur modèle (selon la PR-AUC sur le test) reçoit l'alias `@champion` dans le Model Registry et
est exporté en `models/model.joblib`, le fichier chargé par l'API.

## Détection de dérive (drift)

`poetry run dvc repro drift` compare trois scénarios (`reports/drift_metrics.json`) :

| Scénario | Comparaison | Variables en dérive | Réentraînement |
|---|---|---|---|
| Contrôle | train vs test (même période) | 0 / 19 | non |
| Naturel | référence (2008-2009) vs production (2009-2010) | 10 / 19 | **oui** |
| Simulé | test vs test passé dans le `DriftSimulator` (intensité 0,5) | 7 / 19 | **oui** |

Une variable dérive si son test (KS pour les numériques, χ² pour les catégorielles) est significatif
(p < 0,05) **et** si son PSI ≥ 0,20 : avec des milliers de lignes, la p-value seule signale aussi des
écarts négligeables. Il y a dérive si au moins 30 % des variables dérivent. Rapports HTML interactifs
(Evidently) : `reports/drift_report.html` et `reports/drift_report_simulated.html`.

## API de scoring (FastAPI)

L'API charge `models/model.joblib` au démarrage (produit par `poetry run dvc repro`) : un `Pipeline`
scikit-learn complet (prétraitement + modèle champion). Le seuil de décision vient de
`params.yaml` (`train.decision_threshold`).

```bash
poetry run uvicorn api.main:app --reload    # http://127.0.0.1:8000/docs (Swagger)
```

| Endpoint | Rôle | Codes |
|---|---|---|
| `GET /health` | statut et type du modèle chargé | 200, ou 503 si le modèle est absent |
| `POST /predict` | un client → probabilité, décision, seuil | 200, 422 (entrée invalide), 503 |
| `POST /predict/batch` | `{"clients": [...]}` (1 à 1000) → une réponse par client, dans l'ordre | 200, 422, 503 |

**Entrée :** les 19 variables du fichier UCI, avec leurs noms d'origine (`emp.var.rate`…) et leurs
modalités exactes. `duration` est refusée (fuite de données), comme tout champ inconnu ; une
modalité inconnue (`job: "astronaut"`) ou un nombre impossible (`campaign: 0`) donne 422.

**Exemples** (fichiers dans `api/examples/`). Sous PowerShell, utiliser `curl.exe` (et non `curl`,
alias de `Invoke-WebRequest`) avec le JSON dans un fichier :

```powershell
curl.exe http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true,"model_type":"RandomForestClassifier"}

curl.exe -H "Content-Type: application/json" -d "@api/examples/client.json" http://127.0.0.1:8000/predict
# {"probability":0.3929003019333224,"decision":"no","threshold":0.5}

curl.exe -H "Content-Type: application/json" -d "@api/examples/batch.json" http://127.0.0.1:8000/predict/batch
# {"predictions":[{"probability":0.39...,"decision":"no",...},{"probability":0.51...,"decision":"yes",...},{"probability":0.39...,"decision":"no",...}]}

curl.exe -H "Content-Type: application/json" -d "@api/examples/client_invalide.json" http://127.0.0.1:8000/predict
# 422 : "job" hors des modalités autorisées et "duration" refusée (extra_forbidden)
```

Sorties obtenues le 19/12/2026 avec le modèle champion (RandomForest) produit par `dvc repro`.

## Réentraînement après drift

`poetry run python -m bankmlops.training.retrain` ajoute la moitié la plus ancienne de la production à
l'entraînement, puis compare le champion et le nouveau modèle (challenger) sur la moitié la plus récente,
jamais vue. Le challenger ne prend `@champion` et `models/model.joblib` que s'il est meilleur.

| Sur les 6 179 appels les plus récents | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Champion (entraîné sur la référence) | 0,370 | 0,477 | 0,479 |
| **Challenger (réentraîné), promu** | **0,491** | **0,619** | **0,567** |

Un modèle aléatoire aurait une PR-AUC d'environ 0,385, la part de « yes » dans ces appels.
Détail : `reports/retraining_metrics.json`.

## Orchestration (Prefect)

Prefect 3.9.8 enchaîne les étapes et planifie le monitoring.

| Flow | Rôle |
|---|---|
| `pipelines/training_flow.py` | `ingest → validate → prepare → train` (le `main()` de chaque module) ; `ingest` réessaie 3 fois (10, 30, 60 s) en cas de coupure réseau |
| `pipelines/monitoring_flow.py` | mesure la dérive d'un scénario (`controle`, `naturel`, `simule`) ; si `drifted`, appelle `retrain` (section précédente) |

`prefect.yaml` déclare deux déploiements sur le work pool `bankmlops-pool` (type `process`) :

- `monitoring-horaire` : `monitoring_flow` avec `scenario=naturel`, **toutes les heures**
  (CRON `0 * * * *`, fuseau `Africa/Tunis`). **Un seul run à la fois** : si un run tourne encore,
  les nouveaux sont annulés (`CANCEL_NEW`) au lieu de s'empiler, par exemple après un arrêt du worker ;
- `entrainement-manuel` : `training_flow`, à la demande (pas de schedule).

### Lancer un flow sans serveur

```powershell
poetry run python pipelines/monitoring_flow.py naturel   # ou controle, simule
poetry run python pipelines/training_flow.py
```

Prefect démarre alors un serveur temporaire le temps du run.

### Serveur, work pool, déploiements et worker

À lancer depuis la racine du dépôt (PowerShell), un terminal par processus :

```powershell
# Terminal 1 : serveur et interface sur http://127.0.0.1:4200
poetry run prefect server start

# Terminal 2 : configuration (une fois), puis le worker
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
poetry run prefect work-pool create bankmlops-pool --type process
poetry run prefect --no-prompt deploy --all
$env:PYTHONUTF8 = "1"            # logs en UTF-8 sous Windows (accents, flèches)
poetry run prefect worker start --pool bankmlops-pool

# Terminal 3 : lancer un run sans attendre l'heure pile
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
poetry run prefect deployment run 'monitoring-flow/monitoring-horaire'
```

`prefect.yaml` n'a pas de section `pull` : `prefect deploy` enregistre comme dossier de travail celui
d'où il est lancé. Le worker exécute les runs avec le Python du venv Poetry.

### Mettre le schedule en pause et le réactiver

```powershell
poetry run prefect deployment schedule ls 'monitoring-flow/monitoring-horaire'      # donne l'ID
poetry run prefect deployment schedule pause 'monitoring-flow/monitoring-horaire' <ID>
poetry run prefect deployment schedule resume 'monitoring-flow/monitoring-horaire' <ID>
# ou, pour tous les déploiements : ... schedule pause --all / ... schedule resume --all
```

### Résultats (exécution réelle du 21/12/2026)

| Scénario | Dérive | Réentraînement | Décision |
|---|---|---|---|
| contrôle | 0 / 19 | non | — |
| naturel | 10 / 19 | oui | challenger promu (PR-AUC holdout 0,3701 → 0,4913) |
| simulé | 7 / 19 | oui | champion conservé (0,4913 contre 0,4913 : pas strictement meilleur) |

Via le déploiement et le worker : run `Completed` (10/19, challenger promu) ; un second run lancé
pendant le premier finit `Cancelled` (« Deployment concurrency limit reached »).

Un run qui promeut un challenger remplace `models/model.joblib`. Pour revenir au modèle de
`dvc repro` : `poetry run dvc repro -f -s train`.

## Docker

### Lancer l'API dans Docker

Prérequis : Docker Desktop démarré, et `models/model.joblib` produit par `poetry run dvc repro`
(il n'est pas dans Git ; le build échoue s'il manque).

```powershell
docker compose up --build -d        # construit l'image bankmlops-api et démarre le service api
docker compose ps                   # STATUS : Up ... (healthy) une fois le modèle chargé
curl.exe http://localhost:8000/health
# {"status":"ok","model_loaded":true,"model_type":"RandomForestClassifier"}
curl.exe -H "Content-Type: application/json" -d "@api/examples/client.json" http://localhost:8000/predict
# {"probability":0.3929003019333225,"decision":"no","threshold":0.5}
docker compose exec api whoami      # app (l'API ne tourne pas en root)
docker compose logs api             # journaux uvicorn
docker compose down                 # arrêt
```

Swagger : http://localhost:8000/docs. Sorties obtenues le 20/12/2026.

| Choix | Détail |
|---|---|
| Image multi-stage `python:3.11-slim` | l'étape `builder` crée `/opt/venv` ; l'image finale ne garde que ce venv, `src/bankmlops/`, `api/`, `params.yaml` et le modèle |
| Utilisateur non-root | `app` (uid 999) ; code et modèle appartiennent à root, donc en lecture seule pour l'API |
| `HEALTHCHECK` | `GET /health` toutes les 30 s (en Python : pas de `curl` dans l'image slim) ; modèle absent → 503 → `unhealthy` |
| `.dockerignore` | liste blanche : seuls les fichiers ci-dessus sont envoyés au build (pas de `.venv`, `.git`, `data/`, `.env`) |
| Package non installé | `PYTHONPATH=/app/src:/app` : `config.py` retrouve `/app/params.yaml` via `parents[2]` |

Le modèle est **copié dans l'image** au build. Après un réentraînement qui remplace
`models/model.joblib`, relancer `docker compose up --build -d` pour servir le nouveau champion.

Mesuré le 20/12/2026 : image de 1,13 Go sur disque (304 Mo compressée), dont 228 Mo pour xgboost ;
médiane de `/predict` dans le conteneur : 28 ms (200 requêtes).

En cas d'erreur `failed to stat parent ... snapshots` pendant le build (cache de Docker Desktop
abîmé, par exemple après un arrêt de WSL), reconstruire sans cache :
`docker compose build --no-cache`.

### Dépendances de l'image (`requirements.txt`)

L'image n'installe que le groupe Poetry `api` (FastAPI, uvicorn, pydantic, pandas, numpy,
scikit-learn, xgboost, pyyaml) : ni MLflow ni Evidently. `requirements.txt` est généré, ne pas le
modifier à la main. Après un changement de `pyproject.toml` ou de `poetry.lock`, le régénérer depuis
la racine du dépôt, dans Git Bash :

```bash
poetry export --only api -f requirements.txt --without-hashes | grep -v '^nvidia-nccl-cu12' > requirements.txt
```

Prérequis, une seule fois : le plugin `poetry-plugin-export` (Poetry installé avec pip :
`py -3.12 -m pip install --user poetry-plugin-export` ; avec pipx ou l'installeur officiel :
`poetry self add poetry-plugin-export`).

Pourquoi retirer `nvidia-nccl-cu12` : xgboost le déclare sous Linux, mais il ne sert qu'à
l'entraînement multi-GPU, et il est très lourd. L'image installe donc avec
`pip install --no-deps -r requirements.txt` (l'export contient déjà toutes les dépendances
transitives), sinon pip le réinstallerait. Vérifié le 20/12/2026 dans `python:3.11-slim` : paquet
absent, un modèle XGBoost prédit, et le champion donne la même probabilité que sous Windows
(0,3929 pour `api/examples/client.json`).

## Statut

| Brique | État |
|---|---|
| Environnement (Poetry, pre-commit, structure `src/`) | ✅ phase 0 |
| DVC : pipeline `ingest → validate → prepare → train`, remote local | ✅ phases 1 et 4 |
| Préparation minimale + LogReg / RandomForest / XGBoost dans MLflow | ✅ phase 4 (phase 3 complète à venir) |
| CI GitHub Actions (ruff, black, pytest + couverture ≥ 75 %) | ✅ phase 5 |
| Drift : KS, χ², PSI + simulateur + rapport HTML Evidently | ✅ phase 9 |
| CML : métriques, courbes PR et drift en commentaire de chaque PR | 🧪 phase 8, à valider sur la première PR |
| API FastAPI : `/health`, `/predict`, `/predict/batch` (Pydantic, Swagger) | ✅ phase 6 |
| Docker : image multi-stage non-root, `HEALTHCHECK`, `docker compose` | ✅ phase 7 |
| Prefect : flows entraînement et monitoring, réentraînement si drift, CRON horaire | ✅ phase 10 |

## Installation

Prérequis : Python 3.11, [Poetry](https://python-poetry.org/) ≥ 2.0, Git.

```bash
git clone https://github.com/aziz28-dev/mlops-project-2026-groupeB.git
cd mlops-project-2026-groupeB
poetry install                    # crée .venv et installe les dépendances
poetry run pre-commit install     # active ruff + black à chaque commit
poetry run pytest                 # lance les tests
```

## Structure

```text
src/bankmlops/      package Python (config, data, features, training, evaluation, inference, monitoring)
api/                API FastAPI : main.py (endpoints), schemas.py (Pydantic), examples/ (JSON)
pipelines/          flows Prefect : training_flow.py, monitoring_flow.py ; prefect.yaml les déploie
tests/              tests unitaires et d'intégration
params.yaml         tous les paramètres (split, modèles, seuils de drift)
requirements.txt    dépendances de l'image Docker (généré depuis le groupe Poetry `api`)
Dockerfile          image de l'API (multi-stage, non-root, HEALTHCHECK) ; docker-compose.yml la lance
docs/               architecture, roadmap, suivi d'avancement, documents officiels
```

Architecture cible : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
