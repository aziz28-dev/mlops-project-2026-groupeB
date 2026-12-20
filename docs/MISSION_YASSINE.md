# Instructions pour le Claude Code de Yassine (Membre B)

Ce fichier est écrit pour toi, Claude Code. Tu travailles avec Yassine, GitHub `yannix2`, en binôme avec
Aziz (`aziz28-dev`). Lis ce fichier en entier, puis `CLAUDE.md`, et commence par l'étape 0.

**Soutenance : mardi 22/12/2026.** Fichier écrit le samedi 19/12.

**En cas de contradiction, ce fichier l'emporte sur la section 0 de `CLAUDE.md`**, dont la version
versionnée date du 23/11. En particulier : la phase 5 est terminée, la décision D1 est tranchée (remote
DVC local, pas de DagsHub) et la phase 9 (drift) est faite.

## Où en est le projet

| Phase | Qui | État |
|---|---|---|
| 0 Environnement, 1 DVC, 2 EDA, 4 MLflow (3 modèles), 9 Drift | Aziz | ✅ |
| 5 CI + protection de `main` | Yassine | ✅ |
| 8 CML | Aziz | en cours de validation |
| **6 API FastAPI, 7 Docker, 10 Prefect + réentraînement** | **Yassine** | **à faire avec toi** |
| 11 Rapport, démo, tag `v1.0-release` | les deux | à faire |

## Planning

| Jour | Objectif, fusionné dans `main` |
|---|---|
| Samedi 19 | Étape 1 : API |
| Dimanche 20 matin | Étape 2 : Docker |
| Dimanche 20 après-midi | Étape 3 : Prefect |
| Lundi 21 | Rapport et répétition de la démo |

Si un problème bloque plus d'une heure, dis à Yassine de prévenir Aziz.

## Ton premier message à Yassine

Présente-lui en quelques lignes, en derja et en français simple, où en est le projet, ses 3 phases et le
planning. Préviens-le qu'il va committer souvent et qu'il sera interrogé individuellement sur ce code.
Puis passe à l'étape 0.

## Règles de travail

1. **Ne committe jamais et ne pousse jamais toi-même.** Yassine exécute les commandes Git.
2. **Fais committer souvent.** Dès qu'une petite unité fonctionne (un module et ses tests, un fichier de
   configuration, une doc), arrête-toi et donne-lui un bloc prêt à copier :
   ```powershell
   git add <fichiers précis>
   git commit -m "<type>(<portée>): <message en français>"
   git push
   ```
   N'attends pas la fin de la phase et n'enchaîne pas sur l'unité suivante avant qu'il ait committé.
3. Chaque commit est **réel et autonome** : les tests passent et le message décrit son contenu. Pas de
   commit vide, pas de découpage artificiel, jamais `git add .`.
4. Avant chaque commit : `poetry run pre-commit run --all-files` et `poetry run pytest`.
5. Une phase = une branche = une Pull Request vers `main`, fusionnée avec **« Create a merge commit »**.
   Avant d'ouvrir la PR : `git fetch`, puis `git merge origin/main`.
6. Montre un plan court au début de chaque phase et attends sa validation.
7. Après chaque fichier, explique-le simplement (français, et derja pour les points difficiles) et termine
   la phase par 2 ou 3 questions de jury avec leurs réponses.
8. N'invente aucun résultat. Vérifie l'API de la version installée avant d'utiliser FastAPI, Pydantic ou
   Prefect.
9. Ne modifie pas `training/`, `monitoring/`, `data/` ni `features/` sans l'accord d'Aziz. Si un
   changement y est nécessaire, explique-le à Yassine.
10. Ne lance pas `/init` et ne modifie pas `CLAUDE.md`.

## Étape 0 : préparer l'environnement

1. Vérifie Python 3.11, Poetry et Docker. Si Docker manque, fais-le installer tout de suite (Docker
   Desktop, WSL 2) : le téléchargement est long.
2. Vérifie `git config user.name` et `git config user.email`. L'email doit être celui de son compte GitHub
   `yannix2`, sinon ses commits ne lui seront pas attribués.
3. Mets le dépôt à jour et vérifie qu'il marche :
   ```powershell
   git checkout main
   git pull
   poetry install
   poetry run pre-commit install
   poetry run pytest
   poetry run dvc repro
   ```
4. Confirme que `models/model.joblib` existe. `dvc pull` ne marchera pas sur un PC neuf : le remote est un
   dossier local, vide au départ. `dvc repro` recrée tout depuis le zip UCI.

## Étape 1 : phase 6, API FastAPI (branche `feature/fastapi-serving`)

### Ce que l'API doit faire

| Endpoint | Rôle |
|---|---|
| `GET /health` | statut et modèle chargé ; 503 si le modèle est absent |
| `POST /predict` | un client → probabilité, décision, seuil |
| `POST /predict/batch` | une liste de clients → une liste de réponses |

Swagger est disponible sur `/docs`. Une entrée invalide renvoie 422.

### Faits à connaître

- `models/model.joblib` est un `Pipeline` scikit-learn complet (prétraitement et modèle). Il prend un
  DataFrame aux noms de colonnes d'origine : `predict_proba(df)[:, 1]`.
- Le chemin est dans `train.model_path` et le seuil dans `train.decision_threshold` (`params.yaml`), lus
  avec `bankmlops.config.load_params`.
- **19 variables**, données par `feature_columns(["duration"])` dans `features/build.py`. `duration` est
  exclue (fuite de données) : l'API ne doit pas l'accepter.
- Numériques : `age`, `campaign`, `pdays` (999 = jamais contacté), `previous`, `emp.var.rate`,
  `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`.
- Quatre noms contiennent un point : utilise des alias Pydantic, et reconstruis le DataFrame avec les
  alias (`model_dump(by_alias=True)`).
- Modalités des catégorielles (à mettre en `Literal`) :

| Variable | Valeurs |
|---|---|
| `job` | admin., blue-collar, entrepreneur, housemaid, management, retired, self-employed, services, student, technician, unemployed, unknown |
| `marital` | divorced, married, single, unknown |
| `education` | basic.4y, basic.6y, basic.9y, high.school, illiterate, professional.course, university.degree, unknown |
| `default`, `housing`, `loan` | no, yes, unknown |
| `contact` | cellular, telephone |
| `month` | jan à dec en anglais abrégé (jan et feb sont absents des données, mais valides) |
| `day_of_week` | mon, tue, wed, thu, fri |
| `poutcome` | failure, nonexistent, success |

### Pièges

- `import api` échoue aujourd'hui dans pytest : ajoute `pythonpath = ["."]` à
  `[tool.pytest.ini_options]`.
- La couverture ne mesure que `src/bankmlops` : ajoute `api` à `[tool.coverage.run] source` et
  `--cov=api` dans la CI.
- FastAPI, uvicorn et Pydantic ne sont présents que comme dépendances de MLflow. Déclare-les
  explicitement avec `poetry add`, et `httpx` dans le groupe dev pour `TestClient`.
- La CI n'a pas `models/model.joblib` : les tests utilisent un petit modèle entraîné sur la fixture
  `synthetic_df` de `tests/conftest.py`.

### Commits proposés

1. `build: déclarer FastAPI, uvicorn et Pydantic`
2. `feat(inference): charger le modèle et prédire` (avec tests)
3. `feat(api): ajouter les schémas Pydantic` (avec tests)
4. `feat(api): ajouter /health et /predict` (avec tests)
5. `feat(api): ajouter /predict/batch` (avec tests)
6. `docs: documenter l'API et les exemples curl`

### Fini quand

Swagger s'ouvre, les tests passent, la CI est verte, et trois exemples marchent vraiment. Sous PowerShell,
utilise `curl.exe` (pas `curl`) avec le JSON dans un fichier : `curl.exe -d "@client.json"`.

## Étape 2 : phase 7, Docker (branche `feature/docker`)

### À produire

`Dockerfile` multi-stage (`python:3.11-slim`), utilisateur non-root, `HEALTHCHECK` sur `/health`,
`.dockerignore`, `requirements.txt` exporté depuis Poetry, `docker-compose.yml`.

### Pièges

- Les dépendances principales contiennent MLflow et Evidently, lourds et inutiles à l'API. Crée un groupe
  Poetry dédié à l'API et exporte seulement celui-ci. `poetry export` demande le plugin
  `poetry-plugin-export`.
- Garde les versions de scikit-learn, numpy et xgboost de `poetry.lock` : un modèle joblib doit être
  relu avec les versions qui l'ont créé.
- `config.py` trouve la racine avec `parents[2]`. Dans l'image, garde `src/bankmlops/` et `params.yaml`
  sous `/app` et utilise `PYTHONPATH=/app/src:/app`, sans installer le package dans site-packages.
- `models/model.joblib` n'est pas dans Git : il faut `dvc repro` avant `docker build`. Ne l'exclus pas
  dans `.dockerignore`.

### Commits proposés

1. `build: ajouter le groupe de dépendances de l'API et requirements.txt`
2. `feat(docker): ajouter le Dockerfile multi-stage non-root et .dockerignore`
3. `feat(docker): ajouter docker-compose et le healthcheck`
4. `docs: documenter le lancement avec Docker`

### Fini quand

`docker compose up --build` démarre, `/health` et `/predict` répondent, `docker compose exec api whoami`
n'affiche pas `root`, et la taille réelle de l'image est notée dans `docs/PROGRESS.md`.

## Étape 3 : phase 10, Prefect 3 (branche `feature/prefect`)

### À produire

- `pipelines/training_flow.py` : tasks ingest, validate, prepare, train, avec retries.
- `pipelines/monitoring_flow.py` : charge un lot, calcule le drift, et appelle `training_flow` si
  `drifted` est vrai.
- `prefect.yaml` : deux déploiements, un work pool de type `process`, un schedule CRON.

### Faits à connaître

```python
from bankmlops.features.build import feature_columns
from bankmlops.monitoring.drift_simulator import DriftSimulator
from bankmlops.monitoring.drift_stats import compute_drift

numeric, categorical = feature_columns(params["data"]["drop_columns"])
result = compute_drift(reference, current, numeric, categorical, params["drift"])
# result : {"drift_share", "n_drifted", "n_features", "drifted", "features"}
```

- Référence = `train.parquet` + `test.parquet` ; production = `production.parquet`, dans
  `data/processed/`.
- Résultats attendus : train contre test 0/19 (pas de réentraînement), référence contre production 8/19
  (réentraînement), lot simulé 7/19 (réentraînement).
- `run_drift.py` montre un exemple complet, y compris les paramètres du simulateur.
- Chaque module de données a un `main()` appelable depuis une task.

### Pièges

- Prefect n'est pas installé. Après `poetry add`, relance tous les tests : MLflow et Evidently partagent
  des dépendances avec lui. S'il y a un conflit, montre-le à Yassine avant de changer une version.
- Les retries sont utiles sur `ingest` (réseau). Démontre-les avec un échec provoqué dans un test.
- **Réentraînement : déjà codé par Aziz, il suffit de l'appeler.** Quand `drifted` est vrai, le
  `monitoring_flow` appelle `retrain(...)` de `bankmlops.training.retrain` (son `main()` montre l'appel
  complet), et non `train` : relancer `train` sur les mêmes données redonnerait le même modèle.
  `retrain` ajoute la moitié la plus ancienne de la production, compare champion et challenger sur
  l'autre moitié, et ne promeut le challenger que s'il est meilleur. Le résumé contient `promoted`.
- Une promotion remplace `models/model.joblib`. L'API le charge au démarrage : il faut la redémarrer
  pour servir le nouveau modèle. Pour revenir au modèle initial avant une démo :
  `poetry run dvc repro -f -s train`.

### Commits proposés

1. `build: ajouter Prefect 3`
2. `feat(pipelines): ajouter le flow d'entraînement avec retries` (avec tests)
3. `feat(pipelines): ajouter le flow de monitoring` (avec tests)
4. `feat(pipelines): déclencher le réentraînement en cas de drift` (avec tests)
5. `feat(pipelines): ajouter prefect.yaml (work pool, CRON)`
6. `docs: documenter les commandes Prefect`

### Fini quand

Les flows sont visibles dans l'interface Prefect, un run planifié par CRON a tourné, les retries sont
démontrés, et un lot en dérive lance bien l'entraînement.

## Étape 4 : à la fin de chaque phase

1. Mets à jour la ligne de la phase dans `docs/PROGRESS.md`, avec des preuves réelles.
2. Propose le titre et la description de la PR.
3. Attends que `lint-and-test` soit vert avant le merge.
4. Liste les captures utiles pour la démo : Swagger, `docker compose ps`, `whoami`, interface Prefect.
5. Rappelle à Yassine de prévenir Aziz, qui relit la PR.
