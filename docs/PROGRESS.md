# Suivi d'avancement

Mis à jour après chaque phase (commande `/verifie-phase <n>`).
Statuts : Non commencé · En cours · Terminé · Bloqué · En attente de validation.

**Organisation de démarrage :** A fait les phases 0 → 4 (la phase 0 était prévue pour B, réattribuée
à A car A démarre seul le premier soir). B prend la phase 5 (CI) puis commence la phase 6 (FastAPI).
Objectif : phases 0 → 5 terminées avant la séance de suivi notée.

## Plan avant la séance de suivi (mardi 24/11)

| Créneau | Qui | Contenu | Hors de ce créneau |
|---|---|---|---|
| Dim. 22/11 soir | A | Phase 0 puis phase 1, versions simples | — |
| Lun. 23/11 journée | B | Phase 5 (CI lint + tests) | A indisponible (travail) |
| Lun. 23/11 soir | A | Phase 2 courte : 2 figures (déséquilibre de `y`, drift macro dans le temps) | Reste de l'EDA |
| Lun. 23/11 soir | A | Phase 4 « baseline » : préparation minimale (suppression de `duration`, split temporel, one-hot) + LogReg et RandomForest loggés dans MLflow | Phase 3 complète, XGBoost |
| Après la séance | A | Phase 3 complète (`pdays=999`, `unknown`, `build.py`, tests), XGBoost | — |

Pour la séance : phase 3 = « partielle (préparation minimale dans la baseline) » et phase 4 =
« baseline » ; à présenter comme tel sur la diapo 4 (réalisé vs prévu).

**Points de vigilance (vérifiés le 22/11 au soir) :**
- **Poetry non installé** → bloquant pour la phase 0.
- Docker non installé → pas bloquant avant la phase 7.
- Dataset UCI : téléchargement OK depuis `https://archive.ics.uci.edu/static/public/222/bank+marketing.zip`
  (zip imbriqué : `bank-additional.zip` → `bank-additional/bank-additional-full.csv`, 5,8 Mo, et
  `bank-additional-names.txt`).
- La CI de B (phase 5) suppose que le dépôt GitHub existe et que la phase 0 y est poussée ; les tests
  doivent tourner sur des données factices (conftest), car le remote DVC (D1) n'est pas encore choisi.

| Phase | Tâche | Responsable | Statut | Preuve | Prochaine action |
|---|---|---|---|---|---|
| — | Formulaire groupe soumis | A + B | Non commencé | — | Un seul envoi par groupe |
| — | SYNOPSIS.md complété (noms, emails) | A + B | En cours | SYNOPSIS.md | Compléter les noms, pousser sur GitHub |
| 0 | Dépôt + environnement + pre-commit | A | Terminé | `poetry install` OK (Python 3.11.9) · `pre-commit run --all-files` tous hooks Passed · `pytest` 7 passed · PR #1 mergée (merge commit `9624335`, 22/11) | — |
| 1 | Ingestion + validation + DVC | A | Terminé (PR #2, merge commit `52c7de3`, 22/11) | DVC 3.67.1 · `dvc repro` OK (41 188 lignes, 21 colonnes, 11,27 % de yes) · 2e `dvc repro` = stages sautés · `dvc status` « up to date » · `dvc push` : 2 fichiers vers remote local · 18 tests, couverture 84 % · ordre chronologique et note `duration` confirmés dans `bank-additional-names.txt` | A + B : trancher D1 (nécessaire avant la phase 8 / CML) |
| 2 | EDA (version courte : 2 figures) | A | Terminé (PR #4, merge `034b1e9`, 23/11) | `notebooks/01_eda.ipynb` exécuté de bout en bout · `reports/figures/target_imbalance.png` + `macro_drift_over_time.png` · référence → production : euribor3m 4,685 → 1,138 ; emp.var.rate 1,000 → −2,061 ; taux de yes 5,6 % → 24,6 % ; contact cellular 52,2 % → 89,9 % · 12 doublons, `pdays = 999` = 96,3 % | A : commits + PR, puis phase 4 baseline |
| 3 | Préparation + split temporel | A | Partielle | `data/prepare.py` : suppression de `duration`, split temporel 70/30 (28 831 / 12 357), train/test stratifié 80/20 ; `features/build.py` (scaler + one-hot) ; tests | Après le 24/11 : doublons, `pdays = 999`, `unknown`, tests complets |
| 4 | Entraînement + MLflow (baseline LogReg + RF) | A | Terminé (baseline, PR #5, merge `88c9e3c`, 23/11) | MLflow 3.18.0 (SQLite) · 2 runs (params, 10 métriques test + production, matrices de confusion, courbes PR, modèle signé) · champion = random_forest dans le Registry (@champion) · `models/model.joblib` exporté · `reports/metrics.json` · stages DVC `prepare` + `train` · 33 tests, couverture 87 % · **Résultats test (référence)** : RF PR-AUC 0,164 / ROC-AUC 0,629 ; LogReg PR-AUC 0,163 / ROC-AUC 0,610 (aléatoire ≈ 0,056) · **Production** : ROC-AUC RF 0,543, LogReg 0,633 · **XGBoost ajouté le 19/12** : test PR-AUC 0,145 / ROC-AUC 0,610, production ROC-AUC 0,566 → RandomForest reste champion | Phase 3 complète si le temps le permet |
| 5 | CI lint + tests | B | Terminé (PR #6, merge `9003e21`, 23/11) | `.github/workflows/ci.yml` (job `lint-and-test` : ruff, black --check, pytest --cov-fail-under=75) · CI verte sur la PR (1 min 9 s) et sur main (56 s) · badge « CI passing » · ruleset `protect-main` (PR obligatoire + check requis) | B : phase 6 (API FastAPI) |
| 6 | API FastAPI | B | Terminé (PR #12, merge `c4a4640`, 19/12) ; correctif de latence en attente de validation (branche `fix/api-latency`) | FastAPI 0.165.2, Pydantic 2.14.4, uvicorn 0.54.0 déclarés · `inference/predictor.py` (chargement de `models/model.joblib`, seuil `train.decision_threshold`, règle `proba >= seuil` identique à l'évaluation) · `api/schemas.py` (19 variables, `Literal` pour les modalités, alias pour les noms à point, `duration` et champs inconnus refusés, NaN refusé, batch 1 à 1000) · `api/main.py` : `GET /health` (200 / 503), `POST /predict`, `POST /predict/batch`, Swagger `/docs` · modèle chargé une fois au démarrage (`lifespan`) ; absent → 503, pas de plantage · 82 tests, couverture 85 % (`api/` 100 %), tests sur un modèle factice (CI sans `dvc repro`) · **Vrai serveur + vrai modèle (19/12)** : `/health` → RandomForestClassifier ; `/predict` (`api/examples/client.json`) → probabilité 0,393, décision no ; `/predict/batch` (3 clients) → 0,393 / 0,514 / 0,392 ; client invalide → 422 (`job`, `duration`) · **Latence `/predict` (20/12)** : médiane de 153 ms mesurée par Aziz sur son PC, au-dessus de l'objectif du synopsis (< 150 ms). Cause : le RandomForest (300 arbres) est entraîné avec `n_jobs=-1` ; pour un seul client, lancer les threads coûte plus cher que le calcul. Correctif : après le chargement, `n_jobs=1` sur le dernier estimateur du pipeline (`set_params`, qui règle aussi le booster XGBoost) ; probabilités inchangées (client exemple : 0,3929 avant et après). Mesure sur le PC de B (12 cœurs logiques), uvicorn + vrai modèle, 3 séries de 200 requêtes séquentielles après 20 d'échauffement : **avant** médianes 81,4 / 80,2 / 80,4 ms (p95 ≈ 92-97 ms) ; **après** 38,8 / 38,7 / 37,5 ms (p95 ≈ 43-46 ms), soit environ 2× plus rapide · 85 tests, couverture 85 % (`predictor.py` 100 %) | B : PR `fix/api-latency`, puis Aziz remesure sur son PC ; ensuite phase 7 (Docker) |
| 7 | Docker | B | En attente de validation (branche `feature/docker`, PR à ouvrir) | Groupe Poetry `api` (8 dépendances directes, sans MLflow ni Evidently) ; `requirements.txt` exporté de ce groupe (27 paquets épinglés, versions du lock inchangées), sans `nvidia-nccl-cu12`, installé avec `pip install --no-deps` ; commande de régénération dans le README · `Dockerfile` multi-stage `python:3.11-slim` (venv `/opt/venv`), utilisateur `app` (uid 999), code et modèle en lecture seule, `PYTHONPATH=/app/src:/app` ; `.dockerignore` en liste blanche · `HEALTHCHECK` Python sur `/health` ; `docker-compose.yml` (service `api`, port 8000) · **Vérifié le 20/12** : `docker compose up --build` OK, `docker compose ps` → `Up (healthy)`, `docker compose exec api whoami` → `app`, écriture dans `/app/models` refusée ; `/health` 200 (RandomForestClassifier), `/predict` 0,3929 (identique à Windows), batch 0,393 / 0,514 / 0,392, client invalide 422, `/docs` 200 ; `nvidia-nccl-cu12` absent de l'image et un XGBoost entraîné dans l'image prédit (`n_jobs=1`) ; sans modèle : `/health` 503 puis conteneur `unhealthy` · **Taille de l'image : 1,13 Go sur disque (304 Mo compressée)**, dont venv 638 Mo (xgboost 228 Mo, scipy 113 Mo, pandas 79 Mo) · médiane `/predict` dans le conteneur : 28,2 ms (p95 37,4 ms, 200 requêtes) · Incident : deux arrêts de la VM WSL de Docker Desktop pendant les premiers builds ont abîmé le cache de build ; résolu par un build `--no-cache` | B : ouvrir la PR, CI verte, relecture d'Aziz ; puis phase 10 (Prefect) |
| 8 | Couverture > 75 % + CML | A (CML) + B (couverture CI) | En attente de validation | `.github/workflows/cml.yml` : `dvc repro` complet puis commentaire CML (`evaluation/cml_report.py`) · rapport généré en local ; publication à vérifier sur la PR | A : PR et capture du commentaire |
| 9 | Drift + simulateur | A | En attente de validation | `monitoring/drift_stats.py` (KS, χ², PSI formel ; variable en dérive si test significatif ET PSI ≥ 0,20), `drift_simulator.py` (décalage gaussien + bascule de modalités, graine fixe), `evidently_report.py` (Evidently 0.7.23), stage DVC `drift` · **Résultats** : contrôle train/test 0/19 ; naturel référence/production 10/19 (drift_share 0,53 → réentraînement) ; simulé (intensité 0,5) 7/19 (0,37 → réentraînement) ; Evidently naturel 14/19 · rapports `reports/drift_report.html` et `drift_report_simulated.html` · 43 tests, couverture 83 % | A : commits + PR ; B : brancher `compute_drift` dans le `monitoring_flow` (phase 10) |
| 10 | Prefect | B | Non commencé | — | — |
| 10a | Réentraînement avec promotion conditionnelle | A | En attente de validation | `training/retrain.py` + tests (promotion et refus) · sur les 6 179 appels les plus récents : PR-AUC 0,370 → 0,491, ROC-AUC 0,477 → 0,619, challenger promu (`reports/retraining_metrics.json`) | B : appeler `retrain` depuis le `monitoring_flow` |
| 11 | README, rapport, démo, v1.0-release | A + B | Non commencé | — | — |

## Décisions
| ID | Sujet | Décision | Date |
|---|---|---|---|
| D1 | Remote DVC | Remote **local** déclaré dans `.dvc/config` versionné (`../dvc-storage`, à côté du clone), autorisé par le guide (Pilier 2 « local ou cloud ») ; la CI et le Membre B recréent données et modèle avec `dvc repro`. DagsHub abandonné (inscriptions fermées). Testé : clone neuf + `dvc pull` = 6 fichiers récupérés | 18/12 |
| D2 | MLflow stages vs aliases | Aliases proposés (à confirmer) | — |
| D3 | Chargement du modèle par l'API | L'API charge `models/model.joblib` (exporté par l'entraînement, suivi par DVC) ; pas de serveur MLflow nécessaire en Docker/CI ; le Registry sert à la gouvernance | 23/11 |
| D4 | Python 3.11 vs versions récentes | Rester en 3.11 : les dernières versions de numpy (2.5), scipy (1.18) et xgboost (≥ 3.3) exigent Python ≥ 3.12 → bornes `numpy<2.5`, `xgboost<3.3` dans `pyproject.toml` ; ajout le 18/12 de `pandas<3` (Evidently 0.7.23 incompatible avec pandas 3) | 22/11 |

## Questions pour l'enseignant
- ~~Numéro de groupe~~ → dépôt renommé `aziz28-dev/mlops-project-2026-groupeB` le 22/11 (ancien nom : `...-groupe1`). README, SYNOPSIS, CLAUDE.md et `git remote` mis à jour.
- Format de la soutenance finale : avec slides (guide) ou sans slides (mail 1) ?
- Les aliases MLflow (`@champion`) sont-ils acceptés à la place des stages Staging/Production ?
