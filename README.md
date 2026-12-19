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
| Naturel | référence (2008-2009) vs production (2009-2010) | 8 / 19 | **oui** |
| Simulé | test vs test passé dans le `DriftSimulator` (intensité 0,5) | 7 / 19 | **oui** |

Une variable dérive si son test (KS pour les numériques, χ² pour les catégorielles) est significatif
(p < 0,05) **et** si son PSI ≥ 0,20 : avec des milliers de lignes, la p-value seule signale aussi des
écarts négligeables. Il y a dérive si au moins 30 % des variables dérivent. Rapports HTML interactifs
(Evidently) : `reports/drift_report.html` et `reports/drift_report_simulated.html`.

## Statut

| Brique | État |
|---|---|
| Environnement (Poetry, pre-commit, structure `src/`) | ✅ phase 0 |
| DVC : pipeline `ingest → validate → prepare → train`, remote local | ✅ phases 1 et 4 |
| Préparation minimale + LogReg / RandomForest / XGBoost dans MLflow | ✅ phase 4 (phase 3 complète à venir) |
| CI GitHub Actions (ruff, black, pytest + couverture ≥ 75 %) | ✅ phase 5 |
| Drift : KS, χ², PSI + simulateur + rapport HTML Evidently | ✅ phase 9 |
| CML : métriques, courbes PR et drift en commentaire de chaque PR | 🧪 phase 8, à valider sur la première PR |
| API, Docker, Prefect | ⏳ prévu — voir [docs/PROGRESS.md](docs/PROGRESS.md) |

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
api/                API FastAPI (phase 6)
pipelines/          flows Prefect (phase 10)
tests/              tests unitaires et d'intégration
params.yaml         tous les paramètres (split, modèles, seuils de drift)
docs/               architecture, roadmap, suivi d'avancement, documents officiels
```

Architecture cible : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
