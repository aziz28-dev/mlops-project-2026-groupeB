# Contenu de la présentation de suivi — mardi 24/11/2026

> Source : état réel du dépôt `aziz28-dev/mlops-project-2026-groupeB` le 23/11/2026 au soir
> (`git log`, `docs/PROGRESS.md`, `reports/metrics.json`, `pytest --cov`, `dvc dag`).
> Règle : chaque chiffre ci-dessous sort d'une commande ou d'un fichier du dépôt. Rien n'est estimé.
> Format imposé (mail 2) : 5 diapositives maximum, réalisé et prévu clairement séparés.

---

## Diapo 1 — Équipe et présentation du projet

**Titre :** Plateforme MLOps de ciblage des campagnes de télémarketing bancaire

**Équipe (binôme) :**

| Membre | GitHub | Rôle |
|---|---|---|
| Membre A — *nom à compléter* | `aziz28-dev` | Data, DVC, modélisation & MLflow, drift |
| Membre B — *nom à compléter* | `yannix2` | CI/CD, API FastAPI, Docker, Prefect |

**Problème métier :** une banque portugaise vend des dépôts à terme par téléphone ; environ 89 % des
appels échouent. Le modèle estime la probabilité de souscription de chaque client pour appeler en
priorité les plus prometteurs.

**Intérêt :** moins d'appels inutiles, plus de souscriptions par appel, et un système qui détecte
quand le comportement des clients change.

**Visuel :** aucun nécessaire (ou logo + lien du dépôt).

---

## Diapo 2 — Dataset et formulation du problème ML

**Dataset :** UCI Bank Marketing, `bank-additional-full.csv`, licence CC BY 4.0, mai 2008 → nov. 2010.

| Élément | Valeur réelle |
|---|---|
| Lignes / colonnes | 41 188 / 21 (10 numériques, 10 catégorielles, cible `y`) |
| Cible | `y` yes/no — **4 640 « yes » (11,27 %)** contre 36 548 « no » |
| Qualité | 0 NaN · 12 doublons · « unknown » : `default` 8 597, `education` 1 731, `housing` et `loan` 990 |
| `pdays = 999` (jamais contacté) | 96,3 % des lignes |

**Formulation :** classification binaire déséquilibrée → métriques PR-AUC (sélection), ROC-AUC, F1,
recall. Pas d'accuracy seule.

**Deux choix justifiés par la documentation officielle (`bank-additional-names.txt`) :**
- `duration` supprimée : « *not known before a call is performed* » → fuite de données.
- Fichier « *ordered by date* » → split **temporel** sans mélange : 70 % anciens = référence
  (28 831 lignes), 30 % récents = production (12 357 lignes).

**Premières observations (notebook `01_eda.ipynb`), référence → production :**

| Variable | Référence | Production |
|---|---|---|
| euribor3m | 4,685 | 1,138 |
| emp.var.rate | 1,000 | −2,061 |
| taux de « yes » | 5,6 % | 24,6 % |
| contact = cellular | 52,2 % | 89,9 % |

→ Drift naturel fort : idéal pour démontrer le monitoring.

**Captures :** `reports/figures/target_imbalance.png` et `reports/figures/macro_drift_over_time.png`.

---

## Diapo 3 — Architecture MLOps envisagée

**Schéma :** reprendre le diagramme de `docs/ARCHITECTURE.md` (6 blocs : données, entraînement,
serving, monitoring, orchestration, CI/CD).

| Composant | Outil | Rôle | État |
|---|---|---|---|
| Environnement & qualité | Poetry, pre-commit (ruff, black) | env. reproductible, code propre | ✅ |
| Données & pipeline | DVC 3.67 | versionner données et pipeline `ingest → validate → prepare → train` | ✅ (remote local) |
| Expériences & gouvernance | MLflow 3.18 (SQLite) | runs, métriques, artefacts, Model Registry (alias `@champion`) | ✅ |
| CI | GitHub Actions | ruff + black + pytest (couverture ≥ 75 %) à chaque PR | ✅ |
| Serving | FastAPI + Pydantic | `/health`, `/predict`, `/predict/batch` | prévu |
| Packaging | Docker multi-stage non-root | image `python:3.11-slim` | prévu |
| Rapport sur PR | CML | métriques + courbes en commentaire de PR | prévu |
| Monitoring | KS, χ², PSI + Evidently | détection de drift + rapport HTML + simulateur | prévu |
| Orchestration | Prefect 3.x | flows avec retries, Work Pool, CRON, réentraînement si drift ≥ 30 % | prévu |

**Périmètre binôme :** tronc commun + Prefect + CML + simulateur de drift + réentraînement déclenché
par le drift. Bonus seulement si le temps le permet : Blue/Green, Prometheus, Streamlit.

**Décision d'architecture (D3) :** l'API charge `models/model.joblib` exporté par l'entraînement ;
le Model Registry sert à la gouvernance. L'API et Docker n'ont donc pas besoin d'un serveur MLflow.

**Captures :** schéma de `docs/ARCHITECTURE.md` ; sortie de `poetry run dvc dag`.

---

## Diapo 4 — Travail réalisé à ce stade

### Réalisé (avec preuve)

| Phase | Contenu | Preuve |
|---|---|---|
| 0 Environnement | Poetry, pre-commit, structure `src/bankmlops/` | PR #1 |
| 1 Données + DVC | ingestion du zip UCI, validation du schéma, pipeline DVC | PR #2 · `dvc status` « up to date » |
| 2 EDA | 2 figures + observations chiffrées | PR #4 · `notebooks/01_eda.ipynb` |
| 4 Baseline | préparation minimale, LogReg + RandomForest, MLflow, Registry | PR #5 · `reports/metrics.json` |
| 5 CI | workflow `lint-and-test`, badge, protection de `main` | PR #6 · runs verts |

**Résultats de la baseline (`reports/metrics.json`) :**

| Modèle | Test PR-AUC | Test ROC-AUC | Production ROC-AUC |
|---|---|---|---|
| RandomForest (champion) | 0,164 | 0,629 | 0,543 |
| LogReg | 0,163 | 0,610 | 0,633 |
| *Aléatoire* | *≈ 0,056* | *0,5* | *0,5* |

- Environ 3 fois mieux que le hasard en PR-AUC sur le test, mais scores encore faibles.
- **Le drift dégrade le modèle :** ROC-AUC du RandomForest 0,629 → 0,543 en production.
- Qualité : **33 tests, couverture 87 %**, sans réseau ni vraies données. CI verte en 1 min 9 s (PR)
  et 56 s (`main`). Pipeline reproductible : mêmes scores à chaque `dvc repro`.

### Difficultés rencontrées (et solutions)
- Dernières versions de numpy / XGBoost incompatibles avec Python 3.11 → versions bornées (décision D4).
- MLflow 3.18 (format skops) refuse par défaut les arbres du RandomForest → type déclaré de confiance.
- DVC refuse les sorties ignorées par le `.gitignore` ; fins de ligne Windows/Linux → `.gitattributes`.

**Captures :** MLflow (liste des runs, comparaison des métriques, courbe PR production, Model Registry
`@champion`) ; GitHub Actions (2 runs verts) ; badge « CI passing » ; liste des PR fusionnées.

---

## Diapo 5 — Planning et prochaines étapes

### Prévu (pas encore fait)

| Priorité | Tâche | Qui |
|---|---|---|
| 1 | Phase 3 complète : doublons, `pdays = 999`, « unknown », + XGBoost | A |
| 2 | Phase 6 : API FastAPI + Pydantic + tests d'intégration | B |
| 3 | Phase 7 : Docker multi-stage non-root + docker-compose | B |
| 4 | Phase 8 : couverture > 75 % maintenue + rapport CML sur PR | A + B |
| 5 | Phase 9 : drift KS / χ² / PSI + Evidently + simulateur | A |
| 6 | Phase 10 : Prefect (retries, Work Pool, CRON, réentraînement si drift ≥ 30 %) | B |
| 7 | Phase 11 : README, rapport PDF, démo, tag `v1.0-release` | A + B |

**Jalons :** Jalon 3 (S5) API + Docker + CI · Jalon 4 (S6) Prefect + drift · rendu final S7/S8.

### Risques et solutions

| Risque | Solution envisagée |
|---|---|
| Remote DVC encore local : B et la CI ne peuvent pas faire `dvc pull` (bloque le partage du modèle pour l'API et CML) | Trancher D1 cette semaine : DagsHub (remote S3 gratuit) recommandé |
| Scores de la baseline faibles avec le split temporel | Phase 3 + XGBoost ; présenter honnêtement l'effet du split temporel |
| Contribution déséquilibrée dans `git log` (19 commits contre 2) car B a rejoint le 2ᵉ jour | B porte les phases 6, 7 et 10 ; phases 8 et 11 à deux |
| `prepare` ne dépend pas de `validate` dans `dvc.yaml` (les deux stages sont parallèles) | Faire dépendre `prepare` de `reports/validation.json` en phase 3 |

### Répartition des commits (`git log origin/main`, hors merges, au 23/11)

| Membre | Commits | Lignes ajoutées (hors `poetry.lock`, `dvc.lock`, `.ipynb`) | Phases |
|---|---|---|---|
| `aziz28-dev` (A) | 19 | 3 134 | 0, 1, 2, 4 (+ renommage) |
| `yannix2` (B) | 2 | 57 | 5 |

6 Pull Requests fusionnées par merge commit (#1 à #6).

---

## Questions probables de l'enseignant (réponses courtes)

1. **Pourquoi avoir supprimé `duration` ?** Elle n'est connue qu'après l'appel. La documentation
   officielle demande de l'exclure pour un modèle réaliste : sinon, c'est une fuite de données.
2. **Pourquoi un split temporel plutôt qu'aléatoire ?** Le fichier est trié par date. On entraîne sur
   le passé et on évalue sur le futur, comme en production ; cela permet aussi de mesurer un drift réel.
3. **Vos scores sont faibles, pourquoi ?** Dans la période de référence, le contexte économique varie
   très peu (Euribor ≈ 4,9), donc peu de signal. Un split aléatoire donnerait de meilleurs chiffres,
   mais en mélangeant passé et futur.
4. **Le RandomForest est champion mais la LogReg est meilleure en production : contradiction ?** Non.
   Au moment de l'entraînement, on ne connaît pas les étiquettes futures : on choisit sur le test. La
   dégradation en production est justement ce que le monitoring doit détecter pour déclencher le
   réentraînement.
5. **Stages ou aliases dans le Model Registry ?** Les aliases (`@champion`) : les stages
   Staging/Production sont dépréciés dans MLflow 3. On peut adopter les stages si vous l'exigez.
6. **Comment la CI teste-t-elle sans les données ?** Les tests utilisent des données factices
   (`tests/conftest.py`) et un MLflow temporaire : on teste la logique, pas le fichier UCI.
7. **Comment garantissez-vous la reproductibilité ?** `poetry.lock` fige l'environnement, DVC
   versionne données et pipeline (`dvc.lock`), `params.yaml` centralise les paramètres, graines fixées :
   deux `dvc repro` donnent exactement les mêmes scores.
8. **Pourquoi B a-t-il si peu de commits ?** B a rejoint le projet le 2ᵉ jour et a livré la CI
   (phase 5). Il porte maintenant l'API, Docker et Prefect ; la répartition se rééquilibre sur les
   phases suivantes.
