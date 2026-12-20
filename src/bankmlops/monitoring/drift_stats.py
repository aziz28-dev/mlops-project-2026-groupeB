"""Détection de dérive (data drift) : tests KS et χ², et PSI calculé formellement.

Règle par variable : une variable dérive si son test statistique est significatif
(p-value < seuil) **ET** si son PSI dépasse ``drift.psi_threshold``.

Pourquoi les deux ? Avec des milliers de lignes, KS et χ² rendent une p-value minuscule même pour
un écart négligeable (significativité statistique). Le PSI mesure l'ampleur de l'écart (taille
d'effet). Exiger les deux évite de déclarer « en dérive » des variables qui ne bougent presque pas.

Règle globale : il y a dérive si la part de variables en dérive (``drift_share``) est au moins
``drift.drift_share_threshold`` (0,30) : c'est le signal qui déclenche le réentraînement.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EPSILON = 1e-6
"""Proportion minimale, pour éviter log(0) et la division par zéro dans le PSI."""


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI d'une variable numérique, avec des classes définies sur les quantiles de la référence.

    PSI = Σ (p_cur − p_ref) × ln(p_cur / p_ref), sommé sur les classes.
    Les valeurs hors de la plage de la référence tombent dans les classes extrêmes.
    Repères usuels : < 0,10 stable · 0,10–0,20 changement modéré · ≥ 0,20 changement important.

    Args:
        reference: Valeurs de la période de référence.
        current: Valeurs de la période observée.
        bins: Nombre de classes (quantiles de la référence).

    Returns:
        Le PSI (≥ 0).
    """
    quantiles = np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1))
    values, counts = np.unique(quantiles, return_counts=True)
    # Une valeur très fréquente (pdays = 999, previous = 0) occupe plusieurs quantiles. Elle a sa
    # propre classe [v, v+ε[ ; sinon tout tombe dans une seule classe et le PSI vaut toujours 0.
    frequent = values[counts > 1].astype(float)
    edges = np.unique(
        np.concatenate(
            [[-np.inf], quantiles[1:-1], frequent, np.nextafter(frequent, np.inf), [np.inf]]
        )
    )
    ref_counts = np.histogram(reference.dropna(), bins=edges)[0]
    cur_counts = np.histogram(current.dropna(), bins=edges)[0]
    return _psi_from_counts(ref_counts, cur_counts)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI d'une variable catégorielle (une classe par modalité, union des deux périodes).

    Args:
        reference: Modalités de la période de référence.
        current: Modalités de la période observée.

    Returns:
        Le PSI (≥ 0).
    """
    categories = sorted(set(reference.dropna()) | set(current.dropna()))
    ref_counts = reference.value_counts().reindex(categories, fill_value=0).to_numpy()
    cur_counts = current.value_counts().reindex(categories, fill_value=0).to_numpy()
    return _psi_from_counts(ref_counts, cur_counts)


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    """Calcule le PSI à partir des effectifs par classe des deux périodes."""
    p_ref = np.clip(ref_counts / ref_counts.sum(), EPSILON, None)
    p_cur = np.clip(cur_counts / cur_counts.sum(), EPSILON, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Test de Kolmogorov-Smirnov à deux échantillons (variables numériques).

    Args:
        reference: Valeurs de la référence.
        current: Valeurs observées.

    Returns:
        ``(statistique, p_value)``.
    """
    result = stats.ks_2samp(reference.dropna(), current.dropna())
    return float(result.statistic), float(result.pvalue)


def chi2_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Test du χ² d'indépendance entre la période et la modalité (variables catégorielles).

    Args:
        reference: Modalités de la référence.
        current: Modalités observées.

    Returns:
        ``(statistique, p_value)`` ; ``(0.0, 1.0)`` s'il n'y a qu'une seule modalité.
    """
    categories = sorted(set(reference.dropna()) | set(current.dropna()))
    if len(categories) < 2:
        return 0.0, 1.0
    table = np.vstack(
        [
            reference.value_counts().reindex(categories, fill_value=0).to_numpy(),
            current.value_counts().reindex(categories, fill_value=0).to_numpy(),
        ]
    )
    table = table[:, table.sum(axis=0) > 0]
    statistic, p_value, _, _ = stats.chi2_contingency(table)
    return float(statistic), float(p_value)


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    drift_params: dict[str, Any],
) -> dict[str, Any]:
    """Mesure la dérive de chaque variable et décide s'il faut réentraîner.

    Args:
        reference: Données de référence (celles de l'entraînement).
        current: Données observées (production ou lot simulé).
        numeric: Variables numériques (test KS).
        categorical: Variables catégorielles (test χ²).
        drift_params: Section ``drift`` de ``params.yaml`` (``ks_pvalue``, ``chi2_pvalue``,
            ``psi_threshold``, ``psi_bins``, ``drift_share_threshold``).

    Returns:
        ``{"drift_share", "n_drifted", "n_features", "drifted", "features"}`` où ``drifted``
        indique s'il faut réentraîner et ``features`` détaille chaque variable.
    """
    features: dict[str, dict[str, Any]] = {}
    for col in numeric:
        statistic, p_value = ks_test(reference[col], current[col])
        psi = psi_numeric(reference[col], current[col], drift_params["psi_bins"])
        significant = p_value < drift_params["ks_pvalue"]
        features[col] = _feature_result("ks", statistic, p_value, psi, significant, drift_params)
    for col in categorical:
        statistic, p_value = chi2_test(reference[col], current[col])
        psi = psi_categorical(reference[col], current[col])
        significant = p_value < drift_params["chi2_pvalue"]
        features[col] = _feature_result("chi2", statistic, p_value, psi, significant, drift_params)

    n_drifted = sum(f["drifted"] for f in features.values())
    share = n_drifted / len(features) if features else 0.0
    return {
        "drift_share": round(share, 4),
        "n_drifted": n_drifted,
        "n_features": len(features),
        "drifted": share >= drift_params["drift_share_threshold"],
        "features": features,
    }


def _feature_result(
    test: str,
    statistic: float,
    p_value: float,
    psi: float,
    significant: bool,
    drift_params: dict[str, Any],
) -> dict[str, Any]:
    """Assemble le résultat d'une variable (arrondi pour un JSON lisible)."""
    return {
        "test": test,
        "statistic": round(statistic, 4),
        "p_value": float(f"{p_value:.4g}"),
        "psi": round(psi, 4),
        "drifted": bool(significant and psi >= drift_params["psi_threshold"]),
    }
