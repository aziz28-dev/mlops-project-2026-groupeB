"""Rapport HTML interactif de dérive avec Evidently AI (version 0.7.x).

Complète notre calcul maison (``drift_stats``) par un rapport visuel : distributions comparées,
test choisi par Evidently pour chaque variable, part de variables en dérive.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    drift_share: float,
    output_html: Path,
) -> dict[str, Any]:
    """Génère le rapport Evidently et l'écrit en HTML.

    Args:
        reference: Données de référence.
        current: Données observées.
        numeric: Variables numériques.
        categorical: Variables catégorielles.
        drift_share: Part de variables en dérive à partir de laquelle Evidently signale une dérive
            du jeu de données (on reprend ``drift.drift_share_threshold``).
        output_html: Chemin du fichier HTML produit.

    Returns:
        Le résumé Evidently : ``{"n_drifted_columns", "share_drifted_columns"}``.
    """
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    columns = numeric + categorical
    report = Report([DataDriftPreset(drift_share=drift_share)])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current[columns], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[columns], data_definition=definition),
    )
    output_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))

    summary = next(
        m["value"] for m in snapshot.dict()["metrics"] if "DriftedColumnsCount" in m["metric_name"]
    )
    return {
        "n_drifted_columns": int(summary["count"]),
        "share_drifted_columns": round(float(summary["share"]), 4),
    }
