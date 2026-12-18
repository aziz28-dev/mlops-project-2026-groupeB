"""Stage DVC ``drift`` : mesure la dérive sur trois scénarios et écrit les rapports.

Scénarios :
1. ``controle``  : train vs test de la référence (même période) → aucune dérive attendue ;
2. ``naturel``   : référence (train + test) vs production → dérive réelle (crise 2008-2010) ;
3. ``simule``    : test de la référence vs le même test passé dans le ``DriftSimulator``.

Sorties : ``reports/drift_metrics.json`` (KS, χ², PSI par variable et par scénario) et deux rapports
HTML Evidently (naturel et simulé).

Usage : ``python -m bankmlops.monitoring.run_drift``
"""

import json
from typing import Any

import pandas as pd

from bankmlops.config import load_params, resolve_path
from bankmlops.features.build import feature_columns
from bankmlops.monitoring.drift_simulator import DriftSimulator
from bankmlops.monitoring.drift_stats import compute_drift
from bankmlops.monitoring.evidently_report import build_drift_report


def main() -> None:
    """Calcule la dérive des trois scénarios et écrit le JSON et les rapports HTML."""
    params = load_params()
    drift_params, sim = params["drift"], params["drift"]["simulation"]
    numeric, categorical = feature_columns(params["data"]["drop_columns"])
    processed = resolve_path(params["data"]["processed_dir"])
    train, test, production = (
        pd.read_parquet(processed / f"{name}.parquet") for name in ("train", "test", "production")
    )
    reference = pd.concat([train, test], ignore_index=True)

    simulator = DriftSimulator(sim["numeric_columns"], sim["categorical_columns"], params["seed"])
    simulated = simulator.simulate(test, sim["intensity"])

    scenarios = {
        "controle": (train, test),
        "naturel": (reference, production),
        "simule": (test, simulated),
    }
    results: dict[str, Any] = {}
    for name, (ref, cur) in scenarios.items():
        results[name] = compute_drift(ref, cur, numeric, categorical, drift_params)
        print(
            f"{name:<9}: {results[name]['n_drifted']}/{results[name]['n_features']} variables en "
            f"dérive (drift_share = {results[name]['drift_share']:.2f}) → "
            f"réentraînement : {'OUI' if results[name]['drifted'] else 'non'}"
        )

    for name, html in (("naturel", "drift_report.html"), ("simule", "drift_report_simulated.html")):
        ref, cur = scenarios[name]
        results[name]["evidently"] = build_drift_report(
            ref,
            cur,
            numeric,
            categorical,
            drift_params["drift_share_threshold"],
            resolve_path(f"reports/{html}"),
        )

    out = resolve_path("reports/drift_metrics.json")
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
