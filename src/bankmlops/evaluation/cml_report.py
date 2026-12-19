"""Rapport CML : métriques, courbes précision-rappel et drift, en Markdown.

Le workflow ``.github/workflows/cml.yml`` rejoue le pipeline, exécute ce module puis publie le
résultat en commentaire de la Pull Request.

Usage : ``python -m bankmlops.evaluation.cml_report`` → ``reports/cml/report.md`` + images.
"""

import json
from typing import Any

import joblib
import pandas as pd

from bankmlops.config import load_params, resolve_path
from bankmlops.evaluation.plots import pr_curve_figure

SPLITS = {"test": "Test (référence)", "production": "Production"}
"""Jeux évalués et leur libellé dans le rapport."""


def build_markdown(metrics: dict[str, Any], drift: dict[str, Any], figures: dict[str, str]) -> str:
    """Construit le rapport Markdown.

    Args:
        metrics: Contenu de ``reports/metrics.json``.
        drift: Contenu de ``reports/drift_metrics.json``.
        figures: Titre → chemin de l'image, relatif au fichier Markdown.

    Returns:
        Le rapport complet.
    """
    champion = metrics["champion"]
    lines = [
        "## Rapport CML",
        "",
        f"Modèle champion : **{champion}** (choisi sur `{metrics['selection_metric']}` du test).",
        "",
        "### Métriques",
        "",
        "| Modèle | Jeu | PR-AUC | ROC-AUC | F1 | Recall | Précision |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, scores in metrics["models"].items():
        label = f"**{name}**" if name == champion else name
        for split, split_label in SPLITS.items():
            s = scores[split]
            values = (s["pr_auc"], s["roc_auc"], s["f1"], s["recall"], s["precision"])
            cells = " | ".join(f"{v:.3f}" for v in values)
            lines.append(f"| {label} | {split_label} | {cells} |")

    lines += ["", "### Courbes précision-rappel", ""]
    lines += [f"![{title}]({path})" for title, path in figures.items()]

    lines += [
        "",
        "### Drift",
        "",
        "| Scénario | Variables en dérive | Part | Réentraînement |",
        "|---|---|---|---|",
    ]
    for name, result in drift.items():
        decision = "oui" if result["drifted"] else "non"
        count = f"{result['n_drifted']} / {result['n_features']}"
        lines.append(f"| {name} | {count} | {result['drift_share']:.2f} | {decision} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Trace les courbes PR du champion et écrit ``reports/cml/report.md``."""
    params = load_params()
    data, train = params["data"], params["train"]
    metrics = json.loads(resolve_path(train["metrics_path"]).read_text(encoding="utf-8"))
    drift = json.loads(resolve_path("reports/drift_metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(resolve_path(train["model_path"]))

    out_dir = resolve_path("reports/cml")
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, str] = {}
    for split, label in SPLITS.items():
        df = pd.read_parquet(resolve_path(data["processed_dir"]) / f"{split}.parquet")
        y_true = (df[data["target"]] == data["positive_label"]).astype(int).to_numpy()
        proba = model.predict_proba(df.drop(columns=[data["target"]]))[:, 1]
        title = f"{metrics['champion']} : {label}"
        pr_curve_figure(y_true, proba, title).savefig(out_dir / f"pr_curve_{split}.png", dpi=110)
        figures[title] = f"./pr_curve_{split}.png"

    report = out_dir / "report.md"
    report.write_text(build_markdown(metrics, drift, figures), encoding="utf-8", newline="\n")
    print(f"Rapport écrit : {report}")


if __name__ == "__main__":
    main()
