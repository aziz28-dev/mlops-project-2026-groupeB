from bankmlops.evaluation.cml_report import build_markdown


def _scores(value: float) -> dict[str, float]:
    return dict.fromkeys(("pr_auc", "roc_auc", "f1", "recall", "precision"), value)


def test_report_contains_metrics_figures_and_drift():
    metrics = {
        "champion": "logreg",
        "selection_metric": "pr_auc",
        "models": {
            "logreg": {"test": _scores(0.5), "production": _scores(0.25)},
            "xgboost": {"test": _scores(0.4), "production": _scores(0.1)},
        },
    }
    drift = {
        "controle": {"n_drifted": 0, "n_features": 19, "drift_share": 0.0, "drifted": False},
        "naturel": {"n_drifted": 8, "n_features": 19, "drift_share": 0.4211, "drifted": True},
    }

    report = build_markdown(metrics, drift, {"Courbe test": "./pr_curve_test.png"})

    assert "| **logreg** | Production | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |" in report
    assert "| xgboost | Test (référence) | 0.400 |" in report
    assert "![Courbe test](./pr_curve_test.png)" in report
    assert "| controle | 0 / 19 | 0.00 | non |" in report
    assert "| naturel | 8 / 19 | 0.42 | oui |" in report
