from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankmlops.monitoring.drift_simulator import DriftSimulator
from bankmlops.monitoring.drift_stats import (
    chi2_test,
    compute_drift,
    ks_test,
    psi_categorical,
    psi_numeric,
)
from bankmlops.monitoring.evidently_report import build_drift_report

DRIFT_PARAMS = {
    "ks_pvalue": 0.05,
    "chi2_pvalue": 0.05,
    "psi_threshold": 0.20,
    "psi_bins": 10,
    "drift_share_threshold": 0.30,
}


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deux échantillons de la même distribution (aucune dérive attendue)."""
    rng = np.random.default_rng(0)

    def sample(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "age": rng.normal(40, 10, n).round().astype(int),
                "euribor3m": rng.normal(4.0, 1.0, n),
                "contact": rng.choice(["cellular", "telephone"], n, p=[0.6, 0.4]),
                "job": rng.choice(["admin.", "services", "retired"], n, p=[0.5, 0.3, 0.2]),
            }
        )

    return sample(2000), sample(2000)


NUM, CAT = ["age", "euribor3m"], ["contact", "job"]


# ---------------------------------------------------------------- PSI
def test_psi_identical_distributions_is_near_zero(frames):
    ref, cur = frames
    assert psi_numeric(ref["euribor3m"], cur["euribor3m"]) < 0.05
    assert psi_categorical(ref["job"], cur["job"]) < 0.05


def test_psi_detects_shift(frames):
    ref, _ = frames
    assert psi_numeric(ref["euribor3m"], ref["euribor3m"] + 2) > 0.20
    # inverser 60/40 en 40/60 reste un changement modéré (PSI ≈ 0,16) ...
    flipped = ref["contact"].map({"cellular": "telephone", "telephone": "cellular"})
    assert 0.10 < psi_categorical(ref["contact"], flipped) < 0.20
    # ... alors que tout faire basculer vers une modalité est un changement important
    assert psi_categorical(ref["contact"], ref["contact"].map(lambda _: "telephone")) > 0.20


@pytest.mark.parametrize(
    ("frequent", "other"),
    [(0.0, 1.0), (999.0, 6.0)],  # comme previous (valeur au-dessus) et pdays (en dessous)
)
def test_psi_detects_shift_away_from_a_dominant_value(frequent, other):
    reference = pd.Series([frequent] * 97 + [other] * 3)
    current = pd.Series([frequent] * 63 + [other] * 37)
    # valeur attendue calculée à la main sur deux classes : 97/3 % contre 63/37 %
    expected = (0.63 - 0.97) * np.log(0.63 / 0.97) + (0.37 - 0.03) * np.log(0.37 / 0.03)

    assert psi_numeric(reference, current) == pytest.approx(expected)
    assert psi_numeric(reference, reference) == pytest.approx(0.0, abs=1e-9)


def test_psi_handles_constant_reference_and_new_category():
    constant = pd.Series([1.0] * 100)
    assert psi_numeric(constant, constant) == pytest.approx(0.0, abs=1e-9)
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 50 + ["c"] * 50)  # modalité « c » jamais vue en référence
    assert psi_categorical(ref, cur) > 0.20


# ---------------------------------------------------------------- tests statistiques
def test_ks_and_chi2_p_values(frames):
    ref, cur = frames
    assert ks_test(ref["euribor3m"], cur["euribor3m"])[1] > 0.05
    assert ks_test(ref["euribor3m"], cur["euribor3m"] + 1)[1] < 0.05
    assert chi2_test(ref["job"], cur["job"])[1] > 0.05
    assert chi2_test(pd.Series(["a"] * 10), pd.Series(["a"] * 10)) == (0.0, 1.0)


# ---------------------------------------------------------------- décision globale
def test_compute_drift_no_drift_on_same_distribution(frames):
    ref, cur = frames
    result = compute_drift(ref, cur, NUM, CAT, DRIFT_PARAMS)
    assert result["n_features"] == 4
    assert result["n_drifted"] == 0 and result["drifted"] is False


def test_compute_drift_triggers_on_strong_shift(frames):
    ref, cur = frames
    shifted = cur.assign(euribor3m=cur["euribor3m"] - 3, contact="telephone")
    result = compute_drift(ref, shifted, NUM, CAT, DRIFT_PARAMS)
    assert result["features"]["euribor3m"]["drifted"]
    assert result["features"]["contact"]["drifted"]
    assert result["drift_share"] == 0.5 and result["drifted"] is True


# ---------------------------------------------------------------- simulateur
def test_simulator_is_reproducible_and_keeps_types(frames):
    ref, _ = frames
    sim = DriftSimulator(NUM, CAT, seed=7)
    a, b = sim.simulate(ref, 0.5), sim.simulate(ref, 0.5)
    pd.testing.assert_frame_equal(a, b)
    assert a["age"].dtype == ref["age"].dtype
    assert list(a.columns) == list(ref.columns)
    assert ref["euribor3m"].mean() == pytest.approx(
        frames[0]["euribor3m"].mean()
    )  # original intact


def test_simulator_intensity_zero_and_strong(frames):
    ref, _ = frames
    sim = DriftSimulator(NUM, CAT, seed=7)
    assert compute_drift(ref, sim.simulate(ref, 0.0), NUM, CAT, DRIFT_PARAMS)["n_drifted"] == 0
    assert compute_drift(ref, sim.simulate(ref, 1.0), NUM, CAT, DRIFT_PARAMS)["drifted"] is True


def test_simulator_rejects_invalid_intensity(frames):
    with pytest.raises(ValueError):
        DriftSimulator(NUM, CAT).simulate(frames[0], 1.5)


# ---------------------------------------------------------------- Evidently
def test_evidently_report_writes_html(frames, tmp_path: Path):
    ref, cur = frames
    out = tmp_path / "report.html"
    summary = build_drift_report(
        ref, cur.assign(euribor3m=cur["euribor3m"] + 3), NUM, CAT, 0.3, out
    )
    assert out.is_file() and out.stat().st_size > 1000
    assert summary["n_drifted_columns"] >= 1
    assert 0 <= summary["share_drifted_columns"] <= 1
