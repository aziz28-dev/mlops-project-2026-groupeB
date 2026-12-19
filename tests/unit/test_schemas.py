import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from api.schemas import EXAMPLE_CLIENT, BatchRequest, ClientFeatures, clients_to_frame
from bankmlops.config import load_params
from bankmlops.features.build import feature_columns
from bankmlops.inference.predictor import Predictor


def client(**changes) -> dict:
    """Copie du client d'exemple, avec quelques champs modifiés."""
    return {**EXAMPLE_CLIENT, **changes}


def error_fields(exc: ValidationError) -> set[str]:
    return {str(e["loc"][-1]) for e in exc.errors()}


def test_example_client_is_valid_and_has_the_19_model_features():
    numeric, categorical = feature_columns(load_params()["data"]["drop_columns"])
    frame = clients_to_frame([ClientFeatures.model_validate(EXAMPLE_CLIENT)])
    assert set(frame.columns) == set(numeric + categorical)
    assert len(frame.columns) == 19


def test_dotted_names_come_back_through_aliases():
    c = ClientFeatures.model_validate(EXAMPLE_CLIENT)
    assert c.emp_var_rate == -1.1  # nom Python
    dumped = c.model_dump(by_alias=True)
    assert dumped["emp.var.rate"] == -1.1  # nom du fichier UCI, celui qu'attend le modèle
    assert "emp_var_rate" not in dumped


def test_duration_is_refused():
    with pytest.raises(ValidationError) as exc:
        ClientFeatures.model_validate(client(duration=261))
    assert error_fields(exc.value) == {"duration"}


def test_python_name_instead_of_alias_is_refused():
    data = client()
    data["emp_var_rate"] = data.pop("emp.var.rate")
    with pytest.raises(ValidationError) as exc:
        ClientFeatures.model_validate(data)
    assert error_fields(exc.value) == {"emp.var.rate", "emp_var_rate"}  # manquant + inconnu


@pytest.mark.parametrize(
    "changes",
    [
        {"job": "astronaut"},
        {"month": "january"},
        {"contact": "unknown"},  # contact n'a pas de modalité unknown
        {"day_of_week": "sat"},
    ],
)
def test_unknown_category_is_refused(changes: dict):
    with pytest.raises(ValidationError) as exc:
        ClientFeatures.model_validate(client(**changes))
    assert error_fields(exc.value) == set(changes)


@pytest.mark.parametrize(
    "changes",
    [{"age": -1}, {"campaign": 0}, {"pdays": 1000}, {"previous": -1}],
)
def test_impossible_numbers_are_refused(changes: dict):
    with pytest.raises(ValidationError):
        ClientFeatures.model_validate(client(**changes))


def test_pdays_999_means_never_contacted_and_is_accepted():
    assert ClientFeatures.model_validate(client(pdays=999)).pdays == 999


def test_nan_is_refused():
    with pytest.raises(ValidationError):
        ClientFeatures.model_validate(client(euribor3m=math.nan))


def test_macro_values_outside_training_range_are_accepted():
    # le drift peut produire des valeurs jamais vues : le modèle doit quand même répondre
    c = ClientFeatures.model_validate(client(euribor3m=-0.5, **{"nr.employed": 6000.0}))
    assert c.euribor3m == -0.5


def test_missing_field_is_refused():
    data = client()
    del data["age"]
    with pytest.raises(ValidationError) as exc:
        ClientFeatures.model_validate(data)
    assert error_fields(exc.value) == {"age"}


def test_batch_must_not_be_empty():
    with pytest.raises(ValidationError):
        BatchRequest.model_validate({"clients": []})


def test_frame_from_schema_feeds_the_model(model_file: Path):
    predictor = Predictor.from_params(model_path=model_file)
    clients = [ClientFeatures.model_validate(client(age=a)) for a in (25, 60)]
    preds = predictor.predict(clients_to_frame(clients))
    assert len(preds) == 2
