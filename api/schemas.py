"""Schémas Pydantic de l'API : ce qu'un client envoie et ce que l'API renvoie.

Un client = les 19 features du modèle, avec les noms du fichier UCI. ``duration`` est refusée :
elle n'est connue qu'après l'appel (fuite de données), le modèle ne l'utilise pas.

Quatre noms contiennent un point (``emp.var.rate``…), invalide pour un attribut Python : le champ
s'appelle ``emp_var_rate`` dans le code et ``emp.var.rate`` dans le JSON (alias). Le DataFrame
passé au modèle est reconstruit avec les alias (``model_dump(by_alias=True)``).
"""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

Job = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
Marital = Literal["divorced", "married", "single", "unknown"]
Education = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
YesNoUnknown = Literal["no", "yes", "unknown"]
Contact = Literal["cellular", "telephone"]
# jan et feb n'apparaissent pas dans les données, mais restent des mois valides.
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri"]
Poutcome = Literal["failure", "nonexistent", "success"]

EXAMPLE_CLIENT: dict[str, object] = {
    "age": 40,
    "job": "admin.",
    "marital": "single",
    "education": "unknown",
    "default": "unknown",
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "month": "nov",
    "day_of_week": "fri",
    "campaign": 2,
    "pdays": 6,
    "previous": 1,
    "poutcome": "success",
    "emp.var.rate": -1.1,
    "cons.price.idx": 94.767,
    "cons.conf.idx": -50.8,
    "euribor3m": 1.028,
    "nr.employed": 4963.6,
}
"""Client d'exemple (affiché dans Swagger, réutilisé par les tests)."""


class ClientFeatures(BaseModel):
    """Les 19 features d'un client, avec les noms et modalités du fichier UCI.

    Les bornes ne portent que sur ce qui est impossible (âge négatif, 0 appel…). Les variables
    macro-économiques ne sont pas bornées : en production, elles peuvent sortir des valeurs vues
    à l'entraînement (c'est le drift), et le modèle doit quand même répondre.
    """

    # extra="forbid" : un champ inconnu (duration, faute de frappe) donne une erreur 422.
    # allow_inf_nan=False : NaN et Infinity sont refusés.
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [EXAMPLE_CLIENT]},
    )

    age: int = Field(ge=0, le=120, description="Âge du client")
    job: Job
    marital: Marital
    education: Education
    default: YesNoUnknown = Field(description="Crédit en défaut ?")
    housing: YesNoUnknown = Field(description="Prêt immobilier ?")
    loan: YesNoUnknown = Field(description="Prêt personnel ?")
    contact: Contact
    month: Month = Field(description="Mois du dernier contact")
    day_of_week: DayOfWeek = Field(description="Jour du dernier contact")
    campaign: int = Field(ge=1, description="Nombre d'appels pendant cette campagne")
    pdays: int = Field(ge=0, le=999, description="Jours depuis le dernier contact (999 = jamais)")
    previous: int = Field(ge=0, description="Nombre de contacts avant cette campagne")
    poutcome: Poutcome = Field(description="Résultat de la campagne précédente")
    emp_var_rate: float = Field(alias="emp.var.rate", description="Variation du taux d'emploi")
    cons_price_idx: float = Field(alias="cons.price.idx", description="Indice des prix")
    cons_conf_idx: float = Field(alias="cons.conf.idx", description="Indice de confiance")
    euribor3m: float = Field(description="Taux Euribor 3 mois")
    nr_employed: float = Field(alias="nr.employed", description="Nombre d'employés (milliers)")


class PredictionResponse(BaseModel):
    """Réponse pour un client."""

    probability: float = Field(ge=0.0, le=1.0, description="Probabilité de souscription")
    decision: Literal["yes", "no"] = Field(description="« yes » si probability >= threshold")
    threshold: float = Field(ge=0.0, le=1.0, description="Seuil de décision (params.yaml)")


class BatchRequest(BaseModel):
    """Plusieurs clients à scorer en un seul appel."""

    model_config = ConfigDict(extra="forbid")

    clients: list[ClientFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    """Une réponse par client, dans l'ordre de la requête."""

    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """État du service."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_type: str | None = Field(default=None, description="Classe du modèle, ex. RandomForest")


def clients_to_frame(clients: list[ClientFeatures]) -> pd.DataFrame:
    """Reconstruit le DataFrame attendu par le modèle, avec les noms de colonnes d'origine.

    Args:
        clients: Clients validés par Pydantic.

    Returns:
        Une ligne par client, colonnes ``age``, ``emp.var.rate``… (alias).
    """
    return pd.DataFrame([c.model_dump(by_alias=True) for c in clients])
