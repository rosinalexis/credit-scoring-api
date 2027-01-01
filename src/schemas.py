"""Format des données que l'API reçoit et renvoie. Pydantic les vérifie avant le modèle."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import EXEMPLE_PATH

# « float | None » sans valeur par défaut : le champ est obligatoire, mais il peut valoir null
Montant = Annotated[float, Field(gt=0)]
ScoreExterne = Annotated[float, Field(ge=0, le=1)]


class Client(BaseModel):
    """Le dossier complet d'un client. Une valeur inconnue s'écrit null, elle ne s'omet pas.

    Les noms et les unités sont ceux des données d'entraînement (Home Credit). Les durées sont en
    jours avant la demande, donc négatives.
    """

    model_config = ConfigDict(
        strict=True,  # "180000" (du texte) n'est pas accepté à la place de 180000
        extra="forbid",  # un champ inconnu est une erreur, pas une information ignorée
        allow_inf_nan=False,
        json_schema_extra={"examples": [json.loads(EXEMPLE_PATH.read_text(encoding="utf-8"))]},
    )

    AMT_INCOME_TOTAL: Montant = Field(description="Revenu annuel du client")
    AMT_CREDIT: Montant = Field(description="Montant du crédit demandé")
    AMT_ANNUITY: Montant | None = Field(description="Montant d'une échéance du crédit")
    AMT_GOODS_PRICE: Montant | None = Field(description="Prix du bien financé")
    DAYS_BIRTH: float = Field(
        ge=-100 * 365, le=-18 * 365, description="Âge en jours, négatif : entre 18 et 100 ans"
    )
    DAYS_EMPLOYED: Annotated[float, Field(le=0)] | None = Field(
        description="Ancienneté dans l'emploi en jours, négative ; null si sans emploi ou retraité"
    )
    # strict=False : accepte 2.0 pour 2 (format fréquent à la sortie de pandas), mais pas 2.5
    CNT_CHILDREN: int = Field(ge=0, le=20, strict=False, description="Nombre d'enfants")
    CNT_FAM_MEMBERS: Annotated[int, Field(ge=1, le=21, strict=False)] | None = Field(
        description="Nombre de personnes dans le foyer"
    )
    EXT_SOURCE_1: ScoreExterne | None = Field(description="Score externe 1, entre 0 et 1")
    EXT_SOURCE_2: ScoreExterne | None = Field(description="Score externe 2, entre 0 et 1")
    EXT_SOURCE_3: ScoreExterne | None = Field(description="Score externe 3, entre 0 et 1")
    autres_features: dict[str, float | None] = Field(
        description="Toutes les autres features du modèle (354), par nom"
    )

    @model_validator(mode="after")
    def verifier_emploi(self):
        """Un client ne peut pas travailler depuis plus longtemps qu'il n'est né."""
        if self.DAYS_EMPLOYED is not None and self.DAYS_EMPLOYED < self.DAYS_BIRTH:
            raise ValueError("DAYS_EMPLOYED est antérieur à la naissance (DAYS_BIRTH)")
        return self

    def vers_features(self) -> dict[str, float | None]:
        """Renvoie les 371 features du modèle, avec les 6 colonnes calculées au projet 6."""

        def ratio(haut, bas):
            return None if haut is None or bas is None else haut / bas

        return {
            **self.autres_features,
            **self.model_dump(exclude={"autres_features"}),
            "DAYS_EMPLOYED_ANOM": int(self.DAYS_EMPLOYED is None),
            "DAYS_EMPLOYED_PERC": ratio(self.DAYS_EMPLOYED, self.DAYS_BIRTH),
            "INCOME_CREDIT_PERC": ratio(self.AMT_INCOME_TOTAL, self.AMT_CREDIT),
            "INCOME_PER_PERSON": ratio(self.AMT_INCOME_TOTAL, self.CNT_FAM_MEMBERS),
            "ANNUITY_INCOME_PERC": ratio(self.AMT_ANNUITY, self.AMT_INCOME_TOTAL),
            "PAYMENT_RATE": ratio(self.AMT_ANNUITY, self.AMT_CREDIT),
        }


class Prediction(BaseModel):
    """La réponse de l'API."""

    proba_defaut: float = Field(description="Probabilité de défaut, entre 0 et 1")
    decision: Literal["accordé", "refusé"] = Field(description="Refusé à partir du seuil de 0,49")
