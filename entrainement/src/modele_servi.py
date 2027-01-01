"""Le modèle servi par MLflow : LightGBM optimisé + seuil métier.

MLflow enregistre ce FICHIER (méthode « models from code ») au lieu d'un objet Python figé :
le code reste lisible et versionné, et rien d'inconnu n'est exécuté au rechargement.
Il n'est pas importé par les notebooks : on donne son chemin à mlflow.pyfunc.log_model.
"""

import mlflow
import numpy as np
import pandas as pd


class ScoringCredit(mlflow.pyfunc.PythonModel):
    """Renvoie, pour chaque client, sa probabilité de défaut et la décision de crédit."""

    def load_context(self, context):
        # Appelé une fois au chargement : on récupère le LightGBM et le seuil enregistrés
        # avec le modèle (artifacts et model_config de log_model)
        self.modele = mlflow.lightgbm.load_model(context.artifacts["lightgbm"])
        self.seuil = context.model_config["seuil"]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.modele.predict_proba(model_input)[:, 1]  # colonne 1 = proba de défaut
        return pd.DataFrame({
            "proba_defaut": proba,
            "decision": np.where(proba >= self.seuil, "refusé", "accordé"),
        })


# Indique à MLflow quel objet servir quand il charge ce fichier
mlflow.models.set_model(ScoringCredit())
