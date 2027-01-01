"""Chemins et constantes du projet : une seule source de vérité."""

from pathlib import Path

# Racine du dépôt, calculée depuis ce fichier : marche quel que soit le dossier de lancement
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATASET_PATH = DATA_PROCESSED_DIR / "dataset.parquet"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# Graine fixe pour que les résultats soient reproductibles d'une exécution à l'autre
RANDOM_STATE = 42

# Découpage et validation croisée
TARGET = "TARGET"
# Colonnes retirées des features :
# - SK_ID_CURR : un numéro de client n'apprend rien au modèle ;
# - CODE_GENDER : le sexe d'un client ne doit pas décider de son crédit (discrimination).
COLONNES_EXCLUES = ["SK_ID_CURR", "CODE_GENDER"]
TEST_SIZE = 0.2   # 20 % des clients mis de côté, jamais vus pendant la comparaison des modèles
N_SPLITS = 5      # nombre de plis de la validation croisée

# Coût métier (énoncé) : un faux négatif coûte 10 fois plus cher qu'un faux positif
COUT_FN = 10
COUT_FP = 1
SEUIL_DEFAUT = 0.5  # seuil de décision par défaut d'un predict()
SEUILS = [s / 100 for s in range(1, 100)]  # seuils testés : 0.01, 0.02, ..., 0.99

# MLflow : chemins absolus, sinon MLflow écrit dans le dossier d'où on lance la commande
MLFLOW_DB = ROOT_DIR / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
MLFLOW_ARTIFACTS_DIR = ROOT_DIR / "mlruns"
EXPERIMENT_NAME = "credit_scoring"
