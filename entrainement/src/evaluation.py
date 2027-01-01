"""Fonctions communes aux notebooks de modélisation : données, métriques, MLflow."""

import time

import mlflow
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    COLONNES_EXCLUES,
    COUT_FN,
    COUT_FP,
    DATASET_PATH,
    EXPERIMENT_NAME,
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_TRACKING_URI,
    N_SPLITS,
    RANDOM_STATE,
    SEUIL_DEFAUT,
    SEUILS,
    TARGET,
    TEST_SIZE,
)


def charger_train_test():
    """Charge le dataset et met 20 % des clients de côté (test), en gardant 8 % de défauts
    des deux côtés (stratify)."""
    dataset = pd.read_parquet(DATASET_PATH)
    # Colonnes exclues : voir COLONNES_EXCLUES dans config.py. Tout en float64 : une colonne
    # entière ne peut pas contenir de NaN, ce qui gênerait MLflow quand on enverra des données
    # au modèle sauvegardé.
    X = dataset.drop(columns=[TARGET, *COLONNES_EXCLUES]).astype("float64")
    y = dataset[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def cout_metier(y_vrai, y_predit):
    """Coût moyen par client : (10 x FN + 1 x FP) / nombre de clients."""
    # ravel() met la matrice 2x2 à plat : TN, FP, FN, TP. Le « _ » marque ce qu'on n'utilise pas.
    _tn, fp, fn, _tp = confusion_matrix(y_vrai, y_predit, labels=[0, 1]).ravel()
    return (COUT_FN * fn + COUT_FP * fp) / len(y_vrai)


def couts_par_seuil(y_vrai, proba):
    """Coût métier pour chaque seuil de SEUILS (index = seuil)."""
    couts = {seuil: cout_metier(y_vrai, (proba >= seuil).astype(int)) for seuil in SEUILS}
    return pd.Series(couts, name="cout_metier")


def score_metier(modele, X, y):
    """Score pour GridSearchCV : moins le coût au meilleur seuil (GridSearchCV garde le score
    le plus haut, et pour un coût, plus bas = mieux)."""
    proba = modele.predict_proba(X)[:, 1]
    return -couts_par_seuil(y, proba).min()


def calculer_metriques(y_vrai, proba, seuil=SEUIL_DEFAUT):
    """Métriques d'un modèle à partir de ses probabilités de défaut."""
    # Probabilité >= seuil -> classe 1 (défaut, crédit refusé)
    y_predit = (proba >= seuil).astype(int)
    return {
        "auc": roc_auc_score(y_vrai, proba),
        "accuracy": accuracy_score(y_vrai, y_predit),
        "recall": recall_score(y_vrai, y_predit, zero_division=0),
        "f1": f1_score(y_vrai, y_predit, zero_division=0),
        "cout_metier": cout_metier(y_vrai, y_predit),
    }


def parametres_fit(y, nom_poids=None):
    """Paramètres à passer à fit(). Pour un modèle sans class_weight (le MLP), on donne à chaque
    client un poids « balanced » : un défaut compte autant que ~11 bons clients."""
    if nom_poids is None:
        return {}
    return {nom_poids: compute_sample_weight("balanced", y)}


def evaluer_cv(modele, X, y, seuil=SEUIL_DEFAUT, nom_poids=None):
    """Validation croisée stratifiée : entraîne et évalue le modèle sur chaque pli,
    puis renvoie la moyenne et l'écart-type de chaque métrique."""
    plis = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for idx_train, idx_val in plis.split(X, y):
        modele_pli = clone(modele)  # un modèle neuf, non entraîné, à chaque pli
        y_pli = y.iloc[idx_train]
        debut = time.perf_counter()
        modele_pli.fit(X.iloc[idx_train], y_pli, **parametres_fit(y_pli, nom_poids))
        duree = time.perf_counter() - debut
        proba = modele_pli.predict_proba(X.iloc[idx_val])[:, 1]  # colonne 1 = proba de défaut
        metriques = calculer_metriques(y.iloc[idx_val], proba, seuil)
        metriques["fit_time_s"] = duree
        scores.append(metriques)

    scores = pd.DataFrame(scores)
    resultat = {}
    for nom in scores.columns:
        resultat[f"cv_{nom}_mean"] = scores[nom].mean()
        resultat[f"cv_{nom}_std"] = scores[nom].std()
    return resultat


def configurer_mlflow():
    """Pointe MLflow vers la base du projet et active l'experiment (créé au premier appel)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=MLFLOW_ARTIFACTS_DIR.as_uri(),
            tags={"mlflow.note.content": "Scoring crédit Prêt à dépenser : comparaison des "
                                         "modèles de prédiction du défaut de paiement."},
        )
    return mlflow.set_experiment(EXPERIMENT_NAME)
