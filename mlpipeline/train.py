"""Treinamento: zoo de modelos, comparação por validação cruzada e seleção."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

SEED = 42


def zoo() -> dict:
    """Modelos comparados — cada um com semente fixa (reprodutível)."""
    return {
        "regressao_logistica": LogisticRegression(max_iter=2000, random_state=SEED),
        "arvore_casual": RandomForestClassifier(
            n_estimators=100, random_state=SEED, n_jobs=-1
        ),
        "svm_rbf": SVC(random_state=SEED),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }


def comparar(
    X_treino: np.ndarray,
    y_treino: np.ndarray,
    X_teste: np.ndarray,
    y_teste: np.ndarray,
    cv: int = 3,
) -> dict:
    """Compara todos os modelos: CV estratificada no treino + métricas no teste."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    resultados = {}
    for nome, modelo in zoo().items():
        cv_scores = cross_val_score(modelo, X_treino, y_treino, cv=skf)
        modelo.fit(X_treino, y_treino)
        pred = modelo.predict(X_teste)
        resultados[nome] = {
            "cv_media": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "acuracia_teste": float(accuracy_score(y_teste, pred)),
            "f1_macro_teste": float(f1_score(y_teste, pred, average="macro")),
        }
    return resultados


def selecionar(resultados: dict) -> str:
    """Melhor modelo por média de CV (critério declarado, sem surpresas)."""
    return max(resultados, key=lambda nome: resultados[nome]["cv_media"])


def treinar_melhor(
    X_treino: np.ndarray, y_treino: np.ndarray, nome: str
):
    modelos = zoo()
    modelo = modelos[nome]
    modelo.fit(X_treino, y_treino)
    return modelo