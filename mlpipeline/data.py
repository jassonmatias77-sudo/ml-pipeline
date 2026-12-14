"""Dados: carga determinística, split estratificado e análise exploratória."""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42


def carregar() -> tuple[np.ndarray, np.ndarray]:
    """Digits dataset (embutido no scikit-learn — sem rede)."""
    dados = load_digits()
    return dados.data, dados.target


def hash_conjunto(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()


def split(
    X: np.ndarray, y: np.ndarray, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )


def eda(X: np.ndarray, y: np.ndarray) -> dict:
    """Estatísticas descritivas para a seção de análise exploratória."""
    classes, contagens = np.unique(y, return_counts=True)
    return {
        "n_amostras": int(X.shape[0]),
        "n_atributos": int(X.shape[1]),
        "valores_ausentes": int(np.isnan(X).sum()),
        "duplicatas": int(X.shape[0] - np.unique(X, axis=0).shape[0]),
        "distribuicao_classes": {
            str(int(c)): int(n) for c, n in zip(classes, contagens)
        },
        "media_geral": float(X.mean()),
        "std_geral": float(X.std()),
        "min": float(X.min()),
        "max": float(X.max()),
    }


def estatisticas_por_atributo(X: np.ndarray) -> dict:
    """Média/desvio por atributo — baseline usado pelo monitor de drift."""
    return {
        "media": [float(v) for v in X.mean(axis=0)],
        "std": [float(v) for v in X.std(axis=0)],
    }