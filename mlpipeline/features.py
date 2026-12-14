"""Engenharia de atributos (opcional e determinística)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def gerar_features(
    X_treino: np.ndarray, X_alvo: np.ndarray, modo: str = "identidade", seed: int = 42
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Ajusta a transformação nos dados de treino e aplica nos dois conjuntos.

    Retorna (X_treino_trans, X_alvo_trans, descricao) — a descrição vai para o
    registro do modelo (reprodutibilidade).
    """
    if modo == "identidade":
        return X_treino, X_alvo, {"modo": "identidade", "n_componentes": int(X_treino.shape[1])}
    if modo == "pca":
        pca = PCA(n_components=0.95, random_state=seed)
        Xt = pca.fit_transform(X_treino)
        Xa = pca.transform(X_alvo)
        return Xt, Xa, {
            "modo": "pca",
            "n_componentes": int(Xt.shape[1]),
            "variancia_explicada": float(pca.explained_variance_ratio_.sum()),
        }
    raise ValueError(f"modo desconhecido: {modo!r} (use identidade|pca)")