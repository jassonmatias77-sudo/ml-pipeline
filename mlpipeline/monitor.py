"""Monitoramento: drift de atributos e registro de predições."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

LIMIAR_Z = 3.0  # |z| de um atributo acima disso = evidência de shift


def verificar_drift(
    X_lote: np.ndarray, estatisticas_treino: dict, limiar: float = LIMIAR_Z
) -> dict:
    """Compara média do lote com a do treino, em desvios-padrão do treino.

    Retorna score máximo |z|, lista de atributos em drift e veredito.
    """
    media_treino = np.asarray(estatisticas_treino["media"], dtype=float)
    std_treino = np.asarray(estatisticas_treino["std"], dtype=float)
    std_treino = np.where(std_treino == 0, 1.0, std_treino)  # evita divisão por 0
    z = np.abs(X_lote.mean(axis=0) - media_treino) / std_treino
    em_drift = [int(i) for i in np.where(z > limiar)[0]]
    return {
        "n_atributos": int(z.shape[0]),
        "score_max_z": float(z.max()),
        "atributos_em_drift": em_drift,
        "drift": len(em_drift) > 0,
        "limiar_z": limiar,
    }


def registrar_predicao(caminho: str | Path, linha: dict) -> None:
    """Log JSONL de predições para auditoria e reanálise."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    linha = {"ts": time.time(), **linha}
    with caminho.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(linha, ensure_ascii=False) + "\n")