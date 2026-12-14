"""API de inferência (FastAPI opcional) sobre o último modelo registrado.

    pip install -r requirements-api.txt
    uvicorn serve:app --port 8001

A API carrega o modelo do registro e valida o hash do artefato antes de
usar — modelo corrompido nunca é servido.
"""
from __future__ import annotations

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise SystemExit("FastAPI não instalado: pip install -r requirements-api.txt") from exc

from mlpipeline import registry

app = FastAPI(title="ml-pipeline inference", version="1.0.0")
_reg = registry.RegistroModelos()
_modelo = None
_entrada = None


def _garantir_modelo():
    global _modelo, _entrada
    if _modelo is None:
        _entrada = _reg.ultimo()
        if _entrada is None:
            raise HTTPException(status_code=503, detail="nenhum modelo registrado")
        _modelo = _reg.carregar_modelo(_entrada)
    return _modelo, _entrada


class PredicaoRequest(BaseModel):
    x: list[float] = Field(..., description="vetor de atributos do dataset")


@app.get("/health")
def health() -> dict:
    try:
        modelo, entrada = _garantir_modelo()
        return {"status": "ok", "modelo": entrada["nome"], "versao": entrada["versao"]}
    except HTTPException:
        return {"status": "sem_modelo"}


@app.get("/modelo")
def modelo_info() -> dict:
    _, entrada = _garantir_modelo()
    return {k: entrada[k] for k in ("versao", "nome", "metricas", "hash_modelo", "hash_dados")}


@app.post("/predict")
def predict(req: PredicaoRequest) -> dict:
    modelo, entrada = _garantir_modelo()
    if entrada["features"]["modo"] != "identidade":
        raise HTTPException(
            status_code=422,
            detail="modelo treinado com PCA: a API de identidade não serve este artefato",
        )
    if len(req.x) != 64:
        raise HTTPException(status_code=422, detail=f"esperado 64 atributos, recebido {len(req.x)}")
    import numpy as np

    pred = int(modelo.predict(np.asarray([req.x]))[0])
    return {"predicao": pred, "modelo_versao": entrada["versao"]}