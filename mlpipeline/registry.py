"""Registro de modelos: versionamento leve, auditável e sem servidor.

Cada versão guarda: métricas, descrição das features, hash dos dados de
entrada e hash do artefato serializado — dá para provar qual modelo gerou
qual resultado, mesmo sem MLflow.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import joblib


class RegistroModelos:
    def __init__(
        self, dir_modelos: str | Path = "modelos", arquivo: str | Path | None = None
    ) -> None:
        self.dir = Path(dir_modelos)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.arquivo = Path(arquivo) if arquivo else self.dir / "registro.json"

    # ------------------------------------------------------------------ ler

    def _ler(self) -> list[dict]:
        if not self.arquivo.exists():
            return []
        return json.loads(self.arquivo.read_text(encoding="utf-8"))

    def ultimo(self) -> dict | None:
        entradas = self._ler()
        return entradas[-1] if entradas else None

    def listar(self) -> list[dict]:
        return self._ler()

    # ----------------------------------------------------------------- escrever

    def registrar(
        self,
        nome: str,
        modelo,
        metricas: dict,
        descricao_features: dict,
        hash_dados: str,
    ) -> dict:
        entradas = self._ler()
        versao = len(entradas) + 1
        caminho = self.dir / f"modelo_v{versao}.joblib"
        joblib.dump(modelo, caminho)
        hash_modelo = hashlib.sha256(caminho.read_bytes()).hexdigest()
        entrada = {
            "versao": versao,
            "criado_em": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "nome": nome,
            "metricas": metricas,
            "features": descricao_features,
            "hash_dados": hash_dados,
            "hash_modelo": hash_modelo,
            "artefato": caminho.name,
        }
        entradas.append(entrada)
        self.arquivo.write_text(
            json.dumps(entradas, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return entrada

    def carregar_modelo(self, entrada: dict | None = None):
        entrada = entrada or self.ultimo()
        if entrada is None:
            raise FileNotFoundError("registro vazio — rode `python main.py train`")
        blob = (self.dir / entrada["artefato"]).read_bytes()
        hash_ok = hashlib.sha256(blob).hexdigest() == entrada["hash_modelo"]
        if not hash_ok:
            raise ValueError(
                f"artefato v{entrada['versao']} corrompido: hash não confere"
            )
        return joblib.load(io.BytesIO(blob))