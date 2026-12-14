"""Testes do registro de modelos e do monitor de drift."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from mlpipeline import data, monitor, registry


class TestRegistry(unittest.TestCase):
    def _modelo(self):
        X, y = data.carregar()
        m = LogisticRegression(max_iter=1000)
        m.fit(X[:100], y[:100])
        return m

    def test_versionamento_incremental(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = registry.RegistroModelos(dir_modelos=tmp)
            e1 = reg.registrar("a", self._modelo(), {"cv": 0.9}, {"modo": "identidade"}, "h1")
            e2 = reg.registrar("b", self._modelo(), {"cv": 0.8}, {"modo": "identidade"}, "h2")
            self.assertEqual(e1["versao"], 1)
            self.assertEqual(e2["versao"], 2)
            self.assertEqual(len(reg.listar()), 2)
            self.assertEqual(reg.ultimo()["versao"], 2)

    def test_roundtrip_com_verificacao_de_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = registry.RegistroModelos(dir_modelos=tmp)
            entrada = reg.registrar("a", self._modelo(), {}, {"modo": "identidade"}, "h")
            carregado = reg.carregar_modelo(entrada)
            self.assertTrue(hasattr(carregado, "predict"))

    def test_artefato_corrompido_e_rejeitado(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = registry.RegistroModelos(dir_modelos=tmp)
            entrada = reg.registrar("a", self._modelo(), {}, {"modo": "identidade"}, "h")
            artefato = Path(tmp) / entrada["artefato"]
            artefato.write_bytes(b"lixo")
            with self.assertRaises(ValueError):
                reg.carregar_modelo(entrada)

    def test_registro_vazio(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = registry.RegistroModelos(dir_modelos=tmp)
            self.assertIsNone(reg.ultimo())
            with self.assertRaises(FileNotFoundError):
                reg.carregar_modelo()


class TestMonitor(unittest.TestCase):
    def setUp(self):
        self.X, _ = data.carregar()
        self.stats = data.estatisticas_por_atributo(self.X)

    def test_sem_drift_nos_dados_de_treino(self):
        r = monitor.verificar_drift(self.X[:200], self.stats)
        self.assertFalse(r["drift"])
        self.assertEqual(r["atributos_em_drift"], [])

    def test_drift_detectado_em_lote_deslocado(self):
        lote = self.X[:200] + 50.0  # shift artificial em todos os atributos
        r = monitor.verificar_drift(lote, self.stats)
        self.assertTrue(r["drift"])
        self.assertGreater(r["score_max_z"], 3.0)
        self.assertEqual(len(r["atributos_em_drift"]), 64)

    def test_drift_parcial(self):
        lote = self.X[:200].copy()
        lote[:, 5] += 50.0  # só o atributo 5 desloca
        r = monitor.verificar_drift(lote, self.stats)
        self.assertTrue(r["drift"])
        self.assertIn(5, r["atributos_em_drift"])

    def test_log_de_predicoes(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "mon.jsonl"
            monitor.registrar_predicao(caminho, {"pred": 3})
            monitor.registrar_predicao(caminho, {"pred": 7})
            linhas = caminho.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(linhas), 2)


if __name__ == "__main__":
    unittest.main()