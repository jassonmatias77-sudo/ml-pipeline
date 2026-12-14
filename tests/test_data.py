"""Testes de dados: determinismo do split, hash e EDA."""
import unittest

import numpy as np

from mlpipeline import data


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = data.carregar()

    def test_carga_deterministica(self):
        self.assertEqual(self.X.shape, (1797, 64))
        self.assertEqual(len(self.y), 1797)

    def test_split_reprodutivel(self):
        a = data.split(self.X, self.y, seed=42)
        b = data.split(self.X, self.y, seed=42)
        for x1, x2 in zip(a, b):
            np.testing.assert_array_equal(x1, x2)

    def test_split_sem_vazamento_e_estratificado(self):
        X_treino, X_teste, y_treino, y_teste = data.split(self.X, self.y)
        self.assertEqual(len(X_treino) + len(X_teste), len(self.X))
        # todas as 10 classes presentes nos dois lados (estratificação)
        self.assertEqual(len(set(y_treino)), 10)
        self.assertEqual(len(set(y_teste)), 10)

    def test_hash_estavel_e_distinto(self):
        h1 = data.hash_conjunto(self.X, self.y)
        h2 = data.hash_conjunto(self.X, self.y)
        self.assertEqual(h1, h2)
        h3 = data.hash_conjunto(self.X[:100], self.y[:100])
        self.assertNotEqual(h1, h3)

    def test_eda_coerente(self):
        e = data.eda(self.X, self.y)
        self.assertEqual(e["n_amostras"], 1797)
        self.assertEqual(e["valores_ausentes"], 0)
        self.assertEqual(sum(e["distribuicao_classes"].values()), 1797)

    def test_estatisticas_por_atributo(self):
        s = data.estatisticas_por_atributo(self.X)
        self.assertEqual(len(s["media"]), 64)
        self.assertEqual(len(s["std"]), 64)


if __name__ == "__main__":
    unittest.main()