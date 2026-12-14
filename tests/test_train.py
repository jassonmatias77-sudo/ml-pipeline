"""Testes de features e treinamento (subconjunto para velocidade)."""
import unittest

import numpy as np

from mlpipeline import data, features, train


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = data.carregar()
        cls.X_t, cls.X_v, cls.y_t, cls.y_v = data.split(cls.X, cls.y)

    def test_identidade_nao_altera(self):
        a, b, desc = features.gerar_features(self.X_t, self.X_v, "identidade")
        np.testing.assert_array_equal(a, self.X_t)
        self.assertEqual(desc["modo"], "identidade")

    def test_pca_reduz_dimensoes(self):
        a, b, desc = features.gerar_features(self.X_t, self.X_v, "pca")
        self.assertLess(a.shape[1], self.X_t.shape[1])
        self.assertEqual(a.shape[0], self.X_t.shape[0])
        self.assertGreater(desc["variancia_explicada"], 0.9)

    def test_modo_invalido(self):
        with self.assertRaises(ValueError):
            features.gerar_features(self.X_t, self.X_v, "magia")


class TestTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = data.carregar()
        # subconjunto pequeno e balanceado por classe para testes rápidos
        idx = np.concatenate(
            [np.where(y == c)[0][:30] for c in range(10)]
        )
        cls.X, cls.y = X[idx], y[idx]
        cls.X_t, cls.X_v, cls.y_t, cls.y_v = data.split(cls.X, cls.y)

    def test_comparacao_cobre_o_zoo(self):
        res = train.comparar(self.X_t, self.y_t, self.X_v, self.y_v, cv=2)
        self.assertEqual(set(res), {"regressao_logistica", "arvore_casual", "svm_rbf", "knn"})
        for m in res.values():
            self.assertGreaterEqual(m["acuracia_teste"], 0.0)
            self.assertLessEqual(m["acuracia_teste"], 1.0)

    def test_selecao_escolhe_o_melhor_cv(self):
        res = train.comparar(self.X_t, self.y_t, self.X_v, self.y_v, cv=2)
        melhor = train.selecionar(res)
        self.assertEqual(
            melhor, max(res, key=lambda n: res[n]["cv_media"])
        )

    def test_treinar_melhor_retorna_modelo_ajustado(self):
        modelo = train.treinar_melhor(self.X_t, self.y_t, "knn")
        pred = modelo.predict(self.X_v[:5])
        self.assertEqual(len(pred), 5)


if __name__ == "__main__":
    unittest.main()