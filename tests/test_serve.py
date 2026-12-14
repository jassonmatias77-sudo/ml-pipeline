"""Smoke test da API de inferência (pula se FastAPI/httpx não existirem)."""
import unittest

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi não instalado")
class TestServe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import serve

        cls.client = TestClient(serve.app)

    def test_health_com_modelo(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertIn(r.json()["status"], ("ok", "sem_modelo"))

    def test_predict_dimensao_errada(self):
        r = self.client.post("/predict", json={"x": [1.0, 2.0, 3.0]})
        # 422 (dimensão) ou 503 (sem modelo) — nunca 500
        self.assertIn(r.status_code, (422, 503))


if __name__ == "__main__":
    unittest.main()