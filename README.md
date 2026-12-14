# ml-pipeline

Pipeline de machine learning completo com **evidência medida**: preparação de dados, análise exploratória, engenharia de atributos, comparação de modelos por validação cruzada, seleção declarada, versionamento com verificação de hash, API de inferência e monitoramento de drift.

Dataset: Digits classification (1.797 amostras, 64 atributos, 10 classes — embutido no scikit-learn, sem rede). O objetivo é demonstrar o **ciclo de engenharia**, não o recorde no dataset.

## Resultado medido da demonstração de referência

Execução de 2026-12-14 (`samples/evidencia.json`, regenerável com `python main.py train`):

| Modelo | CV (média±std) | Acurácia teste |
|---|---|---|
| regressão logística | 0.960±0.005 | 0.958 |
| árvore casual | 0.974±0.005 | 0.961 |
| **SVM RBF (selecionado)** | **0.987±0.004** | **0.992** |
| kNN | 0.981±0.005 | 0.983 |

- F1 macro no teste: 0.992 · Split 80/20 estratificado, semente fixa (reprodutível)
- Drift treino→teste: não detectado (max z = 0.19, limiar 3.0)
- Registro: modelo v2 com hash SHA-256 do artefato e dos dados
- Testes: 22 (unittest) · API de inferência verificada (predição correta + 422 para dimensão inválida)

## Arquitetura

```
data.py      carga determinística + split estratificado + EDA + estatísticas
features.py  engenharia de atributos opcional (identidade | PCA 95% variância)
train.py     zoo de 4 modelos, CV estratificada, comparação e seleção
registry.py  versionamento JSON: métricas + hashes (dados e artefato)
monitor.py   drift por atributo (z-score vs treino) + log JSONL de predições
serve.py     API FastAPI opcional — valida hash antes de servir o modelo
main.py      CLI: train | monitor [--batch lote.csv]
```

## Como rodar

```bash
pip install -r requirements.txt

python main.py train                    # pipeline completo → data/evidencia.json
python main.py train --features pca     # com PCA (a API de identidade recusa)
python main.py monitor                  # drift do teste vs treino
python main.py monitor --batch lote.csv # drift de um lote novo

# testes
python -m unittest discover -s tests -v

# API de inferência (opcional)
pip install -r requirements-api.txt
uvicorn serve:app --port 8001
# GET /health · GET /modelo · POST /predict {"x": [64 floats]}
```

## Decisões de engenharia (e por quê)

1. **Critério de seleção declarado**: melhor média de CV, sem escolha a posteriori no teste.
2. **Hash em tudo**: dados de entrada e artefato serializado — dá para provar qual modelo gerou qual saída (auditoria sem servidor de modelos).
3. **Modelo corrompido nunca é servido**: a API verifica o hash antes do load.
4. **Drift simples e honesto**: z-score por atributo contra as estatísticas do treino; limiar declarado (3.0). Não simula um sistema de monitoramento completo.
5. **Dataset offline**: sem download, sem rede, mesmo resultado em qualquer máquina com as mesmas versões.

## Limitações conhecidas

- Digits é um dataset de brinquedo: as métricas não generalizam para problemas reais — o valor está no ciclo completo demonstrado.
- O monitor compara médias por atributo; não captura drift de correlação nem de rótulo (label shift).
- Registro local em disco; integração com MLflow/S3 fica fora do escopo (a interface `RegistroModelos` é o ponto de extensão).
- PCA muda a dimensão de entrada: a API atual só serve modelos em modo identidade (decisão explícita, não bug).

## Licença

MIT — ver [LICENSE](LICENSE).

---
Parte do portfólio de [J.M. Pedrosa — Engenharia de IA](https://github.com/jassonmatias77-sudo).