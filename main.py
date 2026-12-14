"""CLI do pipeline de ML.

Uso:
    python main.py train                      # pipeline completo + evidência
    python main.py train --features pca       # com redução de dimensionalidade
    python main.py monitor                    # drift do conjunto de teste vs treino
    python main.py monitor --batch lote.csv   # drift de um lote novo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mlpipeline import data, features, monitor, registry, train


def cmd_train(args) -> int:
    dir_modelos = Path(args.dir)
    X, y = data.carregar()
    exploratorio = data.eda(X, y)
    X_treino, X_teste, y_treino, y_teste = data.split(X, y)
    hash_dados = data.hash_conjunto(X, y)

    X_treino_t, X_teste_t, desc = features.gerar_features(
        X_treino, X_teste, modo=args.features
    )

    comparacao = train.comparar(X_treino_t, y_treino, X_teste_t, y_teste)
    melhor = train.selecionar(comparacao)
    modelo = train.treinar_melhor(X_treino_t, y_treino, melhor)

    reg = registry.RegistroModelos(dir_modelos=dir_modelos)
    entrada = reg.registrar(
        nome=melhor,
        modelo=modelo,
        metricas=comparacao[melhor],
        descricao_features=desc,
        hash_dados=hash_dados,
    )

    stats = data.estatisticas_por_atributo(X_treino_t)
    dir_modelos.joinpath("estatisticas_treino.json").write_text(
        json.dumps(stats), encoding="utf-8"
    )
    drift_teste = monitor.verificar_drift(X_teste_t, stats)

    evidencia = {
        "dataset": {"n_amostras": exploratorio["n_amostras"], "n_atributos": exploratorio["n_atributos"], "hash": hash_dados[:16]},
        "exploratorio": exploratorio,
        "features": desc,
        "comparacao": comparacao,
        "melhor_modelo": melhor,
        "registro": {"versao": entrada["versao"], "hash_modelo": entrada["hash_modelo"][:16]},
        "drift_treino_vs_teste": drift_teste,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/evidencia.json").write_text(
        json.dumps(evidencia, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"amostras: {exploratorio['n_amostras']} | atributos: {exploratorio['n_atributos']}")
    for nome, m in comparacao.items():
        marca = " <== melhor" if nome == melhor else ""
        print(f"  {nome:22s} cv={m['cv_media']:.3f}±{m['cv_std']:.3f} teste={m['acuracia_teste']:.3f}{marca}")
    print(f"registro: v{entrada['versao']} ({entrada['artefato']})")
    print(f"drift treino->teste: {'SIM' if drift_teste['drift'] else 'não'} (max z={drift_teste['score_max_z']:.2f})")
    print("evidência: data/evidencia.json")
    return 0


def cmd_monitor(args) -> int:
    dir_modelos = Path(args.dir)
    stats_path = dir_modelos / "estatisticas_treino.json"
    if not stats_path.exists():
        print("sem estatísticas de treino — rode `python main.py train` primeiro", file=sys.stderr)
        return 1
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    if args.batch:
        X_lote = np.loadtxt(args.batch, delimiter=",", ndmin=2)
    else:
        X, _ = data.carregar()
        _, X_teste, _, _ = data.split(X, _)
        X_lote = X_teste

    resultado = monitor.verificar_drift(X_lote, stats)
    monitor.registrar_predicao(
        dir_modelos / "monitor.jsonl",
        {"origem": args.batch or "teste", **{k: v for k, v in resultado.items() if k != "atributos_em_drift"}, "n_drift": len(resultado["atributos_em_drift"])},
    )
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline de ML com evidência medida")
    parser.add_argument("--dir", default="modelos", help="diretório do registro/modelos")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="pipeline completo")
    p_train.add_argument("--features", choices=("identidade", "pca"), default="identidade")
    p_train.set_defaults(func=cmd_train)

    p_mon = sub.add_parser("monitor", help="detecção de drift")
    p_mon.add_argument("--batch", default=None, help="CSV com lote novo (linhas=amostras)")
    p_mon.set_defaults(func=cmd_monitor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())