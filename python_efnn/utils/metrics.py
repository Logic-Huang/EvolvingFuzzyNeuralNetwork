"""Metrics helpers for EFNN."""

from __future__ import annotations

import numpy as np

from python_efnn.third_layer import terceira_camada


Array = np.ndarray


def rmse(y_true: Array, y_pred: Array) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def model_accuracy(
    x_validacao: Array,
    y_teste: Array,
    rede: dict,
    best_selected_vars=None,
    indices_selecionados=None,
    normalizarz: bool = False,
    tipofuncao_pertinencia: str = "gaussmf",
    tipo_neuronio: str = "unineuron",
    tipo_neuronio_saida: str = "sigmoid",
) -> float:
    y_saida = terceira_camada(
        x_validacao,
        rede,
        best_selected_vars,
        indices_selecionados,
        normalizarz,
        tipofuncao_pertinencia,
        tipo_neuronio,
        tipo_neuronio_saida,
        opcao="classification",
    )
    return rmse(y_teste, y_saida)
