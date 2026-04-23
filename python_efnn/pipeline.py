"""Unified EFNN pipeline wrapper for offline and online workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from python_efnn.first_layer import primeira_camada_soda, primeira_camada_soda_evolving
from python_efnn.second_layer import segunda_camada_bolasso, segunda_camada_bolasso_evolving
from python_efnn.third_layer import terceira_camada


Array = np.ndarray


@dataclass
class EFNNConfig:
    # First layer
    gridsize: int = 8
    sigma: float = 0.1
    opcao: str = "classification"
    tipo_peso: str = "single"
    tipo_neuronio: str = "2nullunineuron"

    # Second layer
    normalizarz: bool = False
    gamma: float = 0.7
    bt: int = 16
    regularizar: bool = True
    tipofuncao_pertinencia: str = "gaussmf"
    tipo_neuronio_saida: str = "linear"
    maior: float = 1.0
    menor: float = -1.0
    forgettinfactor: float = 0.1


class EFNNPipeline:
    """High-level wrapper around first/second/third layer ports.

    This class keeps MATLAB-like ``rede`` state while exposing a cleaner API:
    - ``fit_offline``
    - ``update_online``
    - ``predict``
    """

    def __init__(self, config: Optional[EFNNConfig] = None):
        self.cfg = config or EFNNConfig()
        self.rede: Optional[dict[str, Any]] = None
        self.best_selected_vars: Optional[Array] = None
        self.indices_selecionados: Optional[Array] = None

    def fit_offline(self, x_train: Array, y_train: Array):
        self.rede, _fw = primeira_camada_soda(
            x_train,
            y_train,
            gridsize=self.cfg.gridsize,
            treinamento="Offline",
            sigma=self.cfg.sigma,
            opcao=self.cfg.opcao,
            tipo_peso=self.cfg.tipo_peso,
            tipo_neuronio=self.cfg.tipo_neuronio,
        )

        self.rede, self.best_selected_vars, self.indices_selecionados = segunda_camada_bolasso(
            x_train,
            y_train,
            self.rede,
            normalizarz=self.cfg.normalizarz,
            gamma=self.cfg.gamma,
            bt=self.cfg.bt,
            regularizar=self.cfg.regularizar,
            tipofuncao_pertinencia=self.cfg.tipofuncao_pertinencia,
            tipo_neuronio=self.cfg.tipo_neuronio,
            tipo_neuronio_saida=self.cfg.tipo_neuronio_saida,
            opcao=self.cfg.opcao,
            maior=self.cfg.maior,
            menor=self.cfg.menor,
            imprime_rules=False,
            membershipnames=None,
            primeiracamadaopcao="soda",
            forgettinfactor=self.cfg.forgettinfactor,
        )
        return self

    def update_online(self, x_stream: Array, y_stream: Array):
        if self.rede is None:
            raise RuntimeError("Call fit_offline() before update_online().")

        self.rede, _fw = primeira_camada_soda_evolving(
            x_stream,
            y_stream,
            gridsize=self.cfg.gridsize,
            treinamento="Updating",
            sigma=self.cfg.sigma,
            rede=self.rede,
            opcao=self.cfg.opcao,
            tipo_peso=self.cfg.tipo_peso,
            tipo_neuronio=self.cfg.tipo_neuronio,
        )

        self.rede, self.best_selected_vars, self.indices_selecionados = segunda_camada_bolasso_evolving(
            x_stream,
            y_stream,
            self.rede,
            normalizarz=self.cfg.normalizarz,
            gamma=self.cfg.gamma,
            bt=self.cfg.bt,
            regularizar=self.cfg.regularizar,
            tipofuncao_pertinencia=self.cfg.tipofuncao_pertinencia,
            tipo_neuronio=self.cfg.tipo_neuronio,
            tipo_neuronio_saida=self.cfg.tipo_neuronio_saida,
            opcao=self.cfg.opcao,
            maior=self.cfg.maior,
            menor=self.cfg.menor,
            primeiracamadaopcao="soda",
            forgettinfactor=self.cfg.forgettinfactor,
        )
        return self

    def predict(self, x: Array) -> Array:
        if self.rede is None:
            raise RuntimeError("Call fit_offline() before predict().")

        return terceira_camada(
            x,
            self.rede,
            best_selected_vars=self.best_selected_vars,
            indices_selecionados=self.indices_selecionados,
            normalizarz=self.cfg.normalizarz,
            tipofuncao_pertinencia=self.cfg.tipofuncao_pertinencia,
            tipo_neuronio=self.cfg.tipo_neuronio,
            tipo_neuronio_saida=self.cfg.tipo_neuronio_saida,
            opcao=self.cfg.opcao,
        )
