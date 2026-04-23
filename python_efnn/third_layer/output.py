"""Python port of MATLAB third-layer output routines.

Target MATLAB files:
- ThirdLayer/terceiraCamada.m
- ThirdLayer/terceiraCamadaAHN.m
- Neurons/neuronioSaidaW.m
- Neurons/activationNeuron.m
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from python_efnn.second_layer.bolasso import _compute_z


Array = np.ndarray


def _as_2d(x: Array) -> Array:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def _zscore(x: Array) -> Array:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0.0] = 1.0
    return (x - mu) / sd


def _activation_neuron(x: Array, w: Array, funcao: str) -> Array:
    x = _as_2d(x)
    w = _as_2d(w)
    temp = x @ w
    f = (funcao or "linear").lower()

    if f in ("linear",):
        return temp
    if f in ("sig", "sigmoid"):
        return 1.0 / (1.0 + np.exp(-temp))
    if f in ("sin", "sine"):
        return np.sin(temp)
    if f == "relu":
        return np.maximum(0.0, temp)
    if f == "leakyrelu":
        return np.maximum(0.01 * temp, temp)
    if f == "elu":
        return np.where(temp > 0.0, temp, 0.01 * (np.exp(temp) - 1.0))
    if f in ("soft-max", "softmax"):
        x_shift = temp - np.max(temp, axis=1, keepdims=True)
        ex = np.exp(x_shift)
        return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)

    # fallback behavior mirrors linear output when unknown
    return temp


def neuronio_saida_w(x: Array, w: Array, funcao: str) -> Array:
    return _activation_neuron(x, w, funcao)


def terceira_camada(
    x_validacao: Array,
    rede: Dict[str, Any],
    best_selected_vars: Optional[Array],
    indices_selecionados: Optional[Array],
    normalizarz: bool,
    tipofuncao_pertinencia: str,
    tipo_neuronio: str,
    tipo_neuronio_saida: str,
    opcao: str = "classification",
) -> Array:
    """Port of MATLAB `terceiraCamada`.

    Uses first/second-layer state in ``rede`` and returns network output.
    """
    x_validacao = _as_2d(x_validacao)

    z, _a_last = _compute_z(x_validacao, rede, tipofuncao_pertinencia, tipo_neuronio)

    if indices_selecionados is not None and np.asarray(indices_selecionados).size > 0:
        z = z[:, np.asarray(indices_selecionados, dtype=int)]

    if normalizarz:
        z = _zscore(z)

    if best_selected_vars is not None and np.asarray(best_selected_vars).size > 0:
        z = z[:, np.asarray(best_selected_vars, dtype=int)]

    if (tipo_neuronio_saida or "").lower() != "raf":
        z = np.hstack([np.ones((z.shape[0], 1)), z])

    if opcao == "multclass" and np.asarray(rede.get("vm", [])).size > 0:
        w = rede["vm"]
    else:
        w = rede["v"]

    return neuronio_saida_w(z, w, tipo_neuronio_saida)


def terceira_camada_ahn(
    x_validacao: Array,
    rede: Dict[str, Any],
    best_selected_vars: Optional[Array],
    indices_selecionados: Optional[Array],
    tipofuncao_pertinencia: str,
    tipo_neuronio: str,
    tipo_neuronio_saida: str,
    ahn_predictor: Any,
) -> Array:
    """Port of MATLAB `terceiraCamadaAHN`.

    Parameters
    ----------
    ahn_predictor:
        Callable compatible with ``predict(model, z_with_bias_and_norm)``.
    """
    x_validacao = _as_2d(x_validacao)
    z, _a_last = _compute_z(x_validacao, rede, tipofuncao_pertinencia, tipo_neuronio)

    if best_selected_vars is not None and np.asarray(best_selected_vars).size > 0:
        z = z[:, np.asarray(best_selected_vars, dtype=int)]

    z = np.hstack([np.ones((z.shape[0], 1)), z])
    denom = np.sum(z, axis=1, keepdims=True)
    denom[denom == 0.0] = 1.0
    z = z / denom

    if callable(ahn_predictor):
        return np.asarray(ahn_predictor(z))
    if hasattr(ahn_predictor, "predict"):
        return np.asarray(ahn_predictor.predict(z))
    raise TypeError("ahn_predictor must be callable or expose .predict(z)")
