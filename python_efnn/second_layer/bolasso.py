"""Python port of MATLAB second-layer Bolasso routines.

Target MATLAB files:
- SecondLayer/segundaCamadaBolasso.m
- SecondLayer/segundaCamadaBolassoEvolving.m
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from python_efnn.neurons import (
    andneuron as _andneuron,
    nullneuron as _nullneuron,
    nullunineuron as _nullunineuron,
    orneuron as _orneuron,
    twonullunineuron as _twonullunineuron,
    twouninullneuron as _twouninullneuron,
    unineuron as _unineuron,
    uninullneuron as _uninullneuron,
)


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


def _gaussmf(x: Array, sigma: Array, center: Array) -> Array:
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _extract_center_sigma(rede: Dict[str, Any], k: int, l: int) -> Tuple[float, float]:
    fp = rede["funcaoPertinencia"]
    # Support both layouts:
    # 1) MATLAB-like fp[k][l]
    # 2) first-layer Python port fp[l][k]
    try:
        node = fp[k][l]
        return float(node["centro"]), float(node["sigma"])
    except Exception:
        node = fp[l][k]
        return float(node["centro"]), float(node["sigma"])


def _activation_matrix(x: Array, rede: Dict[str, Any], tipofuncao_pertinencia: str) -> Array:
    x = _as_2d(x)
    n, d = x.shape
    nr = int(rede["numeroNeuroniosFuzzy"])

    if tipofuncao_pertinencia != "gaussmf":
        raise NotImplementedError("Only gaussmf is currently ported in Python second-layer module.")

    a = np.zeros((n, nr, d), dtype=float)
    for i in range(n):
        for k in range(d):
            for l in range(nr):
                c, s = _extract_center_sigma(rede, k, l)
                a[i, l, k] = _gaussmf(x[i, k], s, c)
    return a


def _aggregate_neuron(a_row: Array, neuron: Dict[str, Any], tipo: str) -> float:
    w = np.asarray(neuron.get("w", np.ones_like(a_row)), dtype=float).ravel()
    if w.size != a_row.size:
        if w.size == 0:
            w = np.ones_like(a_row)
        else:
            w = np.resize(w, a_row.size)
    g = float(neuron.get("g", 0.5))
    g2 = float(neuron.get("g2", g))
    z = float(neuron.get("z", g))
    if tipo == "andneuron":
        return _andneuron(a_row, w)
    if tipo == "orneuron":
        return _orneuron(a_row, w)
    if tipo == "nullneuron":
        return _nullneuron(a_row, w, g)
    if tipo == "uninullneuron":
        return _uninullneuron(a_row, w, g, g2, z)
    if tipo == "nullunineuron":
        return _nullunineuron(a_row, w, g, g2, z)
    if tipo == "2nullunineuron":
        return _twonullunineuron(a_row, w, g, g2)
    if tipo == "2uninullneuron":
        return _twouninullneuron(a_row, w, g, g2)
    return _unineuron(a_row, w, g)


def _compute_z(x: Array, rede: Dict[str, Any], tipofuncao_pertinencia: str, tipo_neuronio: str) -> Tuple[Array, Array]:
    a = _activation_matrix(x, rede, tipofuncao_pertinencia)
    n, nr, d = a.shape
    z = np.zeros((n, nr), dtype=float)

    neurons: List[Dict[str, Any]] = rede.get("neuronioFuzzy", [])
    if len(neurons) < nr:
        neurons = neurons + [{"w": np.ones(d)} for _ in range(nr - len(neurons))]

    for i in range(n):
        for j in range(nr):
            z[i, j] = _aggregate_neuron(a[i, j, :], neurons[j], tipo_neuronio)

    # store last sample activation map in MATLAB-ish shape [nr, d]
    a_last = a[-1, :, :] if n else np.zeros((nr, d))
    return z, a_last


def _bolasso_select(z: Array, y: Array, bt: int, gamma: float, seed: int = 42) -> Array:
    """Lightweight bootstrap consensus selection.

    Uses bootstrap + least-squares magnitude ranking as a practical replacement when
    MATLAB's bolasso function is unavailable.
    """
    n, p = z.shape
    y = _as_2d(y)
    rng = np.random.default_rng(seed)

    if bt <= 0:
        return np.array([], dtype=int)

    votes = np.zeros(p, dtype=float)
    for _ in range(bt):
        idx = rng.integers(0, n, size=n)
        zb = z[idx]
        yb = y[idx]
        w = np.linalg.pinv(zb) @ yb
        score = np.mean(np.abs(w), axis=1)
        thr = np.quantile(score, 0.6)
        votes += (score >= thr).astype(float)

    freq = votes / bt
    return np.where(freq >= gamma)[0]


def segunda_camada_bolasso(
    x_treinamento: Array,
    y_treinamento: Array,
    rede: Dict[str, Any],
    normalizarz: bool,
    gamma: float,
    bt: int,
    regularizar: bool,
    tipofuncao_pertinencia: str,
    tipo_neuronio: str,
    tipo_neuronio_saida: str,
    opcao: str,
    maior: float,
    menor: float,
    imprime_rules: bool,
    membershipnames: Optional[list],
    primeiracamadaopcao: str,
    forgettinfactor: float,
    yidt: Optional[Array] = None,
) -> Tuple[Dict[str, Any], Array, Array]:
    """Port of `segundaCamadaBolasso` (offline training)."""
    x_treinamento = _as_2d(x_treinamento)
    y_treinamento = _as_2d(y_treinamento)

    z, a_last = _compute_z(x_treinamento, rede, tipofuncao_pertinencia, tipo_neuronio)

    if normalizarz:
        z = _zscore(z)

    best_selected = np.array([], dtype=int)
    if regularizar:
        best_selected = _bolasso_select(z, y_treinamento, bt=bt, gamma=gamma)

    if best_selected.size > 0:
        z = z[:, best_selected]
        rede["a"] = a_last[best_selected, :]
    else:
        rede["a"] = a_last

    rede["numeroNovosNeuroniosFuzzy"] = int(z.shape[1] + 1)
    if tipo_neuronio_saida != "raf":
        z = np.hstack([np.ones((z.shape[0], 1)), z])

    # Output weights (ELM/LS)
    rede["v"] = np.linalg.pinv(z) @ y_treinamento
    rede["Q"] = np.eye(rede["numeroNovosNeuroniosFuzzy"])
    rede["oldTrainingSamples"] = z
    rede["oldOutputSamples"] = y_treinamento
    rede["gv"] = np.array([])

    if opcao == "multclass" and yidt is not None and np.asarray(yidt).size > 0:
        yidt2 = _as_2d(yidt)
        rede["vm"] = np.linalg.pinv(z) @ yidt2
        rede["Qm"] = np.eye(rede["numeroNovosNeuroniosFuzzy"])
        rede["oldOutputSamplesm"] = yidt2
    else:
        rede["vm"] = np.array([])

    return rede, best_selected, np.array([], dtype=int)


def segunda_camada_bolasso_evolving(
    x_treinamento: Array,
    y_treinamento: Array,
    rede: Dict[str, Any],
    normalizarz: bool,
    gamma: float,
    bt: int,
    regularizar: bool,
    tipofuncao_pertinencia: str,
    tipo_neuronio: str,
    tipo_neuronio_saida: str,
    opcao: str,
    maior: float,
    menor: float,
    primeiracamadaopcao: str,
    forgettinfactor: float,
    yidts: Optional[Array] = None,
) -> Tuple[Dict[str, Any], Array, Array]:
    """Port of `segundaCamadaBolassoEvolving` with RLS update."""
    x_treinamento = _as_2d(x_treinamento)
    y_treinamento = _as_2d(y_treinamento)

    z, a_last = _compute_z(x_treinamento, rede, tipofuncao_pertinencia, tipo_neuronio)
    rede["na"] = rede.get("a", a_last)

    if normalizarz:
        z = _zscore(z)

    best_selected = np.array([], dtype=int)
    if regularizar:
        best_selected = _bolasso_select(z, y_treinamento, bt=bt, gamma=gamma)

    if best_selected.size > 0:
        z = z[:, best_selected]
        rede["a"] = a_last[best_selected, :]
    else:
        rede["a"] = a_last

    rede["numeroNovosNeuroniosFuzzy"] = int(z.shape[1] + 1)
    if tipo_neuronio_saida != "raf":
        z = np.hstack([np.ones((z.shape[0], 1)), z])

    rede["nz"] = z
    old_v = _as_2d(rede.get("v", np.zeros((z.shape[1], y_treinamento.shape[1]))))
    q = np.asarray(rede.get("Q", np.eye(z.shape[1])), dtype=float)

    # Dimension adaptation when rule count changes
    if q.shape[0] != z.shape[1]:
        q = np.eye(z.shape[1])
    if old_v.shape[0] != z.shape[1]:
        if old_v.shape[0] < z.shape[1]:
            extra = np.tile(np.mean(old_v, axis=0, keepdims=True), (z.shape[1] - old_v.shape[0], 1))
            old_v = np.vstack([old_v, extra])
        else:
            old_v = old_v[: z.shape[1], :]

    ff = max(float(forgettinfactor), 1e-8)
    j = q @ z.T @ np.linalg.pinv(ff * np.eye(z.shape[0]) + z @ q @ z.T)
    q_new = (np.eye(z.shape[1]) - j @ z) * (1.0 / ff) @ q
    v_new = old_v + j @ (y_treinamento - z @ old_v)

    if np.isnan(v_new).any() or np.isnan(q_new).any():
        q_new = np.eye(z.shape[1])
        v_new = np.linalg.pinv(z) @ y_treinamento

    rede["Q"] = q_new
    rede["v"] = v_new
    rede["oldTrainingSamples"] = z
    rede["oldOutputSamples"] = y_treinamento

    # Optional multiclass RLS head
    if opcao == "multclass" and yidts is not None and np.asarray(yidts).size > 0 and np.asarray(rede.get("vm", [])).size > 0:
        ym = _as_2d(yidts)
        old_vm = _as_2d(rede.get("vm"))
        qm = np.asarray(rede.get("Qm", np.eye(z.shape[1])), dtype=float)

        if qm.shape[0] != z.shape[1]:
            qm = np.eye(z.shape[1])
        if old_vm.shape[0] != z.shape[1]:
            if old_vm.shape[0] < z.shape[1]:
                extra = np.tile(np.mean(old_vm, axis=0, keepdims=True), (z.shape[1] - old_vm.shape[0], 1))
                old_vm = np.vstack([old_vm, extra])
            else:
                old_vm = old_vm[: z.shape[1], :]

        jm = qm @ z.T @ np.linalg.pinv(ff * np.eye(z.shape[0]) + z @ qm @ z.T)
        qm_new = (np.eye(z.shape[1]) - jm @ z) * (1.0 / ff) @ qm
        vm_new = old_vm + jm @ (ym - z @ old_vm)

        if np.isnan(vm_new).any() or np.isnan(qm_new).any():
            qm_new = np.eye(z.shape[1])
            vm_new = np.linalg.pinv(z) @ ym

        rede["Qm"] = qm_new
        rede["vm"] = vm_new

    return rede, best_selected, np.array([], dtype=int)
