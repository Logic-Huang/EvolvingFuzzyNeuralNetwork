"""Python port of MATLAB SODA first-layer routines.

Port targets these MATLAB entry points:
- FirstLayer/primeiraCamadaSoda.m
- FirstLayer/primeiraCamadaSodaEvolving.m
- FirstLayer/SODA.m

This module focuses on structural/algorithmic parity for the first layer and
returns a ``rede`` dictionary compatible with the later EFNN stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional

import numpy as np


Array = np.ndarray


def _as_2d(x: Array) -> Array:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def _row_norm(x: Array) -> Array:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0.0] = 1.0
    return x / n


def _cosine_distance_matrix(a: Array, b: Array) -> Array:
    an = _row_norm(a)
    bn = _row_norm(b)
    sim = an @ bn.T
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def _euclidean_distance_matrix(a: Array, b: Array) -> Array:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d2 = np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)
    return np.sqrt(d2)


def _weighted_euclidean_to_points(x: Array, centers: Array, w: Optional[Array]) -> Array:
    if w is None or w.size == 0:
        return _euclidean_distance_matrix(x[None, :], centers).ravel()
    w = np.asarray(w, dtype=float).ravel()
    diff2 = (centers - x[None, :]) ** 2
    return np.sqrt(diff2 @ w)


def _weighted_cosine_to_points(x: Array, centers: Array, w: Optional[Array]) -> Array:
    if w is None or w.size == 0:
        return _cosine_distance_matrix(x[None, :], centers).ravel()
    w = np.asarray(w, dtype=float).ravel()
    xw = x * w
    cw = centers * w[None, :]

    xnorm = np.linalg.norm(xw)
    cnorm = np.linalg.norm(cw, axis=1)
    xnorm = max(xnorm, 1e-12)
    cnorm[cnorm == 0.0] = 1.0

    sim = (cw @ xw) / (cnorm * xnorm)
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def _single_feature_separability(x: Array, y: Array) -> Tuple[Array, Dict[str, Any]]:
    """Simple Fisher-style separability (placeholder for MATLAB helper).

    Equivalent intent to ``SingleFeatureSeparability``.
    """
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    d = x.shape[1]
    scores = np.zeros(d, dtype=float)

    for j in range(d):
        col = x[:, j]
        mu = col.mean()
        num = 0.0
        den = 0.0
        for c in classes:
            xc = col[y == c]
            if xc.size == 0:
                continue
            muc = xc.mean()
            num += xc.size * (muc - mu) ** 2
            den += np.sum((xc - muc) ** 2)
        scores[j] = num / (den + 1e-12)

    scores = scores / (scores.sum() + 1e-12)
    return scores, {"sep_criterion": scores.copy()}


def _global_density_calculator(data: Array) -> Tuple[Array, Array, Array]:
    unique, inv, counts = np.unique(data, axis=0, return_inverse=True, return_counts=True)

    uspi1 = _pi_calculator(unique, mode="euclidean")
    uspi2 = _pi_calculator(unique, mode="cosine")

    density_1 = uspi1 / (np.sum(uspi1) + 1e-12)
    density_2 = uspi1 / (np.sum(uspi2) + 1e-12)  # mirrors MATLAB code behavior

    gd = (density_1 + density_2) * counts
    order = np.argsort(-gd)

    return gd[order], unique[order], counts[order]


def _pi_calculator(unique: Array, mode: str) -> Array:
    un, w = unique.shape
    if mode == "euclidean":
        aa = unique.mean(axis=0)
        x1 = np.sum(unique * unique) / un
        dt = x1 - aa @ aa
        return np.sum((unique - aa[None, :]) ** 2, axis=1) + dt

    if mode == "cosine":
        u = _row_norm(unique)
        aa = u.mean(axis=0)
        x2 = 1.0
        dt = x2 - aa @ aa
        return np.sum((u - aa[None, :]) ** 2, axis=1) + dt

    raise ValueError(f"Unsupported mode: {mode}")


def _grid_set(data: Array, gridsize: int) -> Tuple[float, Array, Array, float, float]:
    avd1 = data.mean(axis=0)
    x1 = np.mean(np.sum(data * data, axis=1))
    grid_trad = np.sqrt(max(2.0 * (x1 - avd1 @ avd1), 1e-12)) / gridsize

    dnorm = _row_norm(data)
    avd2 = dnorm.mean(axis=0)
    grid_angl = np.sqrt(max(1.0 - avd2 @ avd2, 1e-12)) / gridsize
    return x1, avd1, avd2, grid_trad, grid_angl


def _chessboard_division(
    unique_sample: Array,
    mm_typicality: Array,
    interval1: float,
    interval2: float,
    pesos: Optional[Array],
) -> Tuple[Array, Array, Array, Array, Array, int]:
    box = unique_sample[[0], :].copy()
    box_miu = unique_sample[[0], :].copy()
    box_s = np.array([1.0])
    box_x = np.array([np.sum(unique_sample[0] ** 2)])
    box_mt = np.array([mm_typicality[0]])
    nb = 1

    for i in range(1, unique_sample.shape[0]):
        x = unique_sample[i]

        d1 = _weighted_euclidean_to_points(x, box_miu, pesos)
        d2 = _weighted_cosine_to_points(x, box_miu, pesos)

        sq = np.where((d1 < interval1) & (d2 < interval2))[0]
        if sq.size == 0:
            box = np.vstack([box, x])
            box_miu = np.vstack([box_miu, x])
            box_s = np.append(box_s, 1.0)
            box_x = np.append(box_x, np.sum(x ** 2))
            box_mt = np.append(box_mt, mm_typicality[i])
            nb += 1
            continue

        dis = d1[sq] / (interval1 + 1e-12) + d2[sq] / (interval2 + 1e-12)
        b_local = sq[np.argmin(dis)]

        old = box_s[b_local]
        box_s[b_local] = old + 1.0
        box_miu[b_local] = (old / box_s[b_local]) * box_miu[b_local] + x / box_s[b_local]
        box_x[b_local] = (old / box_s[b_local]) * box_x[b_local] + np.sum(x ** 2) / box_s[b_local]
        box_mt[b_local] += mm_typicality[i]

    return box, box_miu, box_x, box_s, box_mt, nb


def _peak_identification(box_miu: Array, box_mt: Array, nb: int, interval1: float, interval2: float) -> Tuple[Array, int, Array]:
    if nb == 1:
        centers = box_miu.copy()
        sigma = np.array([box_mt[0]])
        return centers, 1, sigma

    d1 = _euclidean_distance_matrix(box_miu, box_miu)
    d2 = np.sqrt(np.maximum(_cosine_distance_matrix(box_miu, box_miu), 0.0))

    centers: List[Array] = []
    sigma: List[float] = []
    n = 2.0

    for ii in range(nb):
        seq = np.where((d1[ii] < n * interval1) & (d2[ii] < n * interval2))[0]
        typ = box_mt[seq]
        if np.max(typ) == box_mt[ii]:
            centers.append(box_miu[ii])
            sigma.append(float(box_mt[ii]))

    if not centers:
        centers = [box_miu[np.argmax(box_mt)]]
        sigma = [float(np.max(box_mt))]

    return np.asarray(centers), len(centers), np.asarray(sigma)


def _cloud_member_recruitment(mode_number: int, centers: Array, samples: Array, grid_trad: float, grid_angl: float) -> Tuple[Array, Array, Array, Array]:
    l, w = samples.shape
    distance3 = _euclidean_distance_matrix(samples, centers) / (grid_trad + 1e-12)
    distance3 += np.sqrt(np.maximum(_cosine_distance_matrix(samples, centers), 0.0)) / (grid_angl + 1e-12)

    b = np.argmin(distance3, axis=1)

    membership = np.zeros((l, mode_number))
    members = np.zeros((l, mode_number * w))
    count = np.zeros(mode_number, dtype=int)

    for ii in range(mode_number):
        seq = np.where(b == ii)[0]
        count[ii] = seq.size
        if seq.size:
            membership[: seq.size, ii] = seq + 1  # MATLAB-like 1-index shape
            members[: seq.size, ii * w : (ii + 1) * w] = samples[seq]

    return members, count, membership, b + 1


def _data_standardization(x: Array, xm: float, avm: Array, ava: Array, n: int) -> Tuple[float, Array, Array]:
    x = np.asarray(x, dtype=float)
    avm_new = ((n - 1) / n) * avm + x / n
    xm_new = ((n - 1) / n) * xm + np.sum(x * x) / n

    xn = x / (np.linalg.norm(x) + 1e-12)
    ava_new = ((n - 1) / n) * ava + xn / n
    return xm_new, avm_new, ava_new


def _online_division(
    data: Array,
    box: Array,
    box_miu: Array,
    box_s: Array,
    nb: int,
    interval1: float,
    interval2: float,
    pesos: Optional[Array],
) -> Tuple[Array, Array, Array, int]:
    d1 = _weighted_euclidean_to_points(data, box_miu, pesos)
    d2 = _weighted_cosine_to_points(data, box_miu, pesos)

    sq = np.where((d1 < interval1) & (d2 < interval2))[0]
    if sq.size == 0:
        return np.vstack([box, data]), np.vstack([box_miu, data]), np.append(box_s, 1.0), nb + 1

    dis = d1[sq] + d2[sq]
    idx = sq[np.argmin(dis)]

    box_new = box.copy()
    box_miu_new = box_miu.copy()
    box_s_new = box_s.copy()

    old = box_s_new[idx]
    box_s_new[idx] = old + 1.0
    box_miu_new[idx] = (old / box_s_new[idx]) * box_miu_new[idx] + data / box_s_new[idx]
    return box_new, box_miu_new, box_s_new, nb


def _online_merge(box: Array, box_miu: Array, box_s: Array, nb: int, interval1: float, interval2: float) -> Tuple[Array, Array, Array, int]:
    threshold1 = interval1 / 2.0
    threshold2 = interval2 / 2.0

    changed = True
    while changed and nb > 1:
        changed = False
        for ii in range(nb):
            seq = [j for j in range(nb) if j != ii]
            if not seq:
                continue

            d1 = _euclidean_distance_matrix(box_miu[ii : ii + 1], box_miu[seq]).ravel()
            d2 = np.sqrt(np.maximum(_cosine_distance_matrix(box_miu[ii : ii + 1], box_miu[seq]).ravel(), 0.0))

            hits = np.where((d1 < threshold1) & (d2 < threshold2))[0]
            if hits.size == 0:
                continue

            jj = seq[int(hits[0])]
            total = box_s[jj] + box_s[ii]
            box_miu[jj] = box_miu[jj] * box_s[jj] / total + box_miu[ii] * box_s[ii] / total
            box_s[jj] = total

            box = np.delete(box, ii, axis=0)
            box_miu = np.delete(box_miu, ii, axis=0)
            box_s = np.delete(box_s, ii, axis=0)

            nb -= 1
            changed = True
            break

    return box, box_miu, box_s, nb


def _chessboard_globaldensity(box_miu: Array, box_s: Array, nb: int) -> Array:
    if nb == 1:
        return np.array([box_s[0]])

    d1 = _euclidean_distance_matrix(box_miu, box_miu)
    d2 = np.sqrt(np.maximum(_cosine_distance_matrix(box_miu, box_miu), 0.0))
    # inverse-distance style density
    g = np.zeros(nb)
    for i in range(nb):
        denom = d1[i] + d2[i] + 1e-12
        g[i] = np.sum(box_s / denom)
    return g


def _online_projection(box_miu: Array, boxg: Array, nb: int, interval1: float, interval2: float) -> Tuple[Array, int, Array]:
    return _peak_identification(box_miu, boxg, nb, interval1, interval2)


def soda(input_data: Dict[str, Any], gridsize: int, status: str) -> Tuple[Array, int, Array, Array, Array, Dict[str, Any]]:
    """Python port of MATLAB ``SODA`` / ``OldSODA`` signatures."""
    if status == "Offline":
        data = _as_2d(input_data["StaticData"])
        pesos = _as_2d(input_data.get("pesos", np.array([]))).ravel()
        if pesos.size == 0:
            pesos = None

        l = data.shape[0]
        x1, avd1, avd2, grid_trad, grid_angl = _grid_set(data, gridsize)
        gd, unique_sample, _frequency = _global_density_calculator(data)

        box, box_miu, box_x, box_s, box_mt, nb = _chessboard_division(
            unique_sample, gd, grid_trad, grid_angl, pesos
        )
        center, mode_number, sigma = _peak_identification(box_miu, box_mt, nb, grid_trad, grid_angl)
        members, membernumber, membership, idx = _cloud_member_recruitment(
            mode_number, center, data, grid_trad, grid_angl
        )

        boxparameter = {
            "BOX": box,
            "BOX_miu": box_miu,
            "BOX_S": box_s,
            "NB": nb,
            "XM": x1,
            "L": l,
            "AvM": avd1,
            "AvA": avd2,
            "SIGMA": sigma,
        }
        return center, mode_number, members, membernumber, idx, boxparameter

    if status == "Evolving":
        data2 = _as_2d(input_data["StreamingData"])
        pesos = _as_2d(input_data.get("pesos", np.array([]))).ravel()
        if pesos.size == 0:
            pesos = None

        boxparams = input_data["Boxparameters"]
        box = boxparams["BOX"].copy()
        box_miu = boxparams["BOX_miu"].copy()
        box_s = np.asarray(boxparams["BOX_S"], dtype=float).copy()

        xm = float(boxparams["XM"])
        avm = np.asarray(boxparams["AvM"], dtype=float).copy()
        ava = np.asarray(boxparams["AvA"], dtype=float).copy()

        nb = int(boxparams["NB"])
        l1 = int(boxparams["L"])

        interval1 = 0.0
        interval2 = 0.0
        for k in range(data2.shape[0]):
            xm, avm, ava = _data_standardization(data2[k], xm, avm, ava, k + l1 + 1)
            interval1 = np.sqrt(max(2.0 * (xm - avm @ avm), 1e-12)) / gridsize
            interval2 = np.sqrt(max(1.0 - ava @ ava, 1e-12)) / gridsize
            box, box_miu, box_s, nb = _online_division(data2[k], box, box_miu, box_s, nb, interval1, interval2, pesos)
            box, box_miu, box_s, nb = _online_merge(box, box_miu, box_s, nb, interval1, interval2)

        boxg = _chessboard_globaldensity(box_miu, box_s, nb)
        center, mode_number, sigma = _online_projection(box_miu, boxg, nb, interval1, interval2)
        members, membernumber, _membership, idx = _cloud_member_recruitment(
            mode_number, center, data2, interval1, interval2
        )

        boxparameter = {
            "BOX": box,
            "BOX_miu": box_miu,
            "BOX_S": box_s,
            "NB": nb,
            "L": l1 + data2.shape[0],
            "AvM": avm,
            "AvA": ava,
            "XM": xm,
            "SIGMA": sigma,
        }
        return center, mode_number, members, membernumber, idx, boxparameter

    raise ValueError("status must be 'Offline' or 'Evolving'")


def _init_neurons(numero_neuronios: int, numero_variaveis: int, tipo_peso: str, tipo_neuronio: str, feature_weights: Array) -> List[Dict[str, Any]]:
    neurons: List[Dict[str, Any]] = []
    for _ in range(numero_neuronios):
        neuron: Dict[str, Any] = {}
        if tipo_peso == "rand":
            neuron["w"] = np.random.rand(numero_variaveis)
        else:
            neuron["w"] = np.asarray(feature_weights, dtype=float).copy()

        if tipo_neuronio in ("uninullneuron", "nullunineuron"):
            pesos = np.sort(np.random.randint(0, 2, size=3))
            neuron["g"] = int(pesos[2])
            neuron["g2"] = int(pesos[0])
            neuron["z"] = int(pesos[1])
        elif tipo_neuronio in ("2nullunineuron", "2uninullneuron"):
            pesos = np.random.randint(0, 2, size=2)
            neuron["g"] = int(pesos[0])
            neuron["g2"] = 1 if neuron["g"] == 1 else int(pesos[1])
        else:
            pesos = np.random.rand(2)
            neuron["g"] = float(pesos[0])
            neuron["g2"] = float(pesos[1])

        neurons.append(neuron)
    return neurons


def primeira_camada_soda(
    x_treinamento: Array,
    y_treinamento: Array,
    gridsize: int,
    treinamento: str,
    sigma: float,
    opcao: str,
    tipo_peso: str,
    tipo_neuronio: str,
    unc: Optional[Array] = None,
) -> Tuple[Dict[str, Any], Array]:
    """Port of ``primeiraCamadaSoda`` (offline entry).

    Returns
    -------
    rede : dict
        EFNN first-layer structure.
    feature_weight_vector1 : ndarray
    """
    x_treinamento = _as_2d(x_treinamento)
    y_treinamento = _as_2d(y_treinamento).ravel()

    numero_pontos, numero_variaveis = x_treinamento.shape

    if opcao == "multclass":
        y_proc = y_treinamento.copy()
    else:
        y_proc = y_treinamento.copy()
        y_proc[y_proc == -1] = 0

    feature_weight_vector1 = np.array([])
    rede: Dict[str, Any] = {}

    if tipo_peso == "single":
        feature_weight_vector1, help_measures = _single_feature_separability(x_treinamento, y_proc)
        rede["help_measures"] = help_measures
    elif tipo_peso == "leave":
        # Fallback: use same proxy to keep API stable.
        feature_weight_vector1, help_measures = _single_feature_separability(x_treinamento, y_proc)
        rede["help_measures"] = help_measures

    data = x_treinamento.copy()

    if treinamento != "Offline":
        raise ValueError("primeira_camada_soda expects treinamento='Offline'")

    rede["input"] = {
        "StaticData": data,
        "AllData": data.copy(),
        "labels": y_proc,
        "pesos": feature_weight_vector1,
    }

    center, _mode_num, _members, _membernumber, idx, boxparameter = soda(rede["input"], gridsize, "Offline")
    rede["input"]["Boxparameters"] = boxparameter

    numero_regras, numero_centros = center.shape
    rede["numeroVariaveis"] = numero_variaveis
    rede["numeroCentros"] = numero_centros
    rede["numeroNeuroniosFuzzy"] = numero_regras

    rede["StaticData"] = data.copy()
    rede["StaticData2"] = data.copy()
    rede["StaticY"] = y_proc.copy()
    rede["StaticUncertainty"] = np.zeros(numero_pontos) if unc is None else np.asarray(unc).ravel()

    rede["center"] = center
    rede["sigma"] = boxparameter["SIGMA"]
    rede["IDX"] = idx

    funcao = []
    for i in range(center.shape[0]):
        col = []
        for j in range(numero_variaveis):
            col.append({"centro": float(center[i, j]), "sigma": float(boxparameter["SIGMA"][i])})
        funcao.append(col)
    rede["funcaoPertinencia"] = funcao

    rede["neuronioFuzzy"] = _init_neurons(numero_regras, numero_variaveis, tipo_peso, tipo_neuronio, feature_weight_vector1)
    return rede, feature_weight_vector1


def primeira_camada_soda_evolving(
    x_stream: Array,
    y_stream: Array,
    gridsize: int,
    treinamento: str,
    sigma: float,
    rede: Dict[str, Any],
    opcao: str,
    tipo_peso: str,
    tipo_neuronio: str,
    unc: Optional[Array] = None,
) -> Tuple[Dict[str, Any], Array]:
    """Port of ``primeiraCamadaSodaEvolving``."""
    if treinamento not in ("Evolving", "Updating"):
        raise ValueError("primeira_camada_soda_evolving expects treinamento in {'Evolving','Updating'}")

    x_stream = _as_2d(x_stream)
    y_stream = _as_2d(y_stream).ravel()
    numero_variaveis = x_stream.shape[1]

    rede["StaticData2"] = np.vstack([rede["StaticData2"], x_stream])
    unc_new = np.zeros(x_stream.shape[0]) if unc is None else np.asarray(unc).ravel()
    rede["StaticUncertainty"] = np.concatenate([np.asarray(rede["StaticUncertainty"]).ravel(), unc_new])

    if opcao == "multclass":
        y_in = y_stream.copy()
    else:
        y_in = y_stream.copy()
        y_in[y_in == -1] = 0

    rede["StaticY"] = np.concatenate([np.asarray(rede["StaticY"]).ravel(), y_in])

    feature_weight_vector1 = np.array([])
    if tipo_peso in ("single", "leave"):
        feature_weight_vector1, help_measures = _single_feature_separability(x_stream, y_in)
        rede["help_measures"] = help_measures

    rede.setdefault("input", {})
    rede["input"]["StreamingData"] = x_stream
    rede["input"]["pesos"] = feature_weight_vector1
    rede["input"]["Boxparameters"] = rede["input"]["Boxparameters"]

    center, _mode_num, _members, _membernumber, idx, boxparameter = soda(rede["input"], gridsize, "Evolving")

    rede["oldneuroniofuzzy"] = int(rede["numeroNeuroniosFuzzy"])
    rede["numeroNeuroniosFuzzy"] = int(center.shape[0])

    rede["oldfuncaoPertinencia"] = rede.get("funcaoPertinencia", [])
    rede["funcaoPertinencia"] = []
    for i in range(center.shape[0]):
        col = []
        for j in range(numero_variaveis):
            col.append({"centro": float(center[i, j]), "sigma": float(boxparameter["SIGMA"][i])})
        rede["funcaoPertinencia"].append(col)

    rede["center"] = center
    rede["sigma"] = boxparameter["SIGMA"]
    rede["IDX"] = idx
    rede["input"]["Boxparameters"] = boxparameter

    rede["neuronioFuzzy"] = _init_neurons(
        rede["numeroNeuroniosFuzzy"], numero_variaveis, tipo_peso, tipo_neuronio, feature_weight_vector1
    )

    return rede, feature_weight_vector1
