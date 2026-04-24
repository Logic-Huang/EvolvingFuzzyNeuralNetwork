"""Minimal demo for first+second+third layer Python flow."""

import numpy as np

from python_efnn.first_layer import primeira_camada_soda
from python_efnn.second_layer import segunda_camada_bolasso
from python_efnn.third_layer import terceira_camada


def main():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(180, 4))
    y = rng.choice([-1, 1], size=(180, 1))

    train = 120
    x_tr, y_tr = x[:train], y[:train]
    x_te = x[train:]

    rede, _ = primeira_camada_soda(
        x_tr,
        y_tr,
        gridsize=8,
        treinamento="Offline",
        sigma=0.1,
        opcao="classification",
        tipo_peso="single",
        tipo_neuronio="2nullunineuron",
    )

    rede, best_selected, indices = segunda_camada_bolasso(
        x_tr,
        y_tr,
        rede,
        normalizarz=False,
        gamma=0.7,
        bt=16,
        regularizar=True,
        tipofuncao_pertinencia="gaussmf",
        tipo_neuronio="2nullunineuron",
        tipo_neuronio_saida="linear",
        opcao="classification",
        maior=1,
        menor=-1,
        imprime_rules=False,
        membershipnames=None,
        primeiracamadaopcao="soda",
        forgettinfactor=0.1,
    )

    y_hat = terceira_camada(
        x_te,
        rede,
        best_selected_vars=best_selected,
        indices_selecionados=indices,
        normalizarz=False,
        tipofuncao_pertinencia="gaussmf",
        tipo_neuronio="2nullunineuron",
        tipo_neuronio_saida="linear",
        opcao="classification",
    )

    print("prediction shape:", y_hat.shape)


if __name__ == "__main__":
    main()
