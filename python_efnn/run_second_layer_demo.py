"""Minimal demo for the Python Bolasso second-layer port."""

import numpy as np

from python_efnn.first_layer import primeira_camada_soda, primeira_camada_soda_evolving
from python_efnn.second_layer import segunda_camada_bolasso, segunda_camada_bolasso_evolving


def main():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(240, 5))
    y = rng.choice([-1, 1], size=(240, 1))

    x0, y0 = x[:80], y[:80]
    x_stream, y_stream = x[80:], y[80:]

    rede, _ = primeira_camada_soda(
        x0,
        y0,
        gridsize=8,
        treinamento="Offline",
        sigma=0.1,
        opcao="classification",
        tipo_peso="single",
        tipo_neuronio="2nullunineuron",
    )

    rede, _, _ = segunda_camada_bolasso(
        x0,
        y0,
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

    # Evolving update
    rede, _ = primeira_camada_soda_evolving(
        x_stream,
        y_stream,
        gridsize=8,
        treinamento="Updating",
        sigma=0.1,
        rede=rede,
        opcao="classification",
        tipo_peso="single",
        tipo_neuronio="2nullunineuron",
    )

    rede, _, _ = segunda_camada_bolasso_evolving(
        x_stream,
        y_stream,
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
        primeiracamadaopcao="soda",
        forgettinfactor=0.1,
    )

    print("v shape:", np.asarray(rede["v"]).shape)


if __name__ == "__main__":
    main()
