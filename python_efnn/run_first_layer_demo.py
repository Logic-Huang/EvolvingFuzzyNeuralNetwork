"""Minimal demo for the Python SODA first-layer port."""

import numpy as np

from python_efnn.first_layer import primeira_camada_soda, primeira_camada_soda_evolving


def main():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 6))
    y = rng.choice([-1, 1], size=(200,))

    split = 60
    x_train, y_train = x[:split], y[:split]
    x_stream, y_stream = x[split:], y[split:]

    rede, fw = primeira_camada_soda(
        x_train,
        y_train,
        gridsize=8,
        treinamento="Offline",
        sigma=0.1,
        opcao="classification",
        tipo_peso="single",
        tipo_neuronio="2nullunineuron",
    )
    print("offline fuzzy neurons:", rede["numeroNeuroniosFuzzy"])

    rede, fw2 = primeira_camada_soda_evolving(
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
    print("after evolving fuzzy neurons:", rede["numeroNeuroniosFuzzy"])


if __name__ == "__main__":
    main()
