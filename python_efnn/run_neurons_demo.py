"""Sanity check for exact neuron operators translated from MATLAB."""

import numpy as np

from python_efnn.neurons import (
    andneuron,
    nullneuron,
    nullunineuron,
    orneuron,
    twonullunineuron,
    twouninullneuron,
    unineuron,
    uninullneuron,
)


def main():
    x = np.array([0.2, 0.5, 0.9])
    w = np.array([0.3, 0.6, 0.8])

    print("unineuron:", unineuron(x, w, 0.5))
    print("nullneuron:", nullneuron(x, w, 0.5))
    print("andneuron:", andneuron(x, w))
    print("orneuron:", orneuron(x, w))
    print("uninullneuron:", uninullneuron(x, w, 1.0, 0.0, 0.5))
    print("nullunineuron:", nullunineuron(x, w, 1.0, 0.0, 0.5))
    print("2nullunineuron:", twonullunineuron(x, w, 1.0, 0.0))
    print("2uninullneuron:", twouninullneuron(x, w, 1.0, 0.0))


if __name__ == "__main__":
    main()
