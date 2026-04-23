"""Demo for utility ports (encoding + ordered split)."""

import numpy as np

from python_efnn.utils import de2bi, bi2de, ordered_test_train


def main():
    d = np.array([0, 1, 2, 3, 4, 7])
    b = de2bi(d, n=4, flg="right-msb")
    d2 = bi2de(b)
    print("de2bi:\n", b)
    print("bi2de:", d2.astype(int))

    data = np.arange(20).reshape(10, 2)
    tr, te = ordered_test_train(data, frac=0.2)
    print("train idx:", tr)
    print("test idx:", te)


if __name__ == "__main__":
    main()
