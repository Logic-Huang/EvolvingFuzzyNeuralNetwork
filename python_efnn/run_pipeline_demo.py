"""Demo for EFNNPipeline unified API."""

import numpy as np

from python_efnn.pipeline import EFNNPipeline, EFNNConfig


def main():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(240, 5))
    y = rng.choice([-1, 1], size=(240, 1))

    x0, y0 = x[:80], y[:80]
    xs, ys = x[80:160], y[80:160]
    xt = x[160:]

    pipe = EFNNPipeline(EFNNConfig())
    pipe.fit_offline(x0, y0)
    pipe.update_online(xs, ys)
    yhat = pipe.predict(xt)
    print("yhat shape:", yhat.shape)


if __name__ == "__main__":
    main()
