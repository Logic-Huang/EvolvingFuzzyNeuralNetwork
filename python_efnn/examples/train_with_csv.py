"""Template script: train EFNNPipeline from a CSV dataset.

CSV format:
- all feature columns first
- label in the last column
- binary labels recommended as {-1, 1}
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from python_efnn import EFNNConfig, EFNNPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EFNNPipeline with a CSV dataset")
    parser.add_argument("--csv", required=True, help="Path to CSV file (last column is label)")
    parser.add_argument("--offline-ratio", type=float, default=0.3, help="Offline training ratio, default=0.3")
    parser.add_argument("--stream-ratio", type=float, default=0.4, help="Online update ratio, default=0.4")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle samples before split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling (default=42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv)
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least 1 feature column + 1 label column")

    x = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy(dtype=float).reshape(-1, 1)
    if args.shuffle:
        rng = np.random.default_rng(args.seed)
        idx = np.arange(len(x))
        rng.shuffle(idx)
        x = x[idx]
        y = y[idx]

    n = len(x)
    n0 = int(n * args.offline_ratio)
    n1 = int(n * (args.offline_ratio + args.stream_ratio))

    if n0 <= 1 or n1 <= n0 or n1 >= n:
        raise ValueError("Invalid split. Ensure offline_ratio>0, stream_ratio>0, and some test samples remain.")

    x_off, y_off = x[:n0], y[:n0]
    x_stream, y_stream = x[n0:n1], y[n0:n1]
    x_test, y_test = x[n1:], y[n1:]

    pipe = EFNNPipeline(EFNNConfig())
    pipe.fit_offline(x_off, y_off)
    pipe.update_online(x_stream, y_stream)
    y_pred = pipe.predict(x_test)

    print("offline samples:", len(x_off))
    print("stream samples:", len(x_stream))
    print("test samples:", len(x_test))
    print("prediction shape:", y_pred.shape)
    if args.shuffle:
        print("shuffle:", True, "seed:", args.seed)
    else:
        print("shuffle:", False)

    # quick classification metric (for binary labels)
    y_hat = np.where(y_pred >= 0, 1.0, -1.0)
    acc = float(np.mean(y_hat.reshape(-1) == y_test.reshape(-1)))
    print("test accuracy:", round(acc, 4))


if __name__ == "__main__":
    main()
