"""Compute independent MLX references with the real Cantis Oobleck codec."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np


def run_mlx(weights, x, decoding):
    side = "decoder." if decoding else "encoder."

    def w(name):
        return weights[side + name]

    def snake(x, name):
        a = mx.exp(w(name + ".alpha"))
        b = mx.exp(w(name + ".beta"))
        return x + mx.square(mx.sin(a * x)) / (b + 1e-9)

    def conv(x, key, dilation=1, stride=1, pad=0, transposed=False):
        weight = w(key + ".weight")
        if transposed:
            result = mx.conv_transpose1d(x, weight, stride=stride, padding=pad)
        else:
            result = mx.conv1d(x, weight, stride=stride, padding=pad, dilation=dilation)
        b = weights.get(side + key + ".bias")
        return result if b is None else result + b

    def residuals(x, block):
        for j, dil in enumerate((1, 3, 9), start=1):
            unit = block + f"resUnit{j}."
            y = conv(snake(x, unit + "snake1"), unit + "conv1", dilation=dil, pad=3 * dil)
            x = x + conv(snake(y, unit + "snake2"), unit + "conv2")
        return x

    x = conv(x, "conv1", pad=3)
    for i, stride in enumerate((10, 6, 4, 4, 2) if decoding else (2, 4, 4, 6, 10)):
        p = f"blocks.{i}."
        if decoding:
            x = conv(snake(x, p + "snake1"), p + "convT1", stride=stride, pad=stride // 2, transposed=True)
            x = residuals(x, p)
        else:
            x = residuals(x, p)
            x = conv(snake(x, p + "snake1"), p + "conv1", stride=stride, pad=(stride + 1) // 2)
        mx.eval(x)
    x = conv(snake(x, "snake1"), "conv2", pad=3 if decoding else 1)
    return x if decoding else x[:, :, :64]


def reference(weights, inputs, frames, decoding):
    input_hop, output_hop = (1, 1920) if decoding else (1920, 1)
    pieces = []
    for start in range(0, frames, 50):
        end = min(start + 50, frames)
        lower = max(0, start - 16)
        upper = min(frames, end + 16)
        padded = mx.array(inputs[:, lower * input_hop:upper * input_hop])
        computed = run_mlx(weights, padded, decoding)
        piece = computed[:, (start - lower) * output_hop:(end - lower) * output_hop]
        pieces.append(np.array(piece))
        mx.clear_cache()
    return np.concatenate(pieces, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=[1, 117])
    args = parser.parse_args()
    args.output.mkdir()
    rng = np.random.default_rng(72)
    weights = mx.load(str(args.weights))
    for frames in args.frames:
        for decoding in [True, False]:
            name = "decode" if decoding else "encode"
            shape = (1, frames, 64) if decoding else (1, frames * 1920, 2)
            inputs = rng.normal(0, 0.3, size=shape).astype(np.float32)
            inputs.tofile(args.output / f"{name}-{frames}-input.f32")
            ref = reference(weights, inputs, frames, decoding)
            ref.astype(np.float32).tofile(args.output / f"{name}-{frames}-reference.f32")
            print(f"{name} {frames}: {ref.shape}", flush=True)


if __name__ == "__main__":
    main()
