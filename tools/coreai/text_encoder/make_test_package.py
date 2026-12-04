"""Create a small checkpoint, export it, and compute independent MLX reference activations."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

from export import Dimensions, PRODUCTION, convert, weight_shapes


def reference(weights, d, tokens):
    def linear(x, key):
        return x @ weights[key + ".weight"].astype(mx.float32).T

    def norm(x, key):
        return mx.fast.rms_norm(x, weights[key + ".weight"].astype(mx.float32), 1e-6)

    lyrics = weights["embedTokens.weight"][mx.array([tokens])]
    x = lyrics.astype(mx.float32)
    length = len(tokens)
    mask = mx.triu(mx.full((length, length), -1e9), k=1)
    for layer_index in range(d.layers):
        prefix = f"layers.{layer_index}."
        attn = prefix + "selfAttn."
        normalized = norm(x, prefix + "inputLayernorm")

        def project(name, heads):
            return linear(normalized, attn + name + "Proj").reshape(1, length, heads, d.head_dim)

        def rotary(x, name):
            x = norm(x, attn + name + "Norm").transpose(0, 2, 1, 3)
            return mx.fast.rope(x, d.head_dim, traditional=False, base=1_000_000.0, scale=1.0, offset=0)

        q = rotary(project("q", d.heads), "q")
        k = rotary(project("k", d.kv_heads), "k")
        v = project("v", d.kv_heads).transpose(0, 2, 1, 3)
        attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=d.head_dim**-0.5, mask=mask)
        x = x + linear(attended.transpose(0, 2, 1, 3).reshape(1, length, -1), attn + "oProj")
        h = norm(x, prefix + "postAttentionLayernorm")
        mlp = prefix + "mlp."
        gate = linear(h, mlp + "gateProj")
        x = x + linear((gate * mx.sigmoid(gate)) * linear(h, mlp + "upProj"), mlp + "downProj")
    return np.asarray(norm(x, "norm")).flatten().tolist(), np.asarray(lyrics).flatten().tolist()


def make_cases(weights, d, sequences, limit):
    cases = []
    for tokens in sequences:
        if len(tokens) <= limit:
            text, lyrics = reference(weights, d, tokens)
        else:
            text = []
            lyrics = np.asarray(weights["embedTokens.weight"][mx.array([tokens])]).flatten().tolist()
        cases.append({"tokens": tokens, "encoded": text, "embedded": lyrics})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New test directory")
    parser.add_argument("--real-weights", type=Path, help="Generate fixtures against the real checkpoint")
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir()
    if args.real_weights:
        weights = mx.load(str(args.real_weights))
        # Hello + EOS, a longer prefix, and the application's maximum text length.
        long_prompt = (([9707, 740, 541, 419, 151643, 907] * 43)[:255] + [151643])
        cases = make_cases(weights, PRODUCTION, [[9707], [9707, 151643], long_prompt], 256)
    else:
        d = Dimensions(128, 32, 2, 4, 2, 8, 64)
        rng = np.random.default_rng(128)
        arrays = {}
        for key, shape in weight_shapes(d):
            values = rng.normal(loc=1 if len(shape) == 1 else 0, scale=0.12, size=shape)
            arrays[key] = values.astype(np.float16)
        weights = folder / "text_weights.safetensors"
        save_file(arrays, weights)
        convert(weights, folder / "CoreAITextEncoder", d, text_limit=8, lyric_limit=16)
        weights = {key: mx.array(values) for key, values in arrays.items()}
        cases = make_cases(weights, d, [[7], [7, 15, 9], [7, 15, 9, 45, 81, 2, 94, 1], list(range(16))], 8)
    (folder / "cases.json").write_text(json.dumps(cases, allow_nan=False))


if __name__ == "__main__":
    main()
