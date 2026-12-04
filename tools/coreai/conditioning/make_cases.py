"""Build independent reference tensors with MLX for a complete real conditioner."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lyric-length", type=int, default=134)
    args = parser.parse_args()
    if not 1 <= args.lyric_length <= 2048:
        parser.error("Choose a lyric length between 1 and 2048")
    args.output.mkdir()
    weights = mx.load(str(args.model / "dit/dit_weights.safetensors"))

    def save(name, x):
        np.asarray(x).tofile(args.output / name)

    def linear(x, name):
        w = weights[name + ".weight"].T
        bias = weights.get(name + ".bias")
        return x @ w if bias is None else mx.addmm(bias, x, w)

    def norm(x, name):
        return mx.fast.rms_norm(x, weights[name + ".weight"].astype(x.dtype), 1e-6)

    def layers(x, prefix, count, windowed):
        batch, length, width = x.shape
        positions = mx.arange(length)
        mask = ((mx.abs(positions[:, None] - positions) > 128).astype(mx.float32) * -1e9) if windowed else None
        for i in range(count):
            layer = f"{prefix}.layers.{i}."
            a = layer + "selfAttn."
            h = norm(x, layer + "inputLayernorm")

            def proj(name, heads):
                return linear(h, a + name + "Proj").reshape(batch, length, heads, 128)

            def rope(y):
                y = y.transpose(0, 2, 1, 3)
                return mx.fast.rope(y, 128, traditional=False, base=1e6, scale=1.0, offset=0)

            q, k = rope(norm(proj("q", 16), a + "qNorm")), rope(norm(proj("k", 8), a + "kNorm"))
            v = proj("v", 8).transpose(0, 2, 1, 3)
            k, v = mx.repeat(k, 2, axis=1), mx.repeat(v, 2, axis=1)
            scores = (q @ k.transpose(0, 1, 3, 2)) * float(128**-0.5)
            if mask is not None and i % 2 == 0:
                scores = scores + mask
            h = (mx.softmax(scores, -1) @ v).transpose(0, 2, 1, 3).reshape(batch, length, width)
            x = x + linear(h, a + "oProj")
            h = norm(x, layer + "postAttentionLayernorm")
            p = layer + "mlp."
            gate = linear(h, p + "gateProj")
            x = x + linear((gate * mx.sigmoid(gate)) * linear(h, p + "upProj"), p + "downProj")
            mx.eval(x)
        return norm(x, prefix + ".norm")

    rng = np.random.default_rng(314)
    text = mx.array(rng.normal(0, 0.1, (1, 5, 1024)).astype(np.float32))
    tables = mx.load(str(args.model / "text/text_weights.safetensors"))
    lyric = tables["embedTokens.weight"][mx.array(rng.integers(0, 151669, (1, args.lyric_length)).astype(np.int32))]
    timbre = mx.load(str(args.model / "dit/silence_latent.safetensors"))["silence_latent"][:, :750].astype(mx.float32)
    assert timbre.shape == (1, 750, 64)
    save("text.f32", text)
    save("lyric.f16", lyric)
    save("timbre.f32", timbre)
    lyric_hidden = layers(linear(lyric, "lyricEncoder.embedTokens").astype(mx.float32), "lyricEncoder", 8, True).astype(mx.float16).astype(mx.float32)
    t = layers(linear(timbre, "timbreEncoder.embedTokens"), "timbreEncoder", 4, True)[:, :1]
    save("packed.f32", mx.concatenate([lyric_hidden, t, linear(text, "textProjector")], axis=1))
    save("null.f32", weights["nullConditionEmb"].astype(mx.float32))

    # Nine complete source groups exercise the eight-group batch and final partial batch.
    source = mx.array(rng.normal(0, 0.4, (1, 47, 64)).astype(np.float32))
    save("source.f32", source)
    x = linear(source[:, :45], "audioTokenizer.audioAcousticProj").reshape(9, 5, 2048)
    p = "audioTokenizer.attentionPooler"
    tokens = linear(x, p + ".embedTokens")
    cls = mx.broadcast_to(weights[p + ".specialToken"].astype(mx.float32), (9, 1, 2048))
    pooled = layers(mx.concatenate([cls, tokens], axis=1), p, 2, False)[:, 0]
    z = linear(pooled, "audioTokenizer.quantizer.projectIn")
    half = mx.array([3.5, 3.5, 3.5, 2.0, 2.0, 2.0])
    offset = mx.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
    ratio = offset / half
    shift = 0.5 * mx.log((1 + ratio) / (1 - ratio))
    codes = mx.round(mx.tanh(z + shift) * half - offset) / mx.array([4, 4, 4, 2, 2, 2])
    q = linear(codes, "audioTokenizer.quantizer.projectOut")
    h = linear(q, "detokenizer.embedTokens")[:, None, :] + weights["detokenizer.specialTokens"]
    save("cover.f32", linear(layers(h, "detokenizer", 2, False), "detokenizer.projOut"))


if __name__ == "__main__":
    main()
