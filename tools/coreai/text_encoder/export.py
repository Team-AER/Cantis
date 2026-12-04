"""Export Cantis-format Qwen3 weights to a Core AI text-conditioning package."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import coreai_torch
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Dimensions:
    vocab: int
    width: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int


PRODUCTION = Dimensions(151669, 1024, 28, 16, 8, 128, 3072)


def weight_shapes(d):
    yield "embedTokens.weight", (d.vocab, d.width)
    yield "norm.weight", (d.width,)
    for i in range(d.layers):
        prefix = f"layers.{i}."
        for name in ["inputLayernorm", "postAttentionLayernorm"]:
            yield prefix + name + ".weight", (d.width,)
        for name in ["qNorm", "kNorm"]:
            yield prefix + "selfAttn." + name + ".weight", (d.head_dim,)
        for name, size in [("qProj", d.heads), ("kProj", d.kv_heads), ("vProj", d.kv_heads)]:
            yield prefix + "selfAttn." + name + ".weight", (size * d.head_dim, d.width)
        yield prefix + "selfAttn.oProj.weight", (d.width, d.heads * d.head_dim)
        yield prefix + "mlp.gateProj.weight", (d.intermediate, d.width)
        yield prefix + "mlp.upProj.weight", (d.intermediate, d.width)
        yield prefix + "mlp.downProj.weight", (d.width, d.intermediate)


class TextGraph(nn.Module):
    def __init__(self, weights, d, length):
        super().__init__()
        self.d = d
        self.length = length
        for key, shape in weight_shapes(d):
            tensor = weights[key]
            if tuple(tensor.shape) != shape or tensor.dtype != torch.float16:
                raise ValueError(f"Expected FP16 {shape} at {key}, got {tensor.dtype} {tuple(tensor.shape)}")
            self.register_buffer(key.replace(".", "__"), tensor)
        frequencies = 1_000_000.0 ** (-torch.arange(0, d.head_dim, 2, dtype=torch.float32) / d.head_dim)
        angles = torch.arange(length)[:, None] * frequencies
        self.register_buffer("cosines", angles.cos())
        self.register_buffer("sines", angles.sin())
        self.register_buffer("causal", torch.triu(torch.full((length, length), -1e9), diagonal=1))

    def weight(self, key):
        return getattr(self, (key + ".weight").replace(".", "__"))

    def linear(self, x, key):
        return F.linear(x, self.weight(key).float())

    def norm(self, x, key):
        # Equivalent to rsqrt(mean(x*x) + 1e-6). This layout also works on the
        # macOS 27.2 GPU reduction backend when token dimensions exceed one.
        width = x.shape[-1]
        inv = (x.square().sum(-1, keepdim=True) + width * 1e-6).rsqrt() * width**0.5
        return (x * inv) * self.weight(key).float()

    def rotate(self, x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first * self.cosines - second * self.sines,
                          first * self.sines + second * self.cosines), dim=-1)

    def forward(self, tokens):
        d = self.d
        x = F.embedding(tokens, self.weight("embedTokens")).float()
        for i in range(d.layers):
            layer = f"layers.{i}."
            attn = layer + "selfAttn."
            h = self.norm(x, layer + "inputLayernorm")
            q = self.linear(h, attn + "qProj").reshape(1, self.length, d.heads, d.head_dim)
            k = self.linear(h, attn + "kProj").reshape(1, self.length, d.kv_heads, d.head_dim)
            v = self.linear(h, attn + "vProj").reshape(1, self.length, d.kv_heads, d.head_dim)
            q = self.rotate(self.norm(q, attn + "qNorm").transpose(1, 2))
            k = self.rotate(self.norm(k, attn + "kNorm").transpose(1, 2))
            k = k.repeat_interleave(d.heads // d.kv_heads, dim=1)
            v = v.transpose(1, 2).repeat_interleave(d.heads // d.kv_heads, dim=1)
            scores = (q @ k.transpose(-1, -2)) * d.head_dim**-0.5 + self.causal
            context = (scores.softmax(-1) @ v).transpose(1, 2).reshape(1, self.length, d.heads * d.head_dim)
            x = x + self.linear(context, attn + "oProj")
            h = self.norm(x, layer + "postAttentionLayernorm")
            mlp = layer + "mlp."
            x = x + self.linear(F.silu(self.linear(h, mlp + "gateProj")) * self.linear(h, mlp + "upProj"), mlp + "downProj")
        return self.norm(x, "norm")


class LyricGraph(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)

    def forward(self, tokens):
        return F.embedding(tokens, self.table)


def convert(weights_file, output, dimensions=PRODUCTION, text_limit=256, lyric_limit=2048):
    weights_file = Path(weights_file)
    weights = load_file(weights_file)
    converter = coreai_torch.TorchConverter()
    for name, graph, length in [
        ("encode", TextGraph(weights, dimensions, text_limit), text_limit),
        ("embed", LyricGraph(weights["embedTokens.weight"]), lyric_limit),
    ]:
        sample = torch.zeros((1, length), dtype=torch.int32)
        captured = torch.export.export(graph.eval(), (sample,))
        lowered = captured.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(lowered, entrypoint_name=name, input_names=["tokens"], output_names=["hidden"])

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        package = Path(temporary) / "TextEncoder"
        package.mkdir()
        converter.to_coreai().save_asset(package / "Conditioning.aimodel")
        with weights_file.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        manifest = {"formatVersion": 1, "architecture": asdict(dimensions), "weightsSHA256": digest,
                    "textLimit": text_limit, "lyricLimit": lyric_limit}
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        package.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Cantis text/text_weights.safetensors")
    parser.add_argument("output", type=Path, help="New package directory")
    args = parser.parse_args()
    convert(args.weights, args.output)
