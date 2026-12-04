"""Export the ACE-Step condition encoders and grouped cover distillation from Cantis weights."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import coreai_torch
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


WIDTH, HEADS, KV_HEADS, HEAD = 2048, 16, 8, 128
COVER_GROUPS = 8


def check_weights(checkpoint):
    layers = {"lyricEncoder": 8, "timbreEncoder": 4, "audioTokenizer.attentionPooler": 2, "detokenizer": 2}
    names = set(checkpoint.keys())
    for stack, count in layers.items():
        prefix = stack + ".layers."
        indices = {int(key.removeprefix(prefix).split(".")[0]) for key in names if key.startswith(prefix)}
        if indices != set(range(count)):
            raise ValueError(f"{stack} must have {count} layers")
    if checkpoint.get_slice("nullConditionEmb").get_shape() != [1, 1, WIDTH]:
        raise ValueError("Unsupported unconditional embedding shape")
    for key in names:
        if key.startswith(("lyricEncoder.", "timbreEncoder.", "audioTokenizer.", "detokenizer.", "textProjector.")) or key == "nullConditionEmb":
            if checkpoint.get_slice(key).get_dtype() != "F16":
                raise ValueError(f"Expected FP16 checkpoint tensor {key}")


class ConditionGraph(nn.Module):
    def __init__(self, checkpoint, prefixes):
        super().__init__()
        for name in checkpoint.keys():
            if any(name.startswith(p) for p in prefixes):
                self.register_buffer(name.replace(".", "__"), checkpoint.get_tensor(name))
        self.register_buffer("frequency", 1_000_000.0 ** (-torch.arange(0, HEAD, 2).float() / HEAD))

    def w(self, name):
        return getattr(self, name.replace(".", "__"))

    def linear(self, x, name):
        weight = self.w(name + ".weight").to(x.dtype)
        bias = getattr(self, (name + ".bias").replace(".", "__"), None)
        return F.linear(x, weight, None if bias is None else bias.to(x.dtype))

    def norm(self, x, name):
        width = x.shape[-1]
        inv = (x.square().sum(-1, keepdim=True) + width * 1e-6).rsqrt() * width**0.5
        return (x * inv) * self.w(name + ".weight").to(x.dtype)

    def layers(self, x, prefix, count, positions, sliding=False):
        batch, length, width = x.shape
        angles = positions.float().reshape(-1, 1) * self.frequency
        cosine, sine = angles.cos(), angles.sin()

        def rotate(x):
            f, s = x.contiguous().chunk(2, dim=-1)
            return torch.cat((f * cosine - s * sine, f * sine + s * cosine), dim=-1)

        if sliding:
            distance = (positions[:, None] - positions[None, :]).abs()
            window = (distance > 128).float() * -1e9
        for index in range(count):
            layer = f"{prefix}.layers.{index}."
            attn = layer + "selfAttn."
            h = self.norm(x, layer + "inputLayernorm")
            q = self.linear(h, attn + "qProj").reshape(batch, length, HEADS, HEAD)
            k = self.linear(h, attn + "kProj").reshape(batch, length, KV_HEADS, HEAD)
            v = self.linear(h, attn + "vProj").reshape(batch, length, KV_HEADS, HEAD)
            q = rotate(self.norm(q, attn + "qNorm").transpose(1, 2))
            k = rotate(self.norm(k, attn + "kNorm").transpose(1, 2)).repeat_interleave(HEADS // KV_HEADS, 1)
            v = v.transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, 1)
            scores = (q @ k.transpose(-1, -2)) * HEAD**-0.5
            if sliding and index % 2 == 0:
                scores = scores + window
            attention = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, width)
            x = x + self.linear(attention, attn + "oProj")
            h = self.norm(x, layer + "postAttentionLayernorm")
            mlp = layer + "mlp."
            x = x + self.linear(F.silu(self.linear(h, mlp + "gateProj")) * self.linear(h, mlp + "upProj"), mlp + "downProj")
        return self.norm(x, prefix + ".norm")


class SequenceBranch(ConditionGraph):
    def __init__(self, weights, kind):
        super().__init__(weights, [kind + "."])
        self.kind = kind

    def forward(self, sequence, positions):
        h = self.linear(sequence, self.kind + ".embedTokens").float()
        if self.kind == "lyricEncoder":
            return self.layers(h, self.kind, 8, positions, sliding=True).half().float()
        return self.layers(h, self.kind, 4, positions, sliding=True)[:, :1]


class TextProjection(ConditionGraph):
    def forward(self, sequence):
        return self.linear(sequence, "textProjector")


class CoverGraph(ConditionGraph):
    def forward(self, source):
        pool = "audioTokenizer.attentionPooler"
        frames = self.linear(source, "audioTokenizer.audioAcousticProj").reshape(COVER_GROUPS, 5, WIDTH)
        frames = self.linear(frames, pool + ".embedTokens")
        cls = self.w(pool + ".specialToken").float().expand(COVER_GROUPS, 1, WIDTH)
        pooled = self.layers(torch.cat((cls, frames), dim=1), pool, 2, torch.arange(6))[:, 0]
        z = self.linear(pooled, "audioTokenizer.quantizer.projectIn")
        half = torch.tensor([3.5, 3.5, 3.5, 2.0, 2.0, 2.0])
        offset = torch.tensor([0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
        shift = torch.atanh(offset / half)
        codes = torch.round(torch.tanh(z + shift) * half - offset) / torch.tensor([4, 4, 4, 2, 2, 2])
        quantized = self.linear(codes, "audioTokenizer.quantizer.projectOut")
        h = self.linear(quantized, "detokenizer.embedTokens").unsqueeze(1) + self.w("detokenizer.specialTokens").float()
        result = self.layers(h, "detokenizer", 2, torch.arange(5))
        return self.linear(result, "detokenizer.projOut").reshape(1, COVER_GROUPS * 5, 64)


def convert(weights_file, output):
    if output.exists():
        raise FileExistsError(output)
    converter = coreai_torch.TorchConverter()

    def add(name, module, args, names, dynamic=None):
        program = torch.export.export(module.eval(), args, dynamic_shapes=dynamic)
        program = program.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(program, entrypoint_name=name, input_names=names, output_names=["hidden"])

    with safe_open(weights_file, framework="pt") as weights:
        check_weights(weights)
        text_length = torch.export.Dim("text", min=1, max=256)
        add("text", TextProjection(weights, ["textProjector."]), (torch.zeros(1, 8, 1024),),
            ["sequence"], ({1: text_length},))
        lyric_length = torch.export.Dim.AUTO
        add("lyrics", SequenceBranch(weights, "lyricEncoder"),
            (torch.zeros(1, 8, 1024).half(), torch.arange(8, dtype=torch.int32)),
            ["sequence", "positions"], ({1: lyric_length}, {0: lyric_length}))
        add("timbre", SequenceBranch(weights, "timbreEncoder"),
            (torch.zeros(1, 750, 64), torch.arange(750, dtype=torch.int32)), ["sequence", "positions"])
        add("cover", CoverGraph(weights, ["audioTokenizer.", "detokenizer."]),
            (torch.zeros(1, COVER_GROUPS * 5, 64),), ["source"])
        null = weights.get_tensor("nullConditionEmb").float().numpy()

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        package = Path(temporary) / "Conditioner"
        package.mkdir()
        converter.to_coreai().save_asset(package / "Conditioner.aimodel")
        null.astype("<f4").tofile(package / "null.f32")
        with weights_file.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        (package / "manifest.json").write_text(json.dumps({"formatVersion": 1, "weightsSHA256": digest}) + "\n")
        package.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.weights, args.output)
