"""Convert Cantis's Oobleck codec to Core AI using its fused MLX checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import coreai_torch
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


STRIDES = (10, 6, 4, 4, 2)
HOP = 1920
MAX_FRAMES = 82


class CodecGraph(nn.Module):
    def __init__(self, weights, side):
        super().__init__()
        self.side = side
        for key, value in weights.items():
            if not key.startswith(side + "."):
                continue
            if value.dtype != torch.float16:
                raise ValueError(f"{key} must be FP16")
            name = key[len(side) + 1:]
            if key.endswith("weight"):
                # MLX [out,k,in] to PyTorch [out,in,k] or transpose conv [in,out,k].
                perm = (2, 0, 1) if ".convT1." in key else (0, 2, 1)
                value = value.permute(*perm).contiguous()
            self.register_buffer(name.replace(".", "__"), value)

    def tensor(self, name):
        return getattr(self, name.replace(".", "__"))

    def conv(self, x, name, stride=1, dilation=1, padding=0, transpose=False, bias=True):
        w = self.tensor(name + ".weight").float()
        b = self.tensor(name + ".bias").float() if bias else None
        if transpose:
            return F.conv_transpose1d(x, w, b, stride=stride, padding=padding)
        return F.conv1d(x, w, b, stride=stride, padding=padding, dilation=dilation)

    def snake(self, x, name):
        a = self.tensor(name + ".alpha").exp().reshape(1, -1, 1).float()
        b = (self.tensor(name + ".beta").exp() + 1e-9).reshape(1, -1, 1).float()
        return x + torch.sin(a * x).square() / b

    def residuals(self, x, block):
        for i, dilation in enumerate((1, 3, 9), start=1):
            unit = f"{block}resUnit{i}."
            h = self.conv(self.snake(x, unit + "snake1"), unit + "conv1", dilation=dilation, padding=3 * dilation)
            x = x + self.conv(self.snake(h, unit + "snake2"), unit + "conv2")
        return x

    def forward(self, signal):
        x = self.conv(signal.transpose(1, 2), "conv1", padding=3)
        if self.side == "decoder":
            for i, stride in enumerate(STRIDES):
                prefix = f"blocks.{i}."
                x = self.conv(self.snake(x, prefix + "snake1"), prefix + "convT1",
                              stride=stride, padding=stride // 2, transpose=True)
                x = self.residuals(x, prefix)
            x = self.conv(self.snake(x, "snake1"), "conv2", padding=3, bias=False)
        else:
            for i, stride in enumerate(reversed(STRIDES)):
                prefix = f"blocks.{i}."
                x = self.residuals(x, prefix)
                x = self.conv(self.snake(x, prefix + "snake1"), prefix + "conv1",
                              stride=stride, padding=(stride + 1) // 2)
            x = self.conv(self.snake(x, "snake1"), "conv2", padding=1)[:, :64]
        return x.transpose(1, 2)


def convert(weights_file, output):
    weights = load_file(weights_file)
    converter = coreai_torch.TorchConverter()
    for name, side, hop, channels in [("decode", "decoder", 1, 64), ("encode", "encoder", HOP, 2)]:
        graph = CodecGraph(weights, side).eval()
        frames = torch.export.Dim("frames", min=1, max=MAX_FRAMES)
        sample = torch.zeros(1, 6 * hop, channels)
        program = torch.export.export(graph, (sample,), dynamic_shapes=({1: frames * hop},))
        program = program.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(program, entrypoint_name=name, input_names=["signal"], output_names=["output"])

    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        package = Path(temporary) / "AudioVAE"
        package.mkdir()
        converter.to_coreai().save_asset(package / "Codec.aimodel")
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
