"""Author the first Cantis Qwen3 normalization layer and emit an MLX parity fixture."""

import argparse
import json
from pathlib import Path
from typing import Annotated
from urllib.request import Request, urlopen

from coreai import authoring as ai
import mlx.core as mx
import numpy as np


REVISION = "75a8d3b1c857b89e838e184b14b6d58554e89741"
WEIGHT_URL = f"https://huggingface.co/Team-AER/ace-step-v1.5-mlx/resolve/{REVISION}/text/text_weights.safetensors"
KEY = "layers.0.inputLayernorm.weight"
WIDTH = 1024
ROWS = 4
EPSILON = 1e-6


def fetch_range(start, count):
    end = start + count - 1
    request = Request(f"{WEIGHT_URL}?slice={start}", headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=30) as response:
        expected_range = f"bytes {start}-{end}/"
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected_range):
            raise ValueError("The host did not return the requested byte range.")
        return response.read(count)


def read_scale(path):
    def read_at(start, count):
        if path is None:
            data = fetch_range(start, count)
        else:
            with path.open("rb") as file:
                file.seek(start)
                data = file.read(count)
        if len(data) != count:
            raise ValueError("Incomplete safetensors read.")
        return data

    header_size = int.from_bytes(read_at(0, 8), "little")
    if not 0 < header_size <= 1_000_000:
        raise ValueError("Unexpected header size.")
    description = json.loads(read_at(8, header_size))[KEY]
    start, end = description["data_offsets"]
    if (description["dtype"], description["shape"]) != ("F16", [WIDTH]) or end - start != 2 * WIDTH or start < 0:
        raise ValueError(f"{KEY} must contain {WIDTH} FP16 elements.")
    return np.frombuffer(read_at(8 + header_size + start, end - start), dtype="<f2").copy()


def export_graph(scale, destination):
    shape = [1, ROWS, WIDTH]
    input_spec = ai.TensorSpec(shape=shape, dtype=np.float16)
    output_spec = ai.TensorSpec(shape=shape, dtype=np.float16, name="normalized")
    module = ai.Module.create()
    with module:
        @ai.graph
        def main(hidden: Annotated[ai.Value, input_spec]) -> Annotated[ai.Value, output_spec]:
            hidden32 = ai.cast(hidden, np.float32)
            squared_sum = ai.reduce_sum(ai.mul(hidden32, hidden32), [2])
            squared_sum = ai.reshape(squared_sum, [1, ROWS, 1])
            denominator = ai.add(squared_sum, np.full((1, ROWS, 1), WIDTH * EPSILON, dtype=np.float32))
            inverse = ai.mul(ai.rsqrt(denominator), np.full((1, ROWS, 1), np.sqrt(WIDTH), dtype=np.float32))
            normalized = ai.mul(hidden32, ai.broadcast_to(inverse, shape))
            weighted = ai.mul(normalized, ai.broadcast_to(scale.astype(np.float32), shape))
            return ai.cast(weighted, np.float16)

    module.verify()
    ai.AIProgram(module).save_asset(destination)


def make_fixture(scale, destination):
    rng = np.random.default_rng(587)
    # Silence, near-silence, and two independent ordinary activations.
    inputs = rng.standard_normal((1, ROWS, WIDTH)).astype(np.float16)
    inputs[0, 0] = 0
    inputs[0, 1] *= np.float16(0.0001)
    result = mx.fast.rms_norm(mx.array(inputs), mx.array(scale), EPSILON)
    fixture = {
        "shape": list(inputs.shape),
        "input": inputs.flatten().tolist(),
        "expected": np.asarray(result).flatten().tolist(),
    }
    destination.write_text(json.dumps(fixture, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="Local Cantis text/text_weights.safetensors")
    source.add_argument("--fetch", action="store_true", help="Read the header and one tensor from the pinned Cantis release")
    parser.add_argument("output", type=Path, help="New directory for the .aimodel and fixture")
    args = parser.parse_args()
    scale = read_scale(args.weights)
    args.output.mkdir()
    export_graph(scale, args.output / "InputNorm.aimodel")
    make_fixture(scale, args.output / "fixture.json")


if __name__ == "__main__":
    main()
