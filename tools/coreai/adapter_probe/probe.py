"""Compare swappable LoRA factors in one resident Core AI projection with a merged reference."""

import argparse
import asyncio
import json
import resource
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
from coreai import authoring as ops
from coreai.runtime import NDArray


def build_projection(path, weight, frames, rank):
    output_width, input_width = weight.shape
    axes = np.array([1, 0], dtype=np.uint32)
    module = ops.Module.create()
    with module:
        @ops.graph
        def main(
            x: Annotated[ops.Value, ops.TensorSpec([frames, input_width], weight.dtype)],
            a: Annotated[ops.Value, ops.TensorSpec([rank, input_width], weight.dtype)],
            b: Annotated[ops.Value, ops.TensorSpec([output_width, rank], weight.dtype)],
            gain: Annotated[ops.Value, ops.TensorSpec([1, 1], weight.dtype)],
        ) -> Annotated[ops.Value, ops.TensorSpec([frames, output_width], weight.dtype, name="y")]:
            # Explicit accumulator width keeps long K/V dot products accurate on
            # both FP16 and FP32 assets. Preserve the stored precision of W, A and B.
            x32 = ops.cast(x, np.float32)
            w32 = ops.cast(np.ascontiguousarray(weight.T), np.float32)
            base = ops.batch_matmul(x32, w32)
            down = ops.batch_matmul(x32, ops.transpose(ops.cast(a, np.float32), axes))
            up = ops.batch_matmul(down, ops.transpose(ops.cast(b, np.float32), axes))
            y = ops.add(base, ops.broadcasting_mul(ops.cast(gain, np.float32), up))
            return ops.cast(y, weight.dtype.type)

    module.verify()
    return ops.AIProgram(module).save_asset(path)


def strided(rng, rows, cols, scale, dtype):
    # Positive-stride noncontiguous view, including padding between feature values.
    storage = rng.normal(0, scale, (rows, cols * 2)).astype(dtype)
    return storage[:, ::2]


async def exercise(path, input_width, output_width, rank, dtype):
    rng = np.random.default_rng(1937)
    frames = 7
    weight = rng.normal(0, input_width ** -0.5, (output_width, input_width)).astype(dtype)
    x = strided(rng, frames, input_width, 1, dtype)
    adapters = [
        (strided(rng, rank, input_width, input_width ** -0.5, dtype),
         strided(rng, rank, output_width, rank ** -0.5, dtype).T)
        for _ in range(2)
    ]
    build_projection(path, weight, frames, rank)
    asset = ops.AIModelAsset.load(path)
    errors = {}
    outputs = {}
    async with asset.executable() as model:
        projection = model.load_function("main")
        for name, index, gain in [("base", 0, 0.0), ("first", 0, 1.5), ("second", 1, 1.5), ("base_again", 1, 0.0)]:
            a, b = adapters[index]
            values = {"x": x, "a": a, "b": b, "gain": np.array([[gain]], dtype=weight.dtype)}
            tensors = {key: NDArray(value) for key, value in values.items()}
            result = (await projection(tensors))["y"].numpy().copy()
            # Oracle materializes W + gain * B @ A in FP64. Runtime never receives it.
            merged = weight.astype(np.float64) + gain * (b.astype(np.float64) @ a.astype(np.float64))
            expected = x.astype(np.float64) @ merged.T
            if result.shape != expected.shape or not np.isfinite(result).all():
                raise ValueError(f"Invalid {name} output: {result.shape}")
            tolerance = 0.007 if dtype == np.float16 else 0.0003
            np.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance)
            errors[name] = float(np.max(np.abs(result - expected)))
            outputs[name] = result

    np.testing.assert_array_equal(outputs["base"], outputs["base_again"])
    for left, right in [("base", "first"), ("base", "second"), ("first", "second")]:
        if np.allclose(outputs[left], outputs[right]):
            raise AssertionError(f"Indistinguishable outputs for {left} and {right}")
    return {
        "shape": {"frames": frames, "in": input_width, "out": output_width, "rank": rank},
        "dtype": np.dtype(dtype).name,
        "process_peak_rss_bytes_through_case": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "base_tensor_bytes": weight.nbytes,
        "one_adapter_tensor_bytes": sum(t.nbytes for t in adapters[0]),
        "asset_bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
        "max_abs_error": errors,
    }


async def run(full_width):
    with tempfile.TemporaryDirectory(prefix="cantis-adapter-") as folder:
        root = Path(folder)
        cases = [("small", 13, 9, 3, np.float32)]
        if full_width:
            # The 2B K/V projection has 16 query heads, 8 KV heads, 128 values per head.
            cases.extend([("kv_2b_fp32", 2048, 1024, 8, np.float32), ("kv_2b_fp16", 2048, 1024, 8, np.float16)])
        for name, input_width, output_width, rank, dtype in cases:
            result = await exercise(root / f"{name}.aimodel", input_width, output_width, rank, dtype)
            print(json.dumps({name: result}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-width", action="store_true", help="also test a 2B decoder K or V projection")
    asyncio.run(run(parser.parse_args().full_width))
