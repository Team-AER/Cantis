"""Build a complete Cantis Core AI pack from local converted checkpoints."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from safetensors import safe_open

from dit.export import Architecture, XL, weight_shapes
from pack_files import STAGES, copy_stage, digest, validate_files


TOOLS = Path(__file__).resolve().parent


def decoder_geometry(path):
    with safe_open(path, framework="numpy") as checkpoint:
        first = checkpoint.get_slice("decoder.projIn.weight").get_shape()
        match = next((dims for dims in (Architecture(), XL) if first == [dims.width, 2, 192]), None)
        if match is None:
            raise ValueError(f"Unsupported ACE-Step decoder input projection {first}")
        begin, block, end, adapter = weight_shapes(match)
        expected = {f"decoder.{name}": shape for name, shape in (begin | end).items()}
        expected.update({f"decoder.layers.{i}.{name}": shape for i in range(match.layers) for name, shape in block.items()})
        actual = {key for key in checkpoint.keys() if key.startswith("decoder.")}
        if expected.keys() != actual:
            raise ValueError("Checkpoint contains an unsupported decoder layout")
        for name, shape in expected.items():
            entry = checkpoint.get_slice(name)
            if entry.get_dtype() != "F16" or tuple(entry.get_shape()) != shape:
                raise ValueError(f"Unexpected shape or dtype for {name}")
    return {"architecture": asdict(match), **{group: {k: list(v) for k, v in table.items()} for group, table in
                                             (("begin", begin), ("block", block), ("end", end), ("adapter", adapter))}}


def compatible(stage, folder, checkpoint_hash, geometry):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("formatVersion") != 1:
        return False
    if stage.exporter == "dit":
        return all(manifest.get(key) == value for key, value in geometry.items())
    return manifest.get("weightsSHA256") == checkpoint_hash


def build(weights, output, reuse):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory. Existing pack preserved at {output}")
    checkpoints = {stage.weights for stage in STAGES}
    hashes = {name: digest(weights / name).hex() for name in sorted(checkpoints)}
    geometry = decoder_geometry(weights / STAGES[0].weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cantis-coreai-", dir=output.parent) as temporary:
        staged = Path(temporary) / "pack"
        for stage in STAGES:
            target = staged / stage.folder
            target.parent.mkdir(parents=True, exist_ok=True)
            for root in reuse:
                source = root / stage.folder
                if (source / "manifest.json").is_file() and compatible(stage, source, hashes[stage.weights], geometry):
                    print(f"Reusing {source}", flush=True)
                    copy_stage(stage, source, target)
                    break
            else:
                print(f"Exporting {stage.folder}", flush=True)
                arguments = [weights / stage.weights, target]
                if stage.exporter == "dit":
                    arguments = [target]
                    if geometry["architecture"]["width"] == XL.width:
                        arguments.append("--xl")
                subprocess.run([sys.executable, "-B", TOOLS / stage.exporter / "export.py", *arguments], check=True)
            validate_files(stage, target)
            if not compatible(stage, target, hashes[stage.weights], geometry):
                raise ValueError(f"Exported {stage.folder} does not match the selected checkpoint")
        # The final path is populated in one same-volume rename, after every stage validates.
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    print(f"Pack ready at {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Converted Cantis model root containing dit, text and vae")
    parser.add_argument("output", type=Path, help="New directory to select in Cantis")
    parser.add_argument("--reuse-pack", type=Path, action="append", default=[], metavar="PACK",
                        help="Reuse compatible stages from a trusted previous pack or staged model root (repeatable)")
    args = parser.parse_args()
    try:
        build(args.weights, args.output, args.reuse_pack)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Pack build failed: {error}\n")
