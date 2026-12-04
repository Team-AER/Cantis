"""Assemble the mobile SFT installation or its optional Turbo add-on."""
import argparse
import json
from pathlib import Path
import tempfile

from pack_files import STAGES, copy_file, copy_stage, digest, validate_files


def prepare(weights, pack, output, turbo=False):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "model"
        for stage in STAGES:
            if stage.exporter == "dit" or (turbo and stage.exporter != "conditioning"):
                continue  # The app bundles the decoder graphs. Both models share the SFT text and VAE installation.
            source = pack / stage.folder
            validate_files(stage, source)
            checksum = json.loads((source / "manifest.json").read_text())["weightsSHA256"]
            if digest(weights / stage.weights).hex() != checksum:
                raise ValueError(f"Checkpoint does not match {source}")
            copy_stage(stage, source, root / "CoreAI" / stage.folder)
            copy_file((weights / stage.weights).resolve(), root / stage.weights)
        files = ["dit/silence_latent.safetensors"]
        if not turbo:
            files.extend(["text/text_vocab.json", "text/text_merges.txt"])
            if (weights / "text/text_added_tokens.json").is_file():
                files.append("text/text_added_tokens.json")
        for relative in files:
            copy_file((weights / relative).resolve(), root / relative)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--turbo", action="store_true", help="Prepare the Turbo add-on for an existing SFT installation.")
    args = parser.parse_args()
    prepare(args.weights, args.pack, args.output, args.turbo)
