"""Files shared by the Core AI exporter and the macOS app bundler."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


@dataclass(frozen=True)
class Stage:
    folder: str
    asset: str
    weights: str
    exporter: str

    @property
    def files(self):
        names = ["manifest.json", *(f"{self.asset}/{name}" for name in ("main.hash", "main.mlirb", "metadata.json"))]
        if self.exporter == "conditioning":
            names.append("null.f32")
        return names


STAGES = (
    Stage("dit/CoreAIDecoder", "Decoder.aimodel", "dit/dit_weights.safetensors", "dit"),
    Stage("dit/CoreAIConditioner", "Conditioner.aimodel", "dit/dit_weights.safetensors", "conditioning"),
    Stage("text/CoreAITextEncoder", "Conditioning.aimodel", "text/text_weights.safetensors", "text_encoder"),
    Stage("vae/CoreAIAudioVAE", "Codec.aimodel", "vae/vae_weights.safetensors", "audio_vae"),
)


def digest(path):
    # Works with the system Python supplied by Xcode Command Line Tools.
    result = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.digest()


def validate_files(stage, folder):
    for name in stage.files:
        path = folder / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid asset file {path}")
    asset = folder / stage.asset
    if asset.is_symlink() or digest(asset / "main.mlirb") != (asset / "main.hash").read_bytes():
        raise ValueError(f"Invalid compiled program digest in {asset}")
    if stage.exporter == "conditioning" and (folder / "null.f32").stat().st_size != 2048 * 4:
        raise ValueError(f"Invalid unconditional embedding in {folder}")


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        # cp attempts an APFS clone before falling back to a regular file copy.
        subprocess.run(["/bin/cp", "-c", source, destination], check=True)
    else:
        shutil.copyfile(source, destination)


def copy_stage(stage, source, target):
    for name in stage.files:
        copy_file(source / name, target / name)


def embed_packs(source, destination):
    variants = {}
    for variant, label in (("turbo", "Turbo Core AI"), ("sft", "SFT Core AI"), ("base", "Base Core AI")):
        for name in (variant, label):
            folder = source / name
            if folder.exists() or folder.is_symlink():
                if variant in variants:
                    raise ValueError(f"Choose one local {variant} pack in {source}")
                variants[variant] = folder
    if not variants:
        raise ValueError(f"Expected a turbo, sft or base pack directory inside {source}")
    for variant, folder in variants.items():
        for stage in STAGES:
            origin = folder / stage.folder
            if json.loads((origin / "manifest.json").read_text()).get("formatVersion") != 1:
                raise ValueError(f"Unsupported pack format in {origin}")
            target = destination / variant / stage.folder
            copy_stage(stage, origin, target)
            validate_files(stage, target)
        print(f"Embedded {variant} Core AI pack", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy verified built-in Core AI packs into a new app bundle.")
    parser.add_argument("source", type=Path, help="Directory containing turbo, sft and/or base packs")
    parser.add_argument("destination", type=Path, help="New app resource directory")
    args = parser.parse_args()
    try:
        if args.destination.exists() or args.destination.is_symlink():
            raise FileExistsError(args.destination)
        embed_packs(args.source, args.destination)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Core AI packaging failed: {error}\n")
