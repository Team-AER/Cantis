"""Build, upload and catalog the prebuilt Core AI packs Cantis downloads with its built-in models.

Each built-in model's Hugging Face repo holds its pack under coreai/. After uploading, this script
pins the commit and rewrites Cantis/Resources/CoreAIPacks.json with every file's size and SHA-256,
so the app knows the download size up front and verifies each file it fetches.

Authentication comes from an existing `hf auth login`. This script never reads, prints or stores a token.
"""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

from pack_files import STAGES, copy_stage, digest, validate_files


TOOLS = Path(__file__).resolve().parent
REPOSITORY = TOOLS.parent.parent
CATALOG = REPOSITORY / "Cantis" / "Resources" / "CoreAIPacks.json"
REMOTE_FOLDER = "coreai"
DEFAULT_PYTHON = Path("/tmp/cantis-pack-env/bin/python")
HUB = "https://huggingface.co"
# The Hugging Face CLI, run through uvx when it is not installed.
HF = ["hf"] if shutil.which("hf") else ["uvx", "--from", "huggingface_hub", "hf"]

# Must match ModelDownloader.manifest(for:) in Cantis/Services/ModelDownloader.swift.
VARIANTS = {
    "turbo": ("Team-AER/ace-step-v1.5-mlx", "Turbo Core AI"),
    "sft": ("Team-AER/ace-step-v1.5-sft-mlx", "SFT Core AI"),
    "base": ("Team-AER/ace-step-v1.5-base-mlx", "Base Core AI"),
    "xl-turbo": ("Team-AER/ace-step-v1.5-xl-turbo-mlx", "XL Turbo Core AI"),
}


def show(command):
    return " ".join(shlex.quote(str(part)) for part in command)


def listed_files(pack):
    """The exact files the app installs, in catalog order, with each stage validated first."""
    files = []
    for stage in STAGES:
        folder = pack / stage.folder
        validate_files(stage, folder)
        if json.loads((folder / "manifest.json").read_text()).get("formatVersion") != 1:
            raise ValueError(f"Unsupported pack format in {folder}")
        files.extend(f"{stage.folder}/{name}" for name in stage.files)
    return files


def find_existing(source, variant):
    _, label = VARIANTS[variant]
    found = [source / name for name in (variant, label) if (source / name).is_dir()]
    if len(found) > 1:
        raise ValueError(f"Choose one local {variant} pack in {source}")
    return found[0] if found else None


def hub_json(path):
    request = urllib.request.Request(f"{HUB}/api/{path}", headers={"User-Agent": "cantis-publish-packs"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def check_upload(repo, revision, entries):
    """Compare the uploaded tree with the local files using public metadata only."""
    tree = hub_json(f"models/{repo}/tree/{revision}/{REMOTE_FOLDER}?recursive=true")
    remote = {item["path"]: item for item in tree if item.get("type") == "file"}
    for entry in entries:
        item = remote.get(f"{REMOTE_FOLDER}/{entry['path']}")
        if item is None:
            raise ValueError(f"{repo}@{revision} is missing {entry['path']}")
        lfs = item.get("lfs") or {}
        if lfs.get("size", item.get("size")) != entry["bytes"]:
            raise ValueError(f"{repo}@{revision} has a different size for {entry['path']}")
        if lfs.get("oid") and lfs["oid"] != entry["sha256"]:
            raise ValueError(f"{repo}@{revision} has different contents for {entry['path']}")


def write_catalog(updates):
    catalog = json.loads(CATALOG.read_text()) if CATALOG.exists() else {"formatVersion": 1, "packs": {}}
    if catalog.get("formatVersion") != 1:
        raise ValueError(f"Unsupported catalog format in {CATALOG}")
    catalog["packs"].update(updates)
    catalog["packs"] = dict(sorted(catalog["packs"].items()))
    temporary = CATALOG.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(catalog, indent=2) + "\n")
    temporary.replace(CATALOG)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for variant in VARIANTS:
        parser.add_argument(f"--{variant}", dest=variant, type=Path, metavar="MODEL",
                            help=f"Converted {variant} model folder to build a pack from")
    parser.add_argument("--from-packs", type=Path, metavar="DIR",
                        help="Publish packs already built into DIR (turbo/sft/base/xl-turbo or 'Turbo Core AI' and so on) instead of building")
    parser.add_argument("--out", type=Path, metavar="DIR", help="New directory for built packs (required when building)")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable),
                        help="Python with the pack-builder dependencies (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without building, uploading or writing anything")
    args = parser.parse_args()

    models = {variant: getattr(args, variant) for variant in VARIANTS if getattr(args, variant)}
    if bool(models) == bool(args.from_packs):
        parser.error("give --turbo/--sft/--base model folders to build, or --from-packs with built packs")
    if models and not args.out:
        parser.error("--out is required when building packs")
    if args.out and args.out.exists() and any(args.out.iterdir()):
        parser.error(f"choose a new or empty --out directory, {args.out} has files")

    # Plan which pack each variant publishes. Sharing turbo's stages keeps SFT and Base builds short.
    plan = []
    for variant in VARIANTS:
        repo, label = VARIANTS[variant]
        if args.from_packs:
            pack = find_existing(args.from_packs, variant)
            if pack is None:
                continue
            build = None
        else:
            if variant not in models:
                continue
            pack = args.out / label
            build = [args.python, "-B", TOOLS / "build_pack.py", models[variant], pack]
            if variant != "turbo" and "turbo" in models:
                build += ["--reuse-pack", args.out / VARIANTS["turbo"][1]]
        plan.append((variant, repo, pack, build))
    if not plan:
        parser.error(f"no supported pack found in {args.from_packs}")

    if args.dry_run:
        print("Dry run. Nothing is built, uploaded or written.\n")
    elif shutil.which(HF[0]) is None:
        parser.exit(1, "Install uv (or the Hugging Face CLI) and run `uvx --from huggingface_hub hf auth login` first.\n")
    elif subprocess.run([*HF, "auth", "whoami"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        parser.exit(1, "Run `uvx --from huggingface_hub hf auth login` with an account that can write to the Team-AER repos.\n")

    updates = {}
    try:
        for variant, repo, pack, build in plan:
            print(f"== {variant} -> {repo}/{REMOTE_FOLDER}/")
            if build:
                print("  build:  " + show(build))
                if not args.dry_run:
                    args.out.mkdir(parents=True, exist_ok=True)
                    subprocess.run(build, check=True)
            upload = [*HF, "upload", repo, f"<{variant} upload folder>", REMOTE_FOLDER, "--repo-type", "model",
                      "--commit-message", f"Publish the {variant} Core AI pack"]
            if args.dry_run:
                if pack.is_dir():
                    names = listed_files(pack)
                    size = sum((pack / name).stat().st_size for name in names)
                    print(f"  pack:   {pack} ({len(names)} files, {size:,} bytes)")
                else:
                    print(f"  pack:   {pack} (built above)")
                print("  upload: " + show(upload))
                print(f"  record: the commit, sizes and SHA-256s for {variant} in {CATALOG.relative_to(REPOSITORY)}")
                continue

            names = listed_files(pack)
            entries = [{"path": name, "bytes": (pack / name).stat().st_size, "sha256": digest(pack / name).hex()}
                       for name in names]
            # Upload exactly the files the app installs, cloned on APFS so this costs no extra space.
            with tempfile.TemporaryDirectory(prefix=".cantis-publish-", dir=pack.parent) as temporary:
                folder = Path(temporary) / variant
                for stage in STAGES:
                    copy_stage(stage, pack / stage.folder, folder / stage.folder)
                upload[len(HF) + 2] = folder
                print("  upload: " + show(upload))
                subprocess.run(upload, check=True)
            revision = hub_json(f"models/{repo}/revision/main")["sha"]
            check_upload(repo, revision, entries)
            print(f"  pinned: {revision}")
            updates[variant] = {"repo": repo, "revision": revision, "files": entries}
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, urllib.error.URLError) as error:
        if updates:
            write_catalog(updates)
            print(f"Recorded {', '.join(sorted(updates))} in {CATALOG} before stopping.", file=sys.stderr)
        parser.exit(1, f"Publishing failed: {error}\n")

    if updates:
        write_catalog(updates)
        print(f"\nUpdated {CATALOG.relative_to(REPOSITORY)}. Commit it so the app offers these packs.")


if __name__ == "__main__":
    main()
