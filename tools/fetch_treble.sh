#!/bin/sh
# Stage the exact Mac checkpoint outside the source tree. The signed app
# carries its own copy, so offline renders never require network access.
set -eu
revision=5aa8e7a474fcbec2bda8e8709da2dd81e412ba71
digest=b8dbde43cbc9fedbdab024654455da8fcc137f59cfa48844c30d104e3e53a45e
output=${CANTIS_TREBLE_FILE:-"$HOME/Library/Caches/CantisBuild/CantisTreble.safetensors"}
valid() { [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d ' ' -f1)" = "$digest" ]; }
if [ "${1:-}" = --embed ]; then
    valid "$output" || { echo "error: Run tools/fetch_treble.sh before building Cantis for Mac." >&2; exit 1; }
    cp "$output" "$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/CantisTreble.safetensors"
    exit 0
fi
valid "$output" && exit 0
mkdir -p "$(dirname "$output")"
tmp=$(mktemp "$output.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
curl --fail --silent --show-error --location --retry 3 --proto '=https' \
    "https://huggingface.co/Team-AER/cantis-subband-lbm-4.52m/resolve/$revision/model.safetensors" -o "$tmp"
valid "$tmp" || { echo "Invalid treble checkpoint" >&2; exit 1; }
mv "$tmp" "$output"
