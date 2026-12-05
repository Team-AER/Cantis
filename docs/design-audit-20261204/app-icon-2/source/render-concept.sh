#!/usr/bin/env bash
# render.sh ICON OUTDIR
set -euo pipefail
ictool="/Applications/Xcode.app/Contents/Applications/Icon Composer.app/Contents/Executables/ictool"
icon="$1"; out="$2"; mkdir -p "$out"
r() { "$ictool" "$icon" --export-image --output-file "$out/$1" --platform "${5:-iOS}" --rendition "$2" --width "$3" --height "$3" --scale 1 "${@:6}" >/dev/null; }
for rd in Default Dark ClearLight ClearDark; do r "$rd-1024.png" $rd 1024 1024; done
r "TintedLight-1024.png" TintedLight 1024 1024 iOS --tint-color 0.6 --tint-strength 0.75
r "TintedDark-1024.png" TintedDark 1024 1024 iOS --tint-color 0.6 --tint-strength 0.75
for s in 64 32 16; do for rd in Default Dark ClearLight TintedDark; do
  if [[ $rd == TintedDark ]]; then r "$rd-$s.png" $rd $s $s iOS --tint-color 0.6 --tint-strength 0.75; else r "$rd-$s.png" $rd $s $s; fi
done; done
