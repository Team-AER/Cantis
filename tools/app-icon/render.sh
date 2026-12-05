#!/usr/bin/env bash
# Renders the flattened copies of Cantis/Resources/AppIcon.icon with Icon Composer's
# ictool: the macOS AppIcon.icns that the SwiftPM app bundle uses, and the README image.
# Xcode builds compile AppIcon.icon itself and do not read either file.
#
#   tools/app-icon/render.sh            # after editing the icon or make_layers.py
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
icon="Cantis/Resources/AppIcon.icon"
ictool="$(xcode-select -p)/../Applications/Icon Composer.app/Contents/Executables/ictool"
if [[ ! -x "$ictool" ]]; then
    echo "Icon Composer's ictool is missing at $ictool. Install Xcode 26 or later." >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

render() { # platform rendition pixels output
    "$ictool" "$icon" --export-image --output-file "$4" --platform "$1" --rendition "$2" \
        --width "$3" --height "$3" --scale 1 >/dev/null
    [[ -s "$4" ]] || { echo "ictool did not render $4" >&2; exit 1; }
}

# README and docs: the default iOS appearance at full size.
render iOS Default 1024 docs/AppIconSource.png

# macOS draws a legacy .icns as is, so lay each size out like the system template:
# the rounded square fills 824 of 1024 points, centred, over a soft drop shadow.
# Like actool's own .icns, it has no 32-point entries: Finder then draws 32 px from
# 16@2x, while a 32x32 entry got the grey legacy tile at that size on macOS 27.
iconset="$work/AppIcon.iconset"
mkdir -p "$iconset"
for spec in 16:16x16 32:16x16@2x 128:128x128 256:128x128@2x \
            256:256x256 512:256x256@2x 512:512x512 1024:512x512@2x; do
    pixels="${spec%%:*}"
    shape=$(( (pixels * 824 + 512) / 1024 ))
    render macOS Default "$shape" "$work/shape-$pixels-$shape.png"
    swift - "$work/shape-$pixels-$shape.png" "$pixels" "$iconset/icon_${spec#*:}.png" <<'SWIFT'
import AppKit
let arguments = CommandLine.arguments
let shape = NSImage(contentsOfFile: arguments[1])!
let pixels = Int(arguments[2])!
let side = CGFloat(pixels)
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                           samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                           bytesPerRow: 0, bitsPerPixel: 0)!
rep.size = NSSize(width: side, height: side)
NSGraphicsContext.saveGraphicsState()
let context = NSGraphicsContext(bitmapImageRep: rep)!
NSGraphicsContext.current = context
context.imageInterpolation = .high
let shadow = NSShadow()
shadow.shadowColor = NSColor.black.withAlphaComponent(0.3)
shadow.shadowOffset = NSSize(width: 0, height: -side * 0.01)
shadow.shadowBlurRadius = side * 0.025
shadow.set()
let inset = (side - CGFloat(shape.representations[0].pixelsWide)) / 2
shape.draw(in: NSRect(x: inset, y: inset, width: side - 2 * inset, height: side - 2 * inset))
NSGraphicsContext.restoreGraphicsState()
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: arguments[3]))
SWIFT
done
iconutil --convert icns "$iconset" --output Cantis/Resources/AppIcon.icns
echo "Rendered docs/AppIconSource.png and Cantis/Resources/AppIcon.icns from $icon"
