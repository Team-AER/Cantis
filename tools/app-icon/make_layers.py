#!/usr/bin/env python3
"""Writes the Cantis app icon as an Icon Composer document.

    python3 tools/app-icon/make_layers.py [Cantis/Resources/AppIcon.icon]

The icon is a record seen straight on, centred on a cobalt field. The black disc
fills the outer keyline of Apple's icon grid, two grooves sit in it, and its pink
label carries a five-bar cream waveform, the mark the app prints on its records.
Every shape is concentric with the canvas and symmetric about both axes.

Each element is a flat, opaque vector layer on the 1024 pt canvas; Icon Composer
and the system add the Liquid Glass, highlights and shadows, so none are drawn
here. The background is the document fill, so no layer paints it.

Layers are numbered back to front. Everything is a filled path, because the OS 26
icon renderer reads open stroked paths as fills.
"""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "..", "Cantis", "Resources", "AppIcon.icon")

# Brand inks, from StudioPalette in Cantis/Components/StudioArtwork.swift.
COBALT_TOP, COBALT_BOTTOM = "#3A72FF", "#1448E6"   # the field, around cobalt #1F5CFF
NIGHT_TOP, NIGHT_BOTTOM = "#1F3DAE", "#0A1858"     # dark: a deeper cobalt, still blue
PINK = "#FF5B9C"
CREAM = "#F7F0E1"
RECORD, GROOVE = "#0B0B0E", "#24262F"
DARK_RECORD, DARK_GROOVE = "#2C2F3B", "#454959"    # lifted so the disc keeps its edge at night

# Geometry in points from the canvas centre. Apple's app icon grid (Icon Composer's
# overlay) has 128 pt cells and keyline circles of radius about 410, 256 and 100.
RECORD_R = 410.0                                    # the outer keyline
GROOVES = ((338.0, 318.0), (268.0, 248.0))          # outer and inner radius of each groove
LABEL_R = 160.0
BAR_W, BAR_GAP = 30.0, 20.0
BAR_H = (84.0, 140.0, 196.0, 140.0, 84.0)           # the waveform, mirrored about the centre bar

C = 512.0


def n(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def circle(r):
    return f"M{n(C - r)},{n(C)} a{n(r)},{n(r)} 0 1 0 {n(2 * r)},0 a{n(r)},{n(r)} 0 1 0 {n(-2 * r)},0 Z"


def capsule(cx, h):
    """A vertical capsule of width BAR_W and height h, centred on (cx, 0)."""
    r = BAR_W / 2
    x0, x1, y0, y1 = C + cx - r, C + cx + r, C - h / 2, C + h / 2
    return (f"M{n(x0)},{n(y0 + r)} A{n(r)},{n(r)} 0 0 1 {n(x1)},{n(y0 + r)} V{n(y1 - r)} "
            f"A{n(r)},{n(r)} 0 0 1 {n(x0)},{n(y1 - r)} Z")


def waveform():
    step = BAR_W + BAR_GAP
    first = -(len(BAR_H) - 1) / 2 * step
    return " ".join(capsule(first + i * step, h) for i, h in enumerate(BAR_H))


def svg(title, fill, d, evenodd=False):
    rule = ' fill-rule="evenodd"' if evenodd else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">\n'
            f"  <title>{title}</title>\n  <path fill=\"{fill}\"{rule} d=\"{d}\"/>\n</svg>\n")


LAYERS = {
    "0-record": svg("Record", RECORD, circle(RECORD_R)),
    "1-grooves": svg("Grooves", GROOVE, " ".join(f"{circle(a)} {circle(b)}" for a, b in GROOVES), evenodd=True),
    "2-label": svg("Label", PINK, circle(LABEL_R)),
    "3-wave": svg("Wave", CREAM, waveform()),
}


def srgb(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return f"srgb:{r:.5f},{g:.5f},{b:.5f},1.00000"


def gray(white):
    return f"extended-gray:{white:.5f},1.00000"


def gradient(top, bottom):
    return {"linear-gradient": [srgb(top), srgb(bottom)],
            "orientation": {"start": {"x": 0.5, "y": 0}, "stop": {"x": 0.5, "y": 0.7}}}


def layer(name, glass=True, dark=None, mono=None):
    entry = {"glass": glass, "image-name": f"{name}.svg", "name": name}
    specs = ([{"appearance": "dark", "value": {"solid": srgb(dark)}}] if dark else []) + \
            ([{"appearance": "tinted", "value": {"solid": gray(mono)}}] if mono is not None else [])
    if specs:
        entry["fill-specializations"] = specs
    return entry


def group(name, layers, shadow="layer-color"):
    return {
        "layers": layers,
        "name": name,
        # Chromatic shadows suit colour on the cobalt field; dark and mono keep neutral ones.
        "shadow": {"kind": shadow, "opacity": 0.5},
        "shadow-specializations": [
            {"appearance": "dark", "value": {"kind": "neutral", "opacity": 0.5}},
            {"appearance": "tinted", "value": {"kind": "neutral", "opacity": 0.5}},
        ],
        "translucency": {"enabled": False, "value": 0.5},
    }


# Mono (clear and tinted) tones: the waveform is white, the label next, and the
# record is lifted well off black so the disc separates from the glass field; the
# grooves sit between the record and the label.
MONO_WAVE, MONO_LABEL, MONO_GROOVE, MONO_RECORD = 1.0, 0.7, 0.5, 0.32

DOCUMENT = {
    "fill-specializations": [
        {"value": gradient(COBALT_TOP, COBALT_BOTTOM)},
        {"appearance": "dark", "value": gradient(NIGHT_TOP, NIGHT_BOTTOM)},
    ],
    # Groups and layers run front to back.
    "groups": [
        group("Wave", [layer("3-wave", mono=MONO_WAVE)]),
        group("Label", [layer("2-label", mono=MONO_LABEL)]),
        group("Record", [
            layer("1-grooves", glass=False, dark=DARK_GROOVE, mono=MONO_GROOVE),
            layer("0-record", dark=DARK_RECORD, mono=MONO_RECORD),
        ], shadow="neutral"),
    ],
    "supported-platforms": {"squares": "shared"},
}

os.makedirs(os.path.join(OUT, "Assets"), exist_ok=True)
for stale in os.listdir(os.path.join(OUT, "Assets")):
    if stale.endswith(".svg") and stale[:-4] not in LAYERS:
        os.remove(os.path.join(OUT, "Assets", stale))
for name, body in LAYERS.items():
    with open(os.path.join(OUT, "Assets", f"{name}.svg"), "w") as f:
        f.write(body)
with open(os.path.join(OUT, "icon.json"), "w") as f:
    json.dump(DOCUMENT, f, indent=2, sort_keys=True)
    f.write("\n")
print(os.path.normpath(OUT))
