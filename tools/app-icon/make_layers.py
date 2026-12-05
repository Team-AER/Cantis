#!/usr/bin/env python3
"""Writes the Cantis app icon as an Icon Composer document.

    python3 tools/app-icon/make_layers.py [Cantis/Resources/AppIcon.icon]

The icon is a cobalt record sleeve on a paper field. A black record slides out of
the sleeve's open edge, up and to the right, and its pink label shows whole in the
thumb notch. A cream wave starts inside the sleeve and runs one and a half cycles
into the notch, where it meets the label. Each element is a flat, opaque vector
layer on the 1024 pt canvas; Icon Composer and the system add the Liquid Glass,
highlights and shadows, so none are drawn here. The background is the document
fill, so no layer paints it.

Layers are numbered back to front. Strokes are outlined to filled paths because
the OS 26 icon renderer reads open stroked paths as fills.
"""
import json
import math
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "..", "Cantis", "Resources", "AppIcon.icon")

# Brand inks, from StudioPalette in Cantis/Components/StudioArtwork.swift.
COBALT, PINK = "#1F5CFF", "#FF5B9C"
CREAM = "#F4ECDC"                     # the wave
RECORD, GROOVE = "#0B0B0E", "#2A2B33"
PAPER_TOP, PAPER_BOTTOM = "#F7F2E8", "#E7DFCF"
NIGHT_TOP, NIGHT_BOTTOM = "#1D2236", "#0A0B12"
DARK_RECORD, DARK_GROOVE = "#3A3D4C", "#5C6176"   # lifted so the disc keeps its edge on the night field

# Geometry on the 1024 pt canvas. Apple's app icon grid (Icon Composer's overlay) has
# 128 pt cells and keyline circles of radius 411, 256 and 100 around the centre.
S = 568.0          # sleeve side
SR = 50.0          # sleeve corner radius
RR = 272.0         # record radius, a little under half the sleeve like a real LP
NOFF = 193.0       # record centre below the sleeve top, so the record peeks up and right
LR, HR = 84.0, 12.0          # label and spindle hole radii
NR = LR + 20.0               # thumb notch, concentric with the label with an even 20 pt gap
GR, GW = 196.0, 22.0         # groove band radius and width
WW = 66.0                    # wave weight: 1 px at 16 px, the smallest Mac size
# The wave: 1.5 even cycles from a rounded start inside the sleeve, crest to crest
# level with the label. Its baseline rises RISE pt along the sleeve-to-record diagonal.
CYCLES, AMPLITUDE, RISE = 1.5, 46.0, 36.0
START = 0.06                 # gap between the sleeve's left edge and the wave, in sleeves

W, H = S + RR, S + RR - NOFF            # the pair's bounding box, centred on the canvas,
SX0 = (1024 - W) / 2                    # then raised 6 pt to sit on the optical centre
SY0 = (1024 - H) / 2 + (RR - NOFF) - 6
SX1, SY1 = SX0 + S, SY0 + S
CX, CY = SX1, SY0 + NOFF                # record, label and notch centre


def n(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def svg(title, path):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">\n'
            f"  <title>{title}</title>\n  {path}\n</svg>\n")


def circle(x, y, r):
    return f"M{n(x - r)},{n(y)} a{n(r)},{n(r)} 0 1 0 {n(2 * r)},0 a{n(r)},{n(r)} 0 1 0 {n(-2 * r)},0 Z"


def sleeve():
    a, b = CY - NR, CY + NR
    return (f"M{n(SX0 + SR)},{n(SY0)} H{n(SX1 - SR)} A{n(SR)},{n(SR)} 0 0 1 {n(SX1)},{n(SY0 + SR)} "
            f"V{n(a)} A{n(NR)},{n(NR)} 0 0 0 {n(SX1)},{n(b)} V{n(SY1 - SR)} "
            f"A{n(SR)},{n(SR)} 0 0 1 {n(SX1 - SR)},{n(SY1)} H{n(SX0 + SR)} "
            f"A{n(SR)},{n(SR)} 0 0 1 {n(SX0)},{n(SY1 - SR)} V{n(SY0 + SR)} "
            f"A{n(SR)},{n(SR)} 0 0 1 {n(SX0 + SR)},{n(SY0)} Z")


def wave():
    hw = WW / 2
    x0, x1 = SX0 + START * S + hw, CX - NR      # start cap centre; the notch edge
    phase0 = -math.pi / 2 - 2 * math.pi * CYCLES  # ends on a crest, so it meets the label level
    end_y = CY + AMPLITUDE

    def y(t):
        ease = t * t * (3 - 2 * t)
        return end_y + RISE * (1 - ease) + AMPLITUDE * math.sin(phase0 + 2 * math.pi * CYCLES * t)

    steps = 1200
    centre = [(x0 + (x1 - x0) * i / steps, y(i / steps)) for i in range(steps + 1)]
    centre += [(x1 + 2.0 * k, CY) for k in range(1, 80)]   # runs on level into the notch

    def tangent(i):
        (ax, ay), (bx, by) = centre[max(i - 1, 0)], centre[min(i + 1, len(centre) - 1)]
        length = math.hypot(bx - ax, by - ay)
        return (bx - ax) / length, (by - ay) / length

    def edge(side):
        samples = []
        for i, (x, yy) in enumerate(centre):
            tx, ty = tangent(i)
            samples.append(((x + side * ty * hw, yy - side * tx * hw), (tx, ty)))
        for i, (q, _) in enumerate(samples):           # stop where the edge meets the notch
            if math.hypot(q[0] - CX, q[1] - CY) <= NR:
                (q0, t0), (q1, _) = samples[i - 1], samples[i]
                lo, hi = 0.0, 1.0
                for _ in range(40):
                    mid = (lo + hi) / 2
                    m = (q0[0] + (q1[0] - q0[0]) * mid, q0[1] + (q1[1] - q0[1]) * mid)
                    lo, hi = (mid, hi) if math.hypot(m[0] - CX, m[1] - CY) > NR else (lo, mid)
                end = (q0[0] + (q1[0] - q0[0]) * lo, q0[1] + (q1[1] - q0[1]) * lo)
                return samples[:i - 1:24] + [(end, t0)]
        raise SystemExit("The wave never reaches the notch.")

    def curves(seq):
        out = []
        for (p0, t0), (p1, t1) in zip(seq, seq[1:]):
            h = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 3
            out.append(f"C{n(p0[0] + t0[0] * h)},{n(p0[1] + t0[1] * h)} "
                       f"{n(p1[0] - t1[0] * h)},{n(p1[1] - t1[1] * h)} {n(p1[0])},{n(p1[1])}")
        return out

    top, bottom = edge(+1), edge(-1)
    back = [(q, (-t[0], -t[1])) for q, t in reversed(bottom)]
    end, start = bottom[-1][0], top[0][0]
    return (f"M{n(start[0])},{n(start[1])} " + " ".join(curves(top))
            + f" A{n(NR)},{n(NR)} 0 0 0 {n(end[0])},{n(end[1])} " + " ".join(curves(back))
            + f" A{n(hw)},{n(hw)} 0 0 1 {n(start[0])},{n(start[1])} Z")


LAYERS = {
    "0-record": svg("Record", f'<path fill="{RECORD}" d="{circle(CX, CY, RR)}"/>'),
    "1-grooves": svg("Grooves", f'<path fill="{GROOVE}" fill-rule="evenodd" '
                                f'd="{circle(CX, CY, GR + GW / 2)} {circle(CX, CY, GR - GW / 2)}"/>'),
    "2-label": svg("Label", f'<path fill="{PINK}" fill-rule="evenodd" d="{circle(CX, CY, LR)} {circle(CX, CY, HR)}"/>'),
    "3-sleeve": svg("Sleeve", f'<path fill="{COBALT}" d="{sleeve()}"/>'),
    "4-wave": svg("Wave", f'<path fill="{CREAM}" d="{wave()}"/>'),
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


def group(name, layers):
    return {
        "layers": layers,
        "name": name,
        # Chromatic shadows suit colour on the light paper; dark and mono keep neutral ones.
        "shadow": {"kind": "layer-color", "opacity": 0.5},
        "shadow-specializations": [
            {"appearance": "dark", "value": {"kind": "neutral", "opacity": 0.5}},
            {"appearance": "tinted", "value": {"kind": "neutral", "opacity": 0.5}},
        ],
        "translucency": {"enabled": False, "value": 0.5},
    }


DOCUMENT = {
    "fill-specializations": [
        {"value": gradient(PAPER_TOP, PAPER_BOTTOM)},
        {"appearance": "dark", "value": gradient(NIGHT_TOP, NIGHT_BOTTOM)},
    ],
    # Groups and layers run front to back. Mono annotations keep the wave and label
    # brightest so clear and tinted icons still read as wave, sleeve and record.
    "groups": [
        group("Wave", [layer("4-wave", dark=CREAM, mono=1.0)]),
        group("Sleeve", [layer("3-sleeve", mono=0.42)]),
        group("Record", [
            layer("2-label", mono=0.92),
            layer("1-grooves", glass=False, dark=DARK_GROOVE, mono=0.24),
            layer("0-record", dark=DARK_RECORD, mono=0.12),
        ]),
    ],
    "supported-platforms": {"squares": "shared"},
}

os.makedirs(os.path.join(OUT, "Assets"), exist_ok=True)
for name, body in LAYERS.items():
    with open(os.path.join(OUT, "Assets", f"{name}.svg"), "w") as f:
        f.write(body)
with open(os.path.join(OUT, "icon.json"), "w") as f:
    json.dump(DOCUMENT, f, indent=2, sort_keys=True)
    f.write("\n")
print(os.path.normpath(OUT))
