"""Small helpers for writing Icon Composer documents from centred geometry.

Coordinates are centred: (0, 0) is the canvas centre, y grows down, 1 unit = 1 pt
on the 1024 pt canvas.
"""
import json
import math
import os

C = 512.0


def n(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def P(x, y):
    return f"{n(x + C)},{n(y + C)}"


def circle(r, cx=0.0, cy=0.0):
    return (f"M{P(cx - r, cy)} a{n(r)},{n(r)} 0 1 0 {n(2 * r)},0 "
            f"a{n(r)},{n(r)} 0 1 0 {n(-2 * r)},0 Z")


def rrect(x0, y0, x1, y1, r):
    return (f"M{P(x0 + r, y0)} H{n(x1 - r + C)} A{n(r)},{n(r)} 0 0 1 {P(x1, y0 + r)} "
            f"V{n(y1 - r + C)} A{n(r)},{n(r)} 0 0 1 {P(x1 - r, y1)} H{n(x0 + r + C)} "
            f"A{n(r)},{n(r)} 0 0 1 {P(x0, y1 - r)} V{n(y0 + r + C)} "
            f"A{n(r)},{n(r)} 0 0 1 {P(x0 + r, y0)} Z")


def capsule(cx, cy, w, h):
    """A vertical capsule centred on (cx, cy)."""
    h = max(h, w)
    return rrect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, w / 2)


def bars(heights, width, gap, cy=0.0):
    """Capsules side by side, centred on x = 0."""
    count = len(heights)
    total = count * width + (count - 1) * gap
    x = -total / 2 + width / 2
    out = []
    for h in heights:
        out.append(capsule(x, cy, width, h))
        x += width + gap
    return " ".join(out)


def svg(title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">\n'
            f"  <title>{title}</title>\n  {body}\n</svg>\n")


def path(fill, d, evenodd=False):
    rule = ' fill-rule="evenodd"' if evenodd else ""
    return f'<path fill="{fill}"{rule} d="{d}"/>'


def srgb(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return f"srgb:{r:.5f},{g:.5f},{b:.5f},1.00000"


def gray(white):
    return f"extended-gray:{white:.5f},1.00000"


def gradient(top, bottom):
    return {"linear-gradient": [srgb(top), srgb(bottom)],
            "orientation": {"start": {"x": 0.5, "y": 0}, "stop": {"x": 0.5, "y": 0.7}}}


def layer(name, glass=True, dark=None, mono=None, opacity=None):
    entry = {"glass": glass, "image-name": f"{name}.svg", "name": name}
    specs = ([{"appearance": "dark", "value": {"solid": srgb(dark)}}] if dark else []) + \
            ([{"appearance": "tinted", "value": {"solid": gray(mono)}}] if mono is not None else [])
    if specs:
        entry["fill-specializations"] = specs
    if opacity is not None:
        entry["opacity"] = opacity
    return entry


def group(name, layers, shadow="layer-color", translucency=None, specular=None):
    g = {
        "layers": layers,
        "name": name,
        "shadow": {"kind": shadow, "opacity": 0.5},
        "shadow-specializations": [
            {"appearance": "dark", "value": {"kind": "neutral", "opacity": 0.5}},
            {"appearance": "tinted", "value": {"kind": "neutral", "opacity": 0.5}},
        ],
        "translucency": {"enabled": translucency is not None, "value": translucency or 0.5},
    }
    if specular is not None:
        g["specular"] = specular
    return g


def write(out, layers, groups, fill, dark_fill):
    os.makedirs(os.path.join(out, "Assets"), exist_ok=True)
    for f in os.listdir(os.path.join(out, "Assets")):
        os.remove(os.path.join(out, "Assets", f))
    for name, body in layers.items():
        with open(os.path.join(out, "Assets", f"{name}.svg"), "w") as f:
            f.write(body)
    doc = {
        "fill-specializations": [{"value": fill}, {"appearance": "dark", "value": dark_fill}],
        "groups": groups,
        "supported-platforms": {"squares": "shared"},
    }
    with open(os.path.join(out, "icon.json"), "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
