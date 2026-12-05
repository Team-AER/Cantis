"""Builds the concept comparison sheets.  python sheets.py OUTDIR"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


CONCEPTS = [
    ("1-pressed", "Pressed", "A record seen straight on, filling the outer keyline, its pink label pressed with a mirror-symmetric five-bar waveform."),
    ("2-release", "Release", "A record rising out of the top of a centred cobalt sleeve, a waveform printed on the sleeve; mirror-symmetric."),
    ("3-equaliser", "Equaliser", "Five bold capsules in a centred cobalt disc on paper; the tallest centre bar is pink."),
    ("4-ripple", "Ripple", "Grooves as three translucent cream rings around one bold pink label; fully concentric."),
    ("5-sound-disc", "Sound disc", "A record drawn as a waveform: nine capsules whose ends trace the outer keyline circle, a pink label over them."),
    ("6-die-cut", "Die-cut", "A cobalt sleeve with a round die-cut window; the record and pink label show through. Every layer concentric."),
]
VARIANTS = [
    ("1-pressed", "Pressed", "The base the owner liked: a record seen straight on, its pink label pressed with a symmetric waveform."),
    ("1a-spark-wave", "Spark wave", "The waveform's centre bar becomes a chunky cream four-point spark: sound, created."),
    ("1b-forming", "Forming", "The grooves are being generated from the label out: solid, then dashes, then dots at the rim."),
    ("1c-writing", "Writing", "Two pink grooves spiral out of the label as they are written, a cream spark at each stylus point."),
    ("1d-spark-label", "Spark label", "The record's label is itself a pink four-point spark, the cream waveform at its heart."),
]
SET = sys.argv[2] if len(sys.argv) > 2 else "concepts"
SYSTEM = ["Music", "Podcasts", "Photos", "Calendar", "Notes", "Weather", "Maps", "Clock"]
BG = (236, 236, 240)
INKC = (28, 28, 34)
SUB = (92, 94, 104)


def icon(name, rendition, size):
    path = f"renders/{name}/{rendition}-{size if size in (16, 32, 64) else 1024}.png"
    im = Image.open(path).convert("RGBA")
    if im.width != size:
        im = im.resize((size, size), Image.LANCZOS)
    return im


def system_icon(app, size):
    im = Image.open(f"sys/{app}.png").convert("RGBA")
    a = np.asarray(im)[:, :, 3]
    ys, xs = np.nonzero(a > 40)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return im.resize((size, size), Image.LANCZOS)


def wallpaper(w, h, dark=False):
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    if dark:
        top, bottom = np.array([28, 30, 52]), np.array([8, 9, 16])
    else:
        top, bottom = np.array([255, 196, 150]), np.array([96, 128, 214])
    t = np.clip(0.75 * y + 0.25 * x, 0, 1)[..., None]
    img = (top * (1 - t) + bottom * t).astype(np.uint8)
    return Image.fromarray(img, "RGB")


def home_row(name, title, icon_size=150, dark=False, apps=("Music", "Podcasts", "Photos", "Calendar")):
    """A fake home-screen row: four system icons with the concept in the middle."""
    gap = int(icon_size * 0.42)
    items = [(a, "sys") for a in apps[:2]] + [(name, "me")] + [(a, "sys") for a in apps[2:]]
    w = len(items) * icon_size + (len(items) + 1) * gap
    h = icon_size + int(icon_size * 0.62)
    img = wallpaper(w, h, dark).convert("RGBA")
    d = ImageDraw.Draw(img)
    f = font(max(12, icon_size // 7))
    x = gap
    for item, kind in items:
        im = icon(item, "Dark" if dark else "Default", icon_size) if kind == "me" else system_icon(item, icon_size)
        img.alpha_composite(im, (x, int(icon_size * 0.18)))
        label = title if kind == "me" else item
        tw = d.textlength(label, font=f)
        d.text((x + (icon_size - tw) / 2, int(icon_size * 1.24)), label, font=f, fill=(255, 255, 255))
        x += icon_size + gap
    return img


def small_strip(name, dark=False):
    """64, 32 and 16 px renders at 1:1 for each appearance, on light or dark."""
    rends = ["Default", "Dark", "ClearLight", "TintedDark"]
    cell = 92
    img = Image.new("RGBA", (cell * len(rends), 110), (250, 250, 252) if not dark else (22, 22, 26))
    d = ImageDraw.Draw(img)
    for i, r in enumerate(rends):
        x = i * cell + 8
        img.alpha_composite(icon(name, r, 64), (x, 8))
        img.alpha_composite(icon(name, r, 32), (x + 2, 76))
        img.alpha_composite(icon(name, r, 16), (x + 44, 84))
    return img


def concept_sheet(idx, name, title, idea):
    W, H = 1800, 1180
    sheet = Image.new("RGBA", (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((48, 34), f"Concept {idx} — {title}", font=font(44, True), fill=INKC)
    d.text((48, 92), idea, font=font(24), fill=SUB)
    big = 600
    for i, (r, lab) in enumerate([("Default", "Default, 1024"), ("Dark", "Dark, 1024")]):
        x = 48 + i * (big + 36)
        sheet.alpha_composite(icon(name, r, big), (x, 150))
        d.text((x, 150 + big + 10), lab, font=font(22), fill=SUB)
    # Right column: clear and tinted, then small sizes.
    cx = 48 + 2 * (big + 36)
    mid = 214
    for i, (r, lab) in enumerate([("ClearLight", "Clear light"), ("ClearDark", "Clear dark"),
                                  ("TintedLight", "Tinted light"), ("TintedDark", "Tinted dark")]):
        x = cx + (i % 2) * (mid + 24)
        y = 150 + (i // 2) * (mid + 40)
        sheet.alpha_composite(icon(name, r, mid), (x, y))
        d.text((x, y + mid + 6), lab, font=font(20), fill=SUB)
    y0 = 150 + 2 * (mid + 40) + 6
    d.text((cx, y0), "64 / 32 / 16 px, actual pixels: default, dark, clear, tinted", font=font(18), fill=SUB)
    sheet.alpha_composite(small_strip(name), (cx, y0 + 28))
    sheet.alpha_composite(small_strip(name, True), (cx, y0 + 28 + 112))
    # Home-screen rows, light and dark wallpaper.
    row = home_row(name, "Cantis", 110)
    rowd = home_row(name, "Cantis", 110, dark=True, apps=("Weather", "Maps", "Notes", "Clock"))
    y = y0 + 28 + 2 * 112 + 22
    d.text((48, y - 4), "Home screen", font=font(22), fill=SUB)
    sheet.alpha_composite(row, (48, y + 26))
    sheet.alpha_composite(rowd, (48 + row.width + 30, y + 26))
    return sheet.convert("RGB")


LIST = VARIANTS if SET == "variants" else CONCEPTS
for i, (name, title, idea) in enumerate(LIST, 1):
    if SET == "variants" and name == "1-pressed":
        continue
    concept_sheet(name.split("-")[0] if SET == "variants" else i, name, title, idea).save(os.path.join(OUT, f"concept-{name}.jpg"), quality=86, optimize=True)

# All concepts side by side.
CONCEPTS = LIST
col, big, pad = (280, 252, 22) if SET != "variants" else (330, 300, 26)
W = pad + len(CONCEPTS) * col
H = 880 if SET != "variants" else 990
sheet = Image.new("RGBA", (W, H), BG)
d = ImageDraw.Draw(sheet)
d.text((pad, 20), ("Cantis app icon: concept 1 and its AI-generation variants" if SET == "variants" else "Cantis app icon concepts") + " — default, dark, clear light, tinted dark; then 64/32/16 px", font=font(26, True), fill=INKC)
for i, (name, title, _) in enumerate(CONCEPTS):
    x = pad + i * col
    d.text((x, 70), f"{name.split('-')[0] if SET == 'variants' else i + 1}. {title}", font=font(24, True), fill=INKC)
    sheet.alpha_composite(icon(name, "Default", big), (x, 108))
    sheet.alpha_composite(icon(name, "Dark", big), (x, 108 + big + 14))
    half = (big - 12) // 2
    sheet.alpha_composite(icon(name, "ClearLight", half), (x, 108 + 2 * (big + 14)))
    sheet.alpha_composite(icon(name, "TintedDark", half), (x + half + 12, 108 + 2 * (big + 14)))
    y = 108 + 2 * (big + 14) + half + 16
    sheet.alpha_composite(icon(name, "Default", 64), (x, y))
    sheet.alpha_composite(icon(name, "Default", 32), (x + 76, y + 16))
    sheet.alpha_composite(icon(name, "Default", 16), (x + 120, y + 24))
    sheet.alpha_composite(icon(name, "Dark", 32), (x + 150, y + 16))
    sheet.alpha_composite(icon(name, "Dark", 16), (x + 194, y + 24))
sheet.convert("RGB").save(os.path.join(OUT, "concepts.jpg"), quality=86, optimize=True)
print("done")
