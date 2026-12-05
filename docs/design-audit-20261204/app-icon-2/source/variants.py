#!/usr/bin/env python3
"""Writes AI-generation variants of concept 1, Pressed, as Icon Composer documents.

    python3 variants.py OUTDIR

All share Pressed's base: a black record filling the outer keyline (r 410) on
a cobalt field, a pink label and cream marks. Every layer is centred on the
canvas; each variant is mirror-symmetric about the vertical axis, rotationally
symmetric (180 degrees), or both.
"""
import math
import os
import sys

from spark import spark_points
from iconkit import P, bars, capsule, circle, gradient, group, layer, n, path, svg, write

OUT = sys.argv[1]

COBALT, INK, PINK = "#1F5CFF", "#6B95FF", "#FF5B9C"
CREAM = "#F7F0E1"
RECORD, GROOVE = "#0B0B0E", "#24262F"
COBALT_FIELD = gradient("#3A72FF", "#1448E6")
COBALT_NIGHT = gradient("#16286A", "#070C24")
DARK_RECORD, DARK_GROOVE = "#2C2F3B", "#454959"


def ring(r_out, r_in):
    return f"{circle(r_out)} {circle(r_in)}"


def poly(points):
    return "M" + " L".join(P(x, y) for x, y in points) + " Z"


def spark(tip, sy=1.0, cx=0.0, cy=0.0, fillet=0.10):
    """An original four-point spark (see spark.py): concave arc sides, round tips."""
    return poly(spark_points(tip, 1.08, fillet, sy, cx, cy))


def stroke_outline(centre, width):
    """Outlines a polyline as a filled shape with round caps (the OS icon
    renderer reads open stroked paths as fills)."""
    hw = width / 2
    left, right = [], []
    for i, (x, y) in enumerate(centre):
        (ax, ay), (bx, by) = centre[max(i - 1, 0)], centre[min(i + 1, len(centre) - 1)]
        length = math.hypot(bx - ax, by - ay)
        tx, ty = (bx - ax) / length, (by - ay) / length
        left.append((x - ty * hw, y + tx * hw))
        right.append((x + ty * hw, y - tx * hw))

    def tangent(i):
        (ax, ay), (bx, by) = centre[max(i - 1, 0)], centre[min(i + 1, len(centre) - 1)]
        length = math.hypot(bx - ax, by - ay)
        return (bx - ax) / length, (by - ay) / length

    end_cap, start_cap = [], []
    (ex, ey), (tx, ty) = centre[-1], tangent(len(centre) - 1)
    for j in range(1, 24):                       # sweep from left edge, round the end, to right edge
        a = math.atan2(tx, -ty) - math.pi * j / 24
        end_cap.append((ex + hw * math.cos(a), ey + hw * math.sin(a)))
    (sx, sy), (tx, ty) = centre[0], tangent(0)
    for j in range(1, 24):
        a = math.atan2(-tx, ty) - math.pi * j / 24
        start_cap.append((sx + hw * math.cos(a), sy + hw * math.sin(a)))
    return poly(left + end_cap + right[::-1] + start_cap)


def arc_dash(r, a0, a1, width, steps=40):
    pts = [(r * math.cos(a0 + (a1 - a0) * i / steps), r * math.sin(a0 + (a1 - a0) * i / steps)) for i in range(steps + 1)]
    return stroke_outline(pts, width)


def around(count, start=-math.pi / 2):
    return [start + 2 * math.pi * k / count for k in range(count)]


RECORD_LAYER = svg("Record", path(RECORD, circle(410)))
GROOVES = svg("Grooves", path(GROOVE, f"{ring(338, 318)} {ring(268, 248)}", True))
LABEL = svg("Label", path(PINK, circle(160)))
WAVE = bars([84, 140, 196, 140, 84], 30, 20)


def record_group(layers):
    return group("Record", layers + [layer("0-record", dark=DARK_RECORD, mono=0.12)], shadow="neutral")


variants = {}

# 1a. Spark wave: the waveform's centre bar becomes a chunky cream spark, so
# the label reads as "sound, created".
variants["1a-spark-wave"] = dict(
    layers={
        "0-record": RECORD_LAYER,
        "1-grooves": svg("Grooves", path(GROOVE, f"{ring(352, 332)} {ring(290, 270)}", True)),
        "2-label": svg("Label", path(PINK, circle(196))),
        "3-wave": svg("Wave", path(CREAM, " ".join([
            capsule(-153, 0, 26, 72), capsule(-113, 0, 26, 128),
            capsule(113, 0, 26, 128), capsule(153, 0, 26, 72),
            spark(84, 1.6)]))),
    },
    groups=[
        group("Wave", [layer("3-wave", mono=1.0)]),
        group("Label", [layer("2-label", mono=0.7)]),
        record_group([layer("1-grooves", glass=False, dark=DARK_GROOVE, mono=0.28)]),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

# 1b. Forming: the grooves are being generated from the label out. The inner
# groove is solid, the next is breaking into dashes, the outer ones are still
# dots. Dots and dashes sit on angles mirrored about the vertical axis.
dash_angles = around(16)
dash_half = math.pi / 16 * 0.62
forming = " ".join(
    [f"{ring(242, 222)}"]
    + [arc_dash(290, a - dash_half, a + dash_half, 20) for a in dash_angles]
    + [circle(11, 344 * math.cos(a), 344 * math.sin(a)) for a in around(28)]
    + [circle(7, 390 * math.cos(a), 390 * math.sin(a)) for a in around(36)])
variants["1b-forming"] = dict(
    layers={
        "0-record": RECORD_LAYER,
        "1-grooves": svg("Forming grooves", path(INK, forming, True)),
        "2-label": svg("Label", path(PINK, circle(160))),
        "3-wave": svg("Wave", path(CREAM, WAVE)),
    },
    groups=[
        group("Wave", [layer("3-wave", mono=1.0)]),
        group("Label", [layer("2-label", mono=0.7)]),
        record_group([layer("1-grooves", glass=False, dark=INK, mono=0.5)]),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

# 1c. Writing: two pink groove spirals are written out from the label, each
# ending in a cream spark at the stylus point. 180-degree rotational symmetry.
def spiral(theta_end, r0=196, r1=356, turns=1.0, steps=600):
    theta0 = theta_end - turns * 2 * math.pi
    return [((r0 + (r1 - r0) * t) * math.cos(theta0 + (theta_end - theta0) * t),
             (r0 + (r1 - r0) * t) * math.sin(theta0 + (theta_end - theta0) * t)) for t in (i / steps for i in range(steps + 1))]


tip = 356
variants["1c-writing"] = dict(
    layers={
        "0-record": RECORD_LAYER,
        "1-spiral": svg("Written groove", path(PINK, f"{stroke_outline(spiral(-math.pi / 2), 22)} {stroke_outline(spiral(math.pi / 2), 22)}")),
        "2-label": svg("Label", path(PINK, circle(160))),
        "3-wave": svg("Wave", path(CREAM, WAVE)),
        "4-sparks": svg("Sparks", path(CREAM, f"{spark(52, 1.25, 0, -tip, 0.12)} {spark(52, 1.25, 0, tip, 0.12)}")),
    },
    groups=[
        group("Wave", [layer("4-sparks", mono=1.0), layer("3-wave", mono=1.0)]),
        group("Label", [layer("2-label", mono=0.7)]),
        record_group([layer("1-spiral", dark=PINK, mono=0.6)]),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

# 1d. Spark label: the record's label is itself a pink four-point spark, with
# the cream waveform at its heart. Big enough to read at 16 px.
variants["1d-spark-label"] = dict(
    layers={
        "0-record": RECORD_LAYER,
        "1-grooves": svg("Groove", path(GROOVE, ring(352, 332), True)),
        "2-label": svg("Spark label", path(PINK, spark(256, 1.16))),
        "3-wave": svg("Wave", path(CREAM, bars([60, 108, 60], 26, 18))),
    },
    groups=[
        group("Wave", [layer("3-wave", mono=1.0)]),
        group("Label", [layer("2-label", mono=0.75)]),
        record_group([layer("1-grooves", glass=False, dark=DARK_GROOVE, mono=0.28)]),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

for name, c in variants.items():
    write(os.path.join(OUT, f"{name}.icon"), c["layers"], c["groups"], c["fill"], c["dark"])
    print(name)
