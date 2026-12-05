#!/usr/bin/env python3
"""Writes the candidate Cantis app icons as Icon Composer documents.

    python3 concepts.py OUTDIR

Every concept is centred on the canvas and symmetric about the vertical axis
(the concentric ones are rotationally symmetric too). Keylines from Icon
Composer's appicongrid.square: circles of radius ~410, 256 and 100.
"""
import math
import os
import sys

from iconkit import (bars, capsule, circle, gradient, group, layer, path, rrect,
                     svg, write)

OUT = sys.argv[1]

COBALT, INK, PINK = "#1F5CFF", "#6B95FF", "#FF5B9C"
CREAM = "#F7F0E1"
RECORD, GROOVE = "#0B0B0E", "#24262F"
PAPER = gradient("#F7F2E8", "#E7DFCF")
NIGHT = gradient("#1D2236", "#0A0B12")
COBALT_FIELD = gradient("#3A72FF", "#1448E6")
COBALT_NIGHT = gradient("#16286A", "#070C24")
STUDIO = gradient("#22242E", "#0B0B0E")
DARK_RECORD, DARK_GROOVE = "#2C2F3B", "#454959"


def ring(r_out, r_in):
    return f"{circle(r_out)} {circle(r_in)}"


concepts = {}

# 1. Pressed: a record seen straight on, filling the outer keyline. Its pink
# label carries a symmetric five-bar waveform, the Cantis label mark.
concepts["1-pressed"] = dict(
    layers={
        "0-record": svg("Record", path(RECORD, circle(410))),
        "1-grooves": svg("Grooves", path(GROOVE, f"{ring(338, 318)} {ring(268, 248)}", True)),
        "2-label": svg("Label", path(PINK, circle(160))),
        "3-wave": svg("Wave", path(CREAM, bars([84, 140, 196, 140, 84], 30, 20))),
    },
    groups=[
        group("Wave", [layer("3-wave", mono=1.0)]),
        group("Label", [layer("2-label", mono=0.7)]),
        group("Record", [layer("1-grooves", glass=False, dark=DARK_GROOVE, mono=0.28),
                         layer("0-record", dark=DARK_RECORD, mono=0.12)], shadow="neutral"),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

# 2. Release: a record rising out of the top of a centred sleeve, half out.
# Sleeve and record share the vertical axis; the pair's box is centred.
SL, SR_ = 520.0, 56.0
RR, RISE = 236.0, 124.0       # record radius; record centre above the sleeve's top edge
top = -(RR + RISE + SL) / 2   # pair box: record top .. sleeve bottom, centred
rec_cy = top + RR
sleeve_y0, sleeve_y1 = rec_cy + RISE, rec_cy + RISE + SL
face_cy = (sleeve_y0 + sleeve_y1) / 2
concepts["2-release"] = dict(
    layers={
        "0-record": svg("Record", path(RECORD, circle(RR, 0, rec_cy))),
        "1-label": svg("Label", path(PINK, f"{circle(88, 0, rec_cy)} {circle(14, 0, rec_cy)}", True)),
        "2-sleeve": svg("Sleeve", path(COBALT, rrect(-SL / 2, sleeve_y0, SL / 2, sleeve_y1, SR_))),
        "3-wave": svg("Wave", path(CREAM, bars([92, 160, 236, 160, 92], 40, 28, face_cy))),
    },
    groups=[
        group("Wave", [layer("3-wave", mono=1.0)]),
        group("Sleeve", [layer("2-sleeve", mono=0.45)]),
        group("Record", [layer("1-label", mono=0.85),
                         layer("0-record", dark=DARK_RECORD, mono=0.14)]),
    ],
    fill=PAPER, dark=NIGHT)

# 3. Equaliser: five bold capsules in a centred cobalt disc on paper; the
# tallest, centre bar is pink.
EQ_W, EQ_G = 70.0, 38.0
eq_h = [236, 400, 540, 400, 236]
side = [h for i, h in enumerate(eq_h) if i != 2]
concepts["3-equaliser"] = dict(
    layers={
        "0-disc": svg("Disc", path(COBALT, circle(410))),
        "1-bars": svg("Bars", path(CREAM, " ".join(
            capsule(x, 0, EQ_W, h) for x, h in zip([-2 * (EQ_W + EQ_G), -(EQ_W + EQ_G), EQ_W + EQ_G, 2 * (EQ_W + EQ_G)], side)))),
        "2-centre": svg("Centre bar", path(PINK, capsule(0, 0, EQ_W, eq_h[2]))),
    },
    groups=[
        group("Bars", [layer("2-centre", mono=1.0), layer("1-bars", mono=0.85)]),
        group("Disc", [layer("0-disc", mono=0.35)]),
    ],
    fill=PAPER, dark=NIGHT)

# 4. Ripple: grooves as three cream rings on the keylines' rhythm, with one
# bold pink label at the centre. Rings stack as translucent glass.
concepts["4-ripple"] = dict(
    layers={
        "0-outer": svg("Outer groove", path(CREAM, ring(410, 362), True)),
        "1-middle": svg("Middle groove", path(CREAM, ring(304, 256), True)),
        "2-inner": svg("Inner groove", path(CREAM, ring(198, 150), True)),
        "3-label": svg("Label", path(PINK, circle(100))),
    },
    groups=[
        group("Label", [layer("3-label", mono=1.0)]),
        group("Inner", [layer("2-inner", mono=0.85, opacity=0.9)]),
        group("Middle", [layer("1-middle", mono=0.7, opacity=0.65)]),
        group("Outer", [layer("0-outer", mono=0.55, opacity=0.4)]),
    ],
    fill=COBALT_FIELD, dark=COBALT_NIGHT)

# 5. Sound disc: a record drawn as a waveform. Nine capsules whose tops trace
# the outer keyline circle, cobalt on paper (ink at night), with a pink label over them.
WD_W, WD_G, WD_R = 62.0, 30.0, 392.0
xs = [(i - 4) * (WD_W + WD_G) for i in range(9)]


def env(x):
    return 2 * math.sqrt(WD_R ** 2 - x ** 2)   # bar centre lines end on the circle


concepts["5-sound-disc"] = dict(
    layers={
        "0-bars": svg("Bars", path(COBALT, " ".join(capsule(x, 0, WD_W, env(x)) for x in xs))),
        "1-label": svg("Label", path(PINK, f"{circle(128)} {circle(20)}", True)),
    },
    groups=[
        group("Label", [layer("1-label", mono=1.0)]),
        group("Bars", [layer("0-bars", dark=INK, mono=0.6)]),
    ],
    fill=PAPER, dark=STUDIO)

# 6. Die-cut: a cobalt sleeve with a round window; the record and its pink
# label show through. Every layer is concentric with the canvas.
DC = 640.0
concepts["6-die-cut"] = dict(
    layers={
        "0-record": svg("Record", path(RECORD, circle(268))),
        "1-label": svg("Label", path(PINK, f"{circle(112)} {circle(16)}", True)),
        "2-sleeve": svg("Sleeve", path(COBALT, f"{rrect(-DC / 2, -DC / 2, DC / 2, DC / 2, 68)} {circle(236)}", True)),
    },
    groups=[
        group("Sleeve", [layer("2-sleeve", mono=0.5)]),
        group("Record", [layer("1-label", mono=1.0),
                         layer("0-record", dark=DARK_RECORD, mono=0.14)], shadow="neutral"),
    ],
    fill=PAPER, dark=NIGHT)

for name, c in concepts.items():
    write(os.path.join(OUT, f"{name}.icon"), c["layers"], c["groups"], c["fill"], c["dark"])
    print(name)
