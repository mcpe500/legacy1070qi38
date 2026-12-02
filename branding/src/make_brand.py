#!/usr/bin/env python3
"""Generate every legacy1070qi38 brand asset from one place (deterministic).

Method: the GTX 1070 Ti board itself. Black solder mask, white silkscreen printed with a stroke font,
copper under the mask, ENIG gold edge fingers. On this machine the card runs on a PCIe x1 link,
so only the x1 fingers (pins 1-18) carry wear marks and only the lane-0 pair (pins 14/15) is lit.

Silkscreen is screen-printed ink: strokes drift and swell a little, the ink layer sits slightly off
register. Copper and gold are etched and plated: those stay clean.

    python3 branding/src/make_brand.py          # writes branding/*.svg, branding/og-card.png, branding/preview/*
"""
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)

MASK = "#0E110F"         # black solder mask
MASK_CU = "#18201B"      # copper pour under the mask (slightly raised, slightly greener)
SILK = "#E6E8DE"         # silkscreen ink
SILK_DIM = "#9DA399"
GOLD = "#CFA44C"         # ENIG gold, fingers in the x1 slot
GOLD_IDLE = "#6E5C33"    # fingers 19..82: plated, never touched by the x1 slot
AMBER = "#E8863A"        # the one live lane: bare copper, no solder mask over it
DIE = "#262C31"          # bare silicon
SUBSTRATE = "#2A2418"    # package substrate
LASER = "#929DA5"        # laser marking on the die

# ---------------------------------------------------------------- stroke font (silkscreen vector font)
# units: x 0..4, y 0..6 (cap height, y down), descenders to 8
CAP = {
    "A": [[(0, 6), (0, 2), (2, 0), (4, 2), (4, 6)], [(0, 4), (4, 4)]],
    "B": [[(0, 6), (0, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)], [(3, 3), (4, 4), (4, 5), (3, 6), (0, 6)]],
    "C": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5)]],
    "D": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 1), (3, 0), (0, 0)]],
    "E": [[(4, 0), (0, 0), (0, 6), (4, 6)], [(0, 3), (3, 3)]],
    "G": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 3), (2.2, 3)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "I": [[(1, 0), (3, 0)], [(2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "K": [[(0, 0), (0, 6)], [(4, 0), (0, 4)], [(1.4, 3), (4, 6)]],
    "L": [[(0, 0), (0, 6), (4, 6)]],
    "M": [[(0, 6), (0, 0), (2, 3), (4, 0), (4, 6)]],
    "N": [[(0, 6), (0, 0), (4, 6), (4, 0)]],
    "O": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]],
    "P": [[(0, 6), (0, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)]],
    "R": [[(0, 6), (0, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)], [(2, 3), (4, 6)]],
    "S": [[(4, 1), (3, 0), (1, 0), (0, 1), (0, 2), (1, 3), (3, 3), (4, 4), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "T": [[(0, 0), (4, 0)], [(2, 0), (2, 6)]],
    "U": [[(0, 0), (0, 5), (1, 6), (3, 6), (4, 5), (4, 0)]],
    "V": [[(0, 0), (2, 6), (4, 0)]],
    "W": [[(0, 0), (1, 6), (2, 3), (3, 6), (4, 0)]],
    "X": [[(0, 0), (4, 6)], [(4, 0), (0, 6)]],
    "Z": [[(0, 0), (4, 0), (0, 6), (4, 6)]],
    "Y": [[(0, 0), (2, 3), (4, 0)], [(2, 3), (2, 6)]],
    "Q": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)], [(2.6, 4.6), (4.2, 6.4)]],
    "F": [[(4, 0), (0, 0), (0, 6)], [(0, 3), (3, 3)]],
    "J": [[(4, 0), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "0": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)], [(3.6, 1.2), (0.4, 4.8)]],
    "1": [[(0.8, 1.2), (2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "2": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2.4), (0, 6), (4, 6)]],
    "3": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (1.6, 3)], [(3, 3), (4, 4), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "4": [[(3, 6), (3, 0), (0, 4), (4, 4)]],
    "5": [[(4, 0), (0.4, 0), (0, 3), (3, 2.6), (4, 3.6), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "6": [[(3.6, 0), (1.6, 0), (0, 2), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]],
    "7": [[(0, 0), (4, 0), (1.6, 6)]],
    "8": [[(1, 3), (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3)]],
    "9": [[(4, 3), (1, 3), (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 4), (2.4, 6), (0.4, 6)]],
}
BOWL = [(4, 3), (3, 2), (1, 2), (0, 3), (0, 5), (1, 6), (3, 6), (4, 5)]
LOW = {
    "a": [[(0.5, 2), (3, 2), (4, 3), (4, 6)], [(4, 4.1), (1, 4.1), (0, 4.9), (0, 5.2), (0.9, 6), (4, 6)]],
    "c": [BOWL],
    "e": [[(0, 4), (4, 4), (4, 3), (3, 2), (1, 2), (0, 3), (0, 5), (1, 6), (3.6, 6)]],
    "g": [BOWL, [(4, 2), (4, 7), (3, 8), (0.5, 8)]],
    "i": [[(2, 2), (2, 6)], [(2, 0.2), (2, 0.7)]],
    "k": [[(0, 0), (0, 6)], [(3.6, 2), (0, 4.6)], [(1.2, 3.8), (3.8, 6)]],
    "l": [[(1.2, 0), (1.2, 5.1), (2.1, 6), (3, 6)]],
    "o": [[(1, 2), (3, 2), (4, 3), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3), (1, 2)]],
    "q": [BOWL, [(4, 2), (4, 8)]],
    "s": [[(4, 2.5), (3.4, 2), (0.8, 2), (0, 2.7), (0.6, 3.7), (3.4, 4.3), (4, 5.2), (3.3, 6), (0.6, 6), (0, 5.4)]],
    "t": [[(1.4, 0.4), (1.4, 5.2), (2.2, 6), (3.4, 6)], [(0, 2), (3.4, 2)]],
    "x": [[(0, 2), (4, 6)], [(4, 2), (0, 6)]],
    "y": [[(0, 2), (0, 5), (1, 6), (4, 6)], [(4, 2), (4, 7), (3, 8), (0.5, 8)]],
}
PUNCT = {
    ".": [[(2, 5.6), (2, 6)]],
    "-": [[(0.8, 3.4), (3.2, 3.4)]],
    "/": [[(0.4, 6.4), (3.6, -0.4)]],
    "·": [[(2, 3.1), (2, 3.5)]],
    "+": [[(0.6, 3.4), (3.4, 3.4)], [(2, 2), (2, 4.8)]],
}
GLYPHS = {**CAP, **LOW, **PUNCT}
ADV = 5.6   # advance per glyph in font units


def silk(text, x, y, size, rng, color=SILK, width=0.78, drift=0.07, spacing=ADV, anchor="start", opacity=1.0):
    """Silkscreen text as stroked paths. size = cap height in px. Ink drifts a little per glyph."""
    u = size / 6.0
    n = len(text)
    total = (n * spacing - (spacing - 4)) * u
    if anchor == "middle":
        x -= total / 2
    elif anchor == "end":
        x -= total
    out = []
    for i, ch in enumerate(text):
        if ch == " " or ch not in GLYPHS:
            continue
        gx = x + i * spacing * u + rng.uniform(-0.05, 0.05) * u
        gy = y - 6 * u + rng.uniform(-drift, drift) * u            # baseline drift per glyph
        sw = width * u * rng.uniform(0.93, 1.08)                    # squeegee pressure per glyph
        for line in GLYPHS[ch]:
            pts = []
            for (px, py) in line:
                pts.append((gx + (px + rng.uniform(-drift, drift)) * u, gy + (py + rng.uniform(-drift, drift)) * u))
            d = "M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in pts)
            out.append(f'<path d="{d}" stroke-width="{sw:.2f}"/>')
    return (f'<g fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}">'
            + "".join(out) + "</g>")


# ---------------------------------------------------------------- board parts (etched / plated: clean)
def fingers(x0, y_top, y_bot, pitch, width, count, rng, cut_right=None):
    """PCIe edge fingers: pins 1..11, key notch, pins 12..count. Pins 1..18 are the x1 slot (worn gold)."""
    parts, x, pins = [], x0, {}
    for pin in range(1, count + 1):
        if pin == 12:
            x += pitch * 1.6                                         # key notch
        live = pin <= 18
        fill = GOLD if live else GOLD_IDLE
        parts.append(f'<rect x="{x:.2f}" y="{y_top:.2f}" width="{width:.2f}" height="{y_bot - y_top:.2f}" rx="{width * 0.18:.2f}" fill="{fill}"/>')
        if live:   # insertion wear: thin bright scuffs where the riser contacts rubbed, never two alike
            for _ in range(rng.randint(1, 3)):
                sx = x + rng.uniform(0.2, 0.8) * width
                sy = y_top + rng.uniform(0.25, 0.55) * (y_bot - y_top)
                parts.append(f'<path d="M{sx:.2f},{sy:.2f} l{rng.uniform(-0.4, 0.4):.2f},{rng.uniform(0.18, 0.34) * (y_bot - y_top):.2f}" '
                             f'stroke="#F3DDA0" stroke-width="{rng.uniform(0.5, 1.1):.2f}" opacity="{rng.uniform(0.35, 0.7):.2f}"/>')
        pins[pin] = x + width / 2
        x += pitch
        if cut_right is not None and x > cut_right:
            break
    notch_x = pins[11] + pitch * 0.5 + (pitch * 1.6 - pitch) / 2 + width / 2 - width / 2
    return "".join(parts), pins, notch_x


def diff_pair(xa, xb, y0, y_bend, x_to, y_to, w, color, y_run=None):
    """A routed differential pair (bare copper, no glow): up from the fingers, one 45-degree jog,
    an optional horizontal run at y_run, then up into the package. Both traces keep their spacing."""
    gap = xb - xa

    def route(x, k):
        if y_run is None:
            dx = x_to - xa
            return (f"M{x:.2f},{y0:.2f} L{x:.2f},{y_bend:.2f} L{x + dx:.2f},{y_bend - abs(dx):.2f} "
                    f"L{x + dx:.2f},{y_to:.2f}")
        sgn = 1 if x_to > xa else -1
        yb = y_bend + k * gap * 0.41          # turning right: the right trace is the inner one, it bends first
        y1 = y_run - (1 - k) * gap            # after the turn the left trace runs on top
        x1 = x + sgn * (yb - y1)
        xe = x_to + k * gap
        return f"M{x:.2f},{y0:.2f} L{x:.2f},{yb:.2f} L{x1:.2f},{y1:.2f} L{xe:.2f},{y1:.2f} L{xe:.2f},{y_to:.2f}"

    pa, pb = route(xa, 0), route(xb, 1)
    return (f'<g stroke="{color}" stroke-width="{w:.2f}" fill="none" stroke-linejoin="round" stroke-linecap="round">'
            f'<path d="{pa}"/><path d="{pb}"/></g>')


def via(x, y, r):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{MASK_CU}"/><circle cx="{x:.2f}" cy="{y:.2f}" r="{r * 0.45:.2f}" fill="#050605"/>'


def package(x, y, s, rng, label_size):
    """GP104 flip-chip package: substrate, bare die, laser marking."""
    d = s * 0.62
    dx, dy = x + (s - d) / 2, y + (s - d) / 2
    caps = []
    for i in range(9):   # decoupling caps around the die: small, unevenly placed by the layout tool
        cx = x + s * 0.08 + i * s * 0.105
        caps.append(f'<rect x="{cx:.2f}" y="{y + s * 0.05:.2f}" width="{s * 0.045:.2f}" height="{s * 0.08:.2f}" fill="#4A4234"/>')
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{s:.2f}" height="{s:.2f}" rx="{s * 0.03:.2f}" fill="{SUBSTRATE}"/>'
            + "".join(caps)
            + f'<rect x="{dx:.2f}" y="{dy:.2f}" width="{d:.2f}" height="{d * 0.86:.2f}" fill="{DIE}"/>'
            + silk("GP104", dx + d / 2, dy + d * 0.43, label_size, rng, color=LASER, width=0.6, drift=0.0, anchor="middle")
            + silk("300-A1", dx + d / 2, dy + d * 0.43 + label_size * 1.7, label_size * 0.72, rng, color=LASER, width=0.6, drift=0.0, anchor="middle"))


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">'
            f'<title>{title}</title>{body}</svg>\n')


# ---------------------------------------------------------------- assets
def mark(rng, size=256):
    s = size / 256
    body = [f'<rect width="{size}" height="{size}" fill="{MASK}"/>']
    body.append(f'<path d="M0,{150*s} L{70*s},{150*s} L{70*s},{186*s} L0,{186*s} Z" fill="{MASK_CU}"/>')   # 12V pour
    f, pins, _ = fingers(-3 * s, 196 * s, 256 * s, 10.2 * s, 6.6 * s, 30, rng, cut_right=size + 4)
    body.append(package(118 * s, 22 * s, 108 * s, rng, 11 * s))
    body.append(diff_pair(pins[14], pins[15], 197 * s, 168 * s, 160 * s, 130 * s, 2.2 * s, AMBER))
    body.append(f)
    body.append(silk("x1", 34 * s, 186 * s, 13 * s, rng))
    body.append(silk("U1", 96 * s, 40 * s, 9 * s, rng, color=SILK_DIM))
    # registration of the whole silkscreen layer is never perfect: nudge it as one
    return svg(size, size, "".join(body), "legacy1070qi38: a GP104 board where only the PCIe x1 lane is alive")


def wordmark(rng, x, y, size, tag_size=None, tagline=True):
    parts = [silk("legacy1070qi38", x, y, size, rng, width=0.82)]
    if tagline:
        parts.append(silk("OLD HARDWARE  NEW INTELLIGENCE", x + size * 0.02, y + size * 0.95, tag_size or size * 0.30, rng, color=SILK_DIM, width=0.9, spacing=ADV * 1.18))
    return "".join(parts)


def lockup(rng):
    w, h = 1000, 256
    body = [f'<rect width="{w}" height="{h}" fill="{MASK}"/>']
    inner = mark(random.Random(11)).split(">", 1)[1].rsplit("</svg>", 1)[0]
    inner = inner.split("</title>", 1)[1]
    body.append(f'<svg x="0" y="0" width="256" height="256" viewBox="0 0 256 256">{inner}</svg>')   # nested svg clips the board crop
    body.append(f'<rect x="256" y="0" width="2" height="{h}" fill="#1D241F"/>')   # board cut between mark and text
    body.append(wordmark(rng, 296, 136, 52, tag_size=16))
    return svg(w, h, "".join(body), "legacy1070qi38: Old Hardware, New Intelligence")


def favicon(rng):
    size = 64
    body = [f'<rect width="{size}" height="{size}" rx="6" fill="{MASK}"/>']
    x = 7
    for pin in range(1, 8):
        if pin == 5:
            x += 6.5
        body.append(f'<rect x="{x:.1f}" y="30" width="5" height="34" rx="1" fill="{GOLD}"/>')
        x += 7.4
    body.append(f'<path d="M{7 + 4 * 7.4 + 6.5 + 2.5:.1f},30 V12 H52" stroke="{AMBER}" stroke-width="3.4" fill="none" stroke-linejoin="round" stroke-linecap="round"/>')
    body.append(f'<rect x="46" y="5" width="13" height="13" rx="1.5" fill="{DIE}" stroke="{LASER}" stroke-width="1.2"/>')
    return svg(size, size, "".join(body), "legacy1070qi38")


def og_card(rng):
    w, h = 1280, 640
    body = [f'<rect width="{w}" height="{h}" fill="{MASK}"/>']
    body.append(f'<path d="M0,430 L250,430 L290,470 L290,520 L0,520 Z" fill="{MASK_CU}"/>')
    f, pins, _ = fingers(24, 548, 640, 15.6, 10.2, 90, rng, cut_right=w + 10)
    body.append(package(960, 60, 250, rng, 26))
    body.append(diff_pair(pins[14], pins[15], 549, 480, 1060, 310, 2.6, AMBER, y_run=440))
    body.append(f)
    body.append(silk("x1", 70, 520, 28, rng))
    body.append(silk("PCIE 3.0 LANE 0", 300, 520, 14, rng, color=SILK_DIM, spacing=ADV * 1.1))
    body.append(wordmark(rng, 72, 170, 62, tag_size=22))
    facts = "27B  8GB GDDR5  102K CTX  19.4 TOK/S"
    body.append(silk(facts, 76, 300, 22, rng, spacing=ADV * 1.05))
    body.append(silk("KIROWEEN 2026  RESURRECTION", 76, 350, 16, rng, color=SILK_DIM, spacing=ADV * 1.12))
    body.append(silk("U1", 930, 84, 16, rng, color=SILK_DIM))
    return svg(w, h, "".join(body), "legacy1070qi38: a 27B model on a GTX 1070 Ti over one PCIe lane. Kiroween 2026")


def theme_sheet(rng):
    w, h = 1280, 1100
    b = [f'<rect width="{w}" height="{h}" fill="{MASK}"/>']
    b.append(silk("THEME PREVIEW  LANDING  SERVER UI  CLIENT", 60, 52, 12, rng, color=SILK_DIM, spacing=ADV * 1.1))
    # hero strip: the card edge across the top
    b.append(f'<rect x="40" y="80" width="1200" height="330" rx="10" fill="{MASK_CU}"/>')
    f, pins, _ = fingers(60, 340, 410, 13, 8.6, 95, rng, cut_right=1235)
    b.append(diff_pair(pins[14], pins[15], 341, 320, 330, 120, 2.2, AMBER, y_run=290))
    b.append(f)
    b.append(wordmark(rng, 360, 190, 54, tag_size=15))
    b.append(f'<rect x="360" y="250" width="230" height="52" rx="4" fill="{GOLD}"/>')
    b.append(f'<text x="475" y="283" text-anchor="middle" font-family="Segoe UI, system-ui, DejaVu Sans, sans-serif" font-weight="700" font-size="18" fill="{MASK}">Download server</text>')
    b.append(f'<rect x="606" y="250" width="290" height="52" rx="4" fill="none" stroke="{SILK}" stroke-width="2"/>')
    b.append(f'<text x="751" y="283" text-anchor="middle" font-family="Segoe UI, system-ui, DejaVu Sans, sans-serif" font-weight="700" font-size="18" fill="{SILK}">Download client (Windows)</text>')
    b.append(f'<text x="360" y="328" font-family="Segoe UI, system-ui, DejaVu Sans, sans-serif" font-size="14" fill="{SILK_DIM}">primary = gold finger (plug in) · secondary = silkscreen outline</text>')
    # live numbers: only live data is amber
    for i, (v, lab) in enumerate([("30.35", "tok/s decode, ctx 4096"), ("19.39", "tok/s at 102K context"), ("x1", "PCIe lanes it lives on")]):
        x = 40 + i * 410
        b.append(f'<rect x="{x}" y="440" width="390" height="130" rx="6" fill="{MASK_CU}"/>')
        b.append(f'<text x="{x + 24}" y="512" font-family="DejaVu Sans Mono, Consolas, monospace" font-weight="700" font-size="46" fill="{AMBER}">{v}</text>')
        b.append(f'<text x="{x + 24}" y="548" font-family="Segoe UI, system-ui, DejaVu Sans, sans-serif" font-size="15" fill="{SILK_DIM}">{lab}</text>')
    # client form
    b.append(f'<rect x="40" y="600" width="1200" height="190" rx="6" fill="{MASK_CU}"/>')
    b.append(silk("BASE URL", 64, 640, 11, rng, color=SILK_DIM))
    b.append(f'<rect x="64" y="652" width="560" height="44" rx="3" fill="{MASK}" stroke="{SILK_DIM}" stroke-width="1.4"/>')
    b.append(f'<text x="80" y="681" font-family="DejaVu Sans Mono, Consolas, monospace" font-size="17" fill="{SILK}">http://192.168.1.10:8080</text>')
    for i, (txt, col) in enumerate([("online", AMBER), ("loading", GOLD), ("offline", "#E4544B")]):
        x = 652 + i * 118
        b.append(f'<circle cx="{x + 10}" cy="674" r="6" fill="{col}"/>')
        b.append(f'<text x="{x + 24}" y="680" font-family="DejaVu Sans Mono, Consolas, monospace" font-size="15" fill="{SILK}">{txt}</text>')
    b.append(f'<text x="64" y="748" font-family="DejaVu Sans Mono, Consolas, monospace" font-size="17" fill="{SILK}">A hash map stores key-value pairs</text>')
    b.append(f'<rect x="397" y="732" width="10" height="20" fill="{AMBER}"/>')
    b.append(f'<text x="424" y="748" font-family="Segoe UI, system-ui, DejaVu Sans, sans-serif" font-size="14" fill="{SILK_DIM}">streaming cursor = the live lane colour</text>')
    # palette
    b.append(silk("PALETTE", 60, 840, 12, rng, color=SILK_DIM))
    pal = [("--mask", MASK), ("--mask-cu", MASK_CU), ("--silk", SILK), ("--silk-dim", SILK_DIM), ("--gold", GOLD),
           ("--gold-idle", GOLD_IDLE), ("--amber", AMBER), ("--die", DIE), ("--fault", "#E4544B")]
    for i, (n, c) in enumerate(pal):
        x = 60 + i * 130
        b.append(f'<rect x="{x}" y="860" width="110" height="64" rx="4" fill="{c}" stroke="#2A332D"/>')
        b.append(f'<text x="{x}" y="946" font-family="DejaVu Sans Mono, Consolas, monospace" font-size="14" fill="{SILK_DIM}">{n}</text>')
        b.append(f'<text x="{x}" y="966" font-family="DejaVu Sans Mono, Consolas, monospace" font-size="14" fill="{SILK}">{c}</text>')
    b.append(silk("SILKSCREEN TYPE: LEGACY1070QI38 0123456789", 60, 1040, 18, rng, spacing=ADV * 1.05))
    return svg(w, h, "".join(b), "legacy1070qi38 theme preview")


def main():
    files = {
        "logo-mark.svg": mark(random.Random(11)),
        "logo.svg": lockup(random.Random(12)),
        "favicon.svg": favicon(random.Random(13)),
        "og-card.svg": og_card(random.Random(14)),
        "preview/theme-sheet.svg": theme_sheet(random.Random(15)),
    }
    for name, text in files.items():
        p = os.path.join(OUT, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
        print(f"wrote {name} ({len(text) / 1024:.1f} KiB)")
    try:
        import cairosvg
    except ImportError:
        print("cairosvg not installed: PNG previews not rendered")
        return
    renders = [("og-card.svg", "og-card.png", 1280), ("logo.svg", "preview/logo.png", 1400), ("logo-mark.svg", "preview/logo-mark.png", 512),
               ("favicon.svg", "preview/favicon.png", 256), ("preview/theme-sheet.svg", "preview/theme-sheet.png", 1280)]
    for src, dst, width in renders:
        cairosvg.svg2png(url=os.path.join(OUT, src), write_to=os.path.join(OUT, dst), output_width=width)
        print(f"rendered {dst}")


if __name__ == "__main__":
    main()
