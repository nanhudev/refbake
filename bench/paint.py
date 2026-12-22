"""Intrinsic two-dimensional enamel patterns. No lighting or camera projection."""

from functools import cache
from itertools import pairwise

import numpy as np
from PIL import Image, ImageFilter
from shapes import PAD, SIZE, TAU

IVORY = "fff1c9"
GOLD = "ffbc39"
INK = "10223b"
CORAL = "ef573e"
MINT = "61efce"


@cache
def rgb(code):
    return np.array(tuple(bytes.fromhex(code)), dtype=np.float32)


def blend(a, b, t):
    return rgb(a) + (rgb(b) - rgb(a)) * np.clip(t, 0, 1)[..., None]


def fill(image, mask, pigment):
    image[mask] = rgb(pigment)


def wave(t):
    return np.mod(t + 0.5, 1.0) - 0.5


def line(p, u, v, path, width, col):
    for (ax, ay), (bx, by) in pairwise(path):
        dx, dy = bx - ax, by - ay
        f = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        fill(p, (u - ax - dx * f) ** 2 + (v - ay - dy * f) ** 2 < width**2, col)


def enamel_barrel(u, v):
    a = TAU * u
    p = blend("7a2844", "074b60", 0.5 - 0.57 * np.cos(a))
    x = wave(8 * u)
    j = np.rint(u * 8).astype(int) % 8
    parity = j % 2
    y = (v - 0.502) * 2.25
    # Staggered stepped diamonds, split lozenges and asymmetric pin trails.
    diamond = np.abs(x) + np.abs(y) * 0.55
    fill(p, diamond < 0.444, INK)
    fill(p, np.abs(diamond - 0.412) < 0.012, GOLD)
    fill(p, (diamond < 0.354) & (parity == 0), "138b90")
    fill(p, (diamond < 0.354) & (parity == 1), "bc4937")
    fill(p, (np.abs(diamond - 0.292) < 0.018) & (y < 0.12), IVORY)
    radius = np.hypot(x * 1.96, y)
    fill(p, radius < 0.237, INK)
    fill(p, (radius > 0.158) & (radius < 0.209), GOLD)
    fill(p, radius < 0.104, CORAL)
    fill(p, (abs(x) < 0.016) & (abs(y) > 0.232) & (abs(y) < 0.59), IVORY)
    fill(p, ((x - 0.286) ** 2 + (0.63 * y - 0.181) ** 2 < 0.050**2), MINT)
    fill(p, ((x + 0.334) ** 2 + (0.63 * y + 0.237) ** 2 < 0.035**2), GOLD)
    band = np.minimum(v, 1 - v)
    fill(p, band < 0.118, INK)
    for f, w, col in (
        (0.021, 0.006, GOLD),
        (0.078, 0.003, IVORY),
        (0.105, 0.006, CORAL),
        (0.128, 0.004, IVORY),
        (0.151, 0.010, GOLD),
        (0.17, 0.003, INK),
    ):
        fill(p, np.abs(band - f) < w, col)
    fill(p, (band > 0.033) & (band < 0.066) & (wave(64 * u + v * 13) > 0.005), MINT)
    fill(
        p,
        (band > 0.194) & (band < 0.219) & (np.abs(wave(40 * u + parity * 0.5)) < 0.17),
        IVORY,
    )
    # Distinct inner marks on sectors opposite one another.
    fill(p, (j == 0) & (np.abs(x) < 0.16) & (np.abs(y) < 0.18), IVORY)
    fill(p, (j == 0) & (np.abs(x + 0.05) < 0.036) & (np.abs(y) < 0.14), INK)
    fill(p, (j == 4) & (radius < 0.058), IVORY)
    return p


def disk(u, v, k):
    x, y = u - 0.5, v - 0.5
    r = np.hypot(x, y)
    a = np.arctan2(y, x) / TAU
    p = blend("16475a", "063445", r * 1.7) if k else blend("a33e37", "511f39", r * 2)
    for t, w, col in (
        (0.067, 0.018, CORAL),
        (0.124, 0.007, IVORY),
        (0.305, 0.011, GOLD),
        (0.347, 0.005, MINT),
        (0.432, 0.019, GOLD),
        (0.472, 0.006, IVORY),
    ):
        fill(p, np.abs(r - t) < w, col)
    fill(
        p,
        (r > 0.155) & (r < 0.277) & (np.abs(wave(a * (11 + 3 * k) + r * 1.5)) < 0.18),
        IVORY,
    )
    fill(p, (r > 0.36) & (r < 0.403) & (np.abs(wave(a * 42)) < 0.21), MINT)
    return p


def grip(u, v):
    p = blend("c72c2b", "ff833e", 0.5 + 0.5 * np.cos(TAU * v))
    q = wave(12 * u + 2 * v)
    fill(p, np.abs(q) < 0.20, INK)
    fill(p, np.abs(q) < 0.071, GOLD)
    fill(p, np.abs(wave(4 * v)) < 0.052, IVORY)
    fill(p, np.abs(wave(4 * v - 0.5)) < 0.037, "1d605e")
    d = np.minimum(u, 1 - u)
    fill(p, d < 0.11, INK)
    fill(p, (d > 0.03) & (d < 0.086), GOLD)
    fill(p, (d > 0.039) & (d < 0.078) & (np.abs(wave(12 * v)) < 0.18), CORAL)
    return p


def panel(u, v, k):
    # Six independently painted panels with invented geometric insignia.
    first = ("104c87", "9d382c", "086263", "784378", "173a68", "55313a")[k]
    second = ("178791", "de6033", "43998a", "ad465d", "22688a", "b54b46")[k]
    p = blend(first, second, 0.12 + 0.76 * v)
    d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v) * 1.2)
    fill(p, d < 0.094, INK)
    for f, w, col in (
        (0.047, 0.006, GOLD),
        (0.085, 0.004, IVORY),
        (0.126, 0.005, GOLD),
    ):
        fill(p, np.abs(d - f) < w, col)
    fill(p, (d > 0.106) & (d < 0.117) & (wave(30 * u - 32 * v) < -0.04), IVORY)
    cx = 0.5 + 0.026 * np.sin(1.5 * k)
    x, y = u - cx, 1.22 * (v - 0.585)
    r = np.hypot(x, y)
    phi = np.arctan2(y, x) / TAU
    fill(p, r < 0.313, INK)
    fill(
        p, (r < 0.306) & (r > 0.278) & (np.abs(wave(phi * (43 + 3 * k))) < 0.18), IVORY
    )
    fill(p, (r < 0.268) & (r > 0.258), GOLD)
    fill(p, (r < 0.241) & (r > 0.235), MINT)
    fill(p, (r < 0.224) & (r > 0.211) & (np.abs(wave(phi * 9 + 0.1 * k)) < 0.3), CORAL)
    # Fine polygonal paths change on all sides. Their coordinates are local
    # to this UV island, without any dependency on projected image coverage.
    symbols = (
        (
            (-0.155, -0.103),
            (-0.04, 0.154),
            (0.123, 0.067),
            (-0.081, -0.03),
            (0.102, -0.124),
            (0.148, 0.025),
        ),
        (
            (-0.153, 0.082),
            (-0.076, -0.126),
            (0.096, -0.132),
            (0.161, 0.061),
            (0.01, 0.146),
            (-0.023, -0.041),
            (0.102, 0.026),
        ),
        (
            (-0.166, 0.019),
            (-0.051, 0.14),
            (0.134, 0.05),
            (0.026, -0.154),
            (-0.058, -0.014),
            (0.032, 0.033),
        ),
        (
            (-0.146, -0.077),
            (-0.081, 0.115),
            (0.052, 0.018),
            (0.108, 0.131),
            (0.149, -0.087),
            (-0.025, -0.117),
        ),
        (
            (-0.052, 0.146),
            (0.137, 0.085),
            (0.005, -0.162),
            (-0.137, 0.006),
            (0.047, 0.064),
            (0.021, -0.041),
        ),
        (
            (-0.132, 0.106),
            (0.077, 0.123),
            (0.137, -0.062),
            (-0.09, -0.132),
            (-0.106, 0.025),
            (0.031, -0.024),
        ),
    )
    symbol = symbols[k]
    line(p, x, y, symbol, 0.015, GOLD)
    line(p, x, y, symbol, 0.0065, IVORY)
    for ax, ay in symbol[::2]:
        fill(p, (x - ax) ** 2 + (y - ay) ** 2 < 0.017**2, MINT)
    idx = np.floor((u - 0.19) * 48).astype(int)
    height = 0.038 + 0.061 * ((idx * 11 + 3 * k + idx * idx) % 13) / 12
    fill(
        p,
        (u > 0.192)
        & (u < 0.807)
        & (v > 0.178)
        & (v < 0.178 + height)
        & (np.mod((u - 0.19) * 48, 1) < (0.32 + 0.25 * (idx % 2))),
        IVORY,
    )
    fill(p, (u > 0.175) & (u < 0.825) & (abs(v - 0.294) < 0.005), GOLD)
    for ax in (0.15, 0.85):
        for ay in (0.145, 0.852):
            fill(p, (u - ax) ** 2 + (v - ay) ** 2 < 0.018**2, GOLD)
    return p


def seed(u, v):
    # Veins branch from curved ribs following the pod's own longitude.
    a = TAU * u
    bend = 0.038 * np.sin(TAU * v + 0.41) + 0.021 * np.cos(2 * TAU * v)
    q = u + bend + 0.014 * np.cos(3 * a + 5 * v)
    x = wave(10 * q)
    p = blend("a83b34", "005552", 0.5 - 0.62 * np.cos(TAU * q + 0.57))
    h = 0.51 + 0.097 * np.sin(TAU * q * 4) + 0.041 * np.cos(3 * a)
    r = (x / 0.424) ** 2 + ((v - h) / 0.339) ** 2
    fill(p, (r < 1) & (np.cos(a + 0.5) < 0), "288366")
    fill(p, (r < 1) & (np.cos(a + 0.5) >= 0), "dc6730")
    fill(p, np.abs(r - 0.94) < 0.06, IVORY)
    fill(p, np.abs(r - 0.76) < 0.037, INK)
    veins = np.abs(wave(17 * v - 1.07 * np.abs(x) + 0.19 * np.sin(a * 2 + v * 21)))
    fill(p, (r < 0.71) & (veins < 0.063), GOLD)
    fill(p, (r < 0.85) & (np.abs(x) < 0.041), IVORY)
    fill(p, (r < 0.79) & (np.abs(x) < 0.013), INK)
    bead = (wave(q * 20 - 0.41) / 0.115) ** 2 + (
        wave(11 * v + 0.33 * np.cos(a * 3)) / 0.088
    ) ** 2
    fill(p, (bead < 1) & (r > 1.19), MINT)
    spot = np.abs(v - 0.5)
    fill(p, spot > 0.407, INK)
    fill(p, (spot > 0.421) & (spot < 0.434), GOLD)
    return p


def ornament(u, v):
    a, b = TAU * u, np.pi * v
    q = u + 0.0696 * np.cos(b)
    r = wave(8 * q)
    p = blend("1d5387", "982542", 0.5 - 0.55 * np.cos(a + 0.24))
    stripe = 0.343 + 0.073 * np.cos(8 * TAU * q)
    fill(p, np.abs(v - stripe) < 0.048, INK)
    fill(p, np.abs(v - stripe) < 0.031, GOLD)
    fill(p, np.abs(v - stripe) < 0.021, "328f94")
    fill(p, np.abs(v - stripe) < 0.004, IVORY)
    petals = (r / 0.383) ** 2 + ((v - 0.432) / 0.119) ** 2
    fill(p, petals < 1.0, INK)
    fill(p, (petals < 0.917) & (petals > 0.78), GOLD)
    theta = np.arctan2((v - 0.432) / 0.119, r / 0.383)
    fill(p, petals < (0.48 + 0.217 * np.cos(6 * theta + 0.51)) ** 2, IVORY)
    fill(p, petals < 0.066, CORAL)
    fill(p, petals < 0.018, GOLD)
    fill(p, (v > 0.55) & (v < 0.601), INK)
    fill(p, (v > 0.557) & (v < 0.594) & (np.abs(wave(40 * u + v * 11)) < 0.157), MINT)
    fill(p, (v > 0.651) & (v < 0.845) & (np.abs(wave(24 * q)) < 0.131), GOLD)
    for t, w, col in (
        (0.117, 0.013, GOLD),
        (0.15, 0.004, IVORY),
        (0.192, 0.010, INK),
        (0.211, 0.005, GOLD),
        (0.545, 0.007, GOLD),
        (0.608, 0.004, IVORY),
        (0.637, 0.014, GOLD),
        (0.779, 0.008, INK),
        (0.842, 0.015, GOLD),
        (0.865, 0.004, IVORY),
    ):
        fill(p, np.abs(v - t) < w, col)
    fill(p, (v < 0.097) | (v > 0.902), INK)
    return p


def braid(u, v, i):
    # Intrinsic arc parameter and periodic tube angle, with a different
    # emblem sequence on each pass through the knot.
    t = (u + i) / 3
    a = TAU * t
    p = blend(
        "085078", "d55233", 0.5 + 0.66 * np.sin(3 * a + 0.24) + 0.11 * np.cos(TAU * v)
    )
    chevron = wave(27 * t + 0.7 * np.abs(wave(5 * v + 0.09 * np.sin(3 * a))))
    fill(p, np.abs(chevron) < 0.159, INK)
    fill(p, np.abs(chevron) < 0.082, IVORY)
    stripe = np.abs(wave(3 * v + 2 * t))
    fill(p, stripe < 0.133, INK)
    fill(p, stripe < 0.104, GOLD)
    fill(p, stripe < 0.064, "127164")
    fill(p, (stripe < 0.044) & (np.abs(wave(90 * t)) < 0.24), MINT)
    fill(p, (np.abs(wave(9 * t + 0.5)) < 0.03), GOLD)
    fill(p, (np.abs(wave(9 * t + 0.5)) < 0.01), INK)
    return p


def pigments(chart, u, v):
    if chart.tag == "panel":
        return panel(u, v, chart.index)
    if chart.tag == "cap":
        return disk(u, v, chart.index)
    if chart.tag == "braid":
        return braid(u, v, chart.index)
    return {"barrel": enamel_barrel, "grip": grip, "seed": seed, "ornament": ornament}[
        chart.tag
    ](u, v)


def atlases(charts):
    # Supersample ink edges and extend each analytic signal across its own
    # gutter. Filter per island before packing to avoid cross-chart bleed.
    sharp = Image.new("RGB", (SIZE, SIZE))
    soft = Image.new("RGB", (SIZE, SIZE))
    for chart in charts:
        x0, y0, x1, y1 = chart.rect
        w, h = x1 - x0, y1 - y0
        tile = np.empty((h, w, 3), dtype=np.uint8)
        for i in range(0, h, 64):
            j = min(h, i + 64)
            u, v = np.meshgrid(
                ((np.arange(2 * w, dtype=np.float32) + 0.5) / 2 - 0.5 - PAD)
                / (w - 2 * PAD - 1),
                1
                - ((np.arange(i * 2, j * 2, dtype=np.float32) + 0.5) / 2 - 0.5 - PAD)
                / (h - 2 * PAD - 1),
            )
            if chart.tag in ("grip", "panel", "cap"):
                u = np.clip(u, 0, 1)
            if chart.tag not in ("braid", "grip"):
                v = np.clip(v, 0, 1)
            samples = pigments(chart, u, v)
            tile[i:j] = np.rint(
                samples.reshape(j - i, 2, w, 2, 3).mean(axis=(1, 3))
            ).astype(np.uint8)
        image = Image.fromarray(tile)
        sharp.paste(image, (x0, y0))
        soft.paste(image.filter(ImageFilter.GaussianBlur(radius=5.4)), (x0, y0))
    return sharp, soft
