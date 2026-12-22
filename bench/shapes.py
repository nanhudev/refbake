"""Five connected analytic surfaces, their UV islands and smooth XY perturbations."""

from dataclasses import dataclass

import numpy as np
import trimesh

TAU = 2 * np.pi
SIZE = 1024
PAD = 14
CASES = ("handle", "case", "seed", "ornament", "knot")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def grid(nx, ny):
    return np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


@dataclass(frozen=True)
class Chart:
    tag: str
    rect: tuple
    index: int = 0


class Surface:
    def __init__(self):
        self.blocks = []
        self.charts = []

    def add(self, points, faces, u, v, chart):
        x0, y0, x1, y1 = chart.rect
        # glTF texture coordinates start at the top left. v here increases up.
        s = (x0 + PAD + 0.5 + u * (x1 - x0 - 2 * PAD - 1)) / SIZE
        t = (y1 - PAD - 0.5 - v * (y1 - y0 - 2 * PAD - 1)) / SIZE
        uv = np.stack([s, t], axis=-1).reshape(-1, 2)
        vertices = points.reshape(-1, 3)
        used, reverse = np.unique(np.asarray(faces).ravel(), return_inverse=True)
        self.blocks.append((vertices[used], reverse.reshape(-1, 3), uv[used]))
        self.charts.append(chart)

    def patch(self, p, u, v, chart, omit=None):
        rows, cols = p.shape[:2]
        ids = np.arange(rows * cols).reshape(rows, cols)
        a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
        if omit is not None:
            a, b, c, d = (q[~omit] for q in (a, b, c, d))
        tris = np.concatenate(
            [
                np.stack([a, b, c], -1).reshape(-1, 3),
                np.stack([a, c, d], -1).reshape(-1, 3),
            ]
        )
        # At latitude poles only one of the two triangles has area.
        pts = p.reshape(-1, 3)[tris]
        area = np.linalg.norm(
            np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1
        )
        self.add(p, tris[area > 1e-12], u, v, chart)

    def collect(self):
        pos, faces, uv = [], [], []
        base = 0
        for vertices, tris, tex in self.blocks:
            pos.append(vertices)
            faces.append(tris + base)
            uv.append(tex)
            base += len(vertices)
        p = np.vstack(pos)
        p = (p - (p.max(axis=0) + p.min(axis=0)) / 2) / np.ptp(p[:, 1])
        # Round trigonometric closure residuals before the float32 cast.
        p = np.round(p, 11)
        p[p == 0] = 0.0
        return p, np.vstack(faces), np.vstack(uv), self.charts


def handled_canister():
    surf = Surface()
    cols, rows = 72, 52
    u, v = grid(cols, rows)
    angle = TAU * (u - 0.5)
    y = v - 0.5
    rim = np.maximum(0, (np.abs(y) - 0.440) / 0.06)
    radius = (
        0.321
        - 0.035 * rim**2
        - 0.014 * np.exp(-(((np.abs(y) - 0.391) / 0.018) ** 2))
        + 0.009 * np.cos(2 * np.pi * y)
    )
    cylinder = xyz(radius * np.sin(angle), y, radius * np.cos(angle))
    # Excise two ports. Their boundary vertices are reused by the tube, so
    # welding the UV seams yields a single closed genus-one surface.
    holes = ((40, 10), (45, 42))
    omit = np.zeros((rows, cols), bool)
    for j, i in holes:
        omit[i - 3 : i + 3, j - 2 : j + 2] = True
    surf.patch(cylinder, u, v, Chart("barrel", (0, 0, SIZE, 632)), omit)
    for k in (0, 1):
        ring = cylinder[k * rows, :cols]
        points = np.vstack([[0, k - 0.5, 0], ring])
        ix = np.arange(cols)
        faces = np.stack([np.zeros(cols, int), 1 + ix, 1 + (ix + 1) % cols], axis=1)
        if k == 0:
            faces = faces[:, ::-1]
        diameter = 2 * radius[k * rows, 0]
        surf.add(
            points,
            faces,
            0.5 + points[:, 0] / diameter,
            0.5 + points[:, 2] / diameter,
            Chart("cap", (k * 255, 632, (k + 1) * 255, SIZE), k),
        )

    # Counterclockwise coordinates around the bottom port.
    perimeter = (
        [(x, -3) for x in range(-2, 2)]
        + [(2, y) for y in range(-3, 3)]
        + [(x, 3) for x in range(2, -2, -1)]
        + [(-2, y) for y in range(3, -3, -1)]
    )
    offsets = np.array(perimeter + [perimeter[0]])
    dx, dy = offsets.T
    j, i = holes[0]
    bottom = cylinder[i + dy, j + dx]
    j, i = holes[1]
    top = cylinder[i - dy, j + dx]
    a, b = bottom[:-1].mean(axis=0), top[:-1].mean(axis=0)
    loop, t = grid(len(perimeter), 40)
    h = 0.5 - 0.5 * np.cos(np.pi * t)
    reach = np.array([0.207, 0, 0.203])
    center = a + (b - a) * h[..., None] + np.sin(np.pi * t)[..., None] * reach
    tangent = unit(
        0.5 * (b - a) * np.sin(np.pi * t)[..., None]
        + reach * np.cos(np.pi * t)[..., None]
    )
    azimuth = TAU * ((holes[0][0] + h * (holes[1][0] - holes[0][0])) / cols - 0.5)
    lateral = xyz(np.cos(azimuth), 0, -np.sin(azimuth))
    across = unit(lateral - tangent * (lateral * tangent).sum(axis=-1, keepdims=True))
    up = np.cross(tangent, across)
    theta = np.arctan2(dy / 3, dx / 2)
    tube = (0.051 + 0.006 * np.cos(TAU * t) + 0.004 * np.cos(TAU * 3 * t))[..., None]
    shell = center + tube * (
        np.cos(theta)[None, :, None] * across + np.sin(theta)[None, :, None] * up
    )
    # Blend into the exact two port loops, with the second traversal reversed.
    for sign, edge, end in ((1, bottom, 0), (-1, top, -1)):
        shift = edge - shell[end]
        for j in range(5):
            shell[end + sign * j] += shift * (0.5 + 0.5 * np.cos(np.pi * j / 5))
        shell[end] = edge
    surf.patch(shell, t, loop, Chart("grip", (510, 632, SIZE, SIZE)))
    return surf.collect()


def painted_case():
    surf = Surface()
    u, v = grid(28, 28)
    a, b = 2 * u - 1, 2 * v - 1
    half = np.array([0.408, 0.50, 0.294])
    corners = (
        xyz(a, b, 1),
        xyz(-a, b, -1),
        xyz(1, b, -a),
        xyz(-1, b, a),
        xyz(a, 1, -b),
        xyz(a, -1, b),
    )
    for k, q in enumerate(corners):
        radius = 0.077
        p = half * q
        core = np.clip(p, -half + radius, half - radius)
        p = core + radius * unit(p - core)
        x, y, z = p.transpose(2, 0, 1)
        # Recessed broad panels and two continuous, shallow molded channels.
        panel = np.exp(-((x / 0.288) ** 10 + (y / 0.338) ** 10))
        relief = 0.024 * panel - 0.009 * np.exp(
            -(((x - 0.13) / 0.079) ** 2) - ((y - 0.125) / 0.110) ** 2
        )
        z -= np.sign(z) * relief * np.clip((abs(z) - 0.215) / 0.07, 0, 1)
        channel = 1 - 0.025 * np.exp(-(((np.abs(y) - 0.357) / 0.023) ** 2))
        x *= channel
        z *= channel
        col, row = k % 3, k // 3
        surf.patch(
            p,
            u,
            v,
            Chart(
                "panel",
                (
                    col * SIZE // 3,
                    row * SIZE // 2,
                    (col + 1) * SIZE // 3,
                    (row + 1) * SIZE // 2,
                ),
                k,
            ),
        )
    return surf.collect()


def latitude_surface(key):
    surf = Surface()
    u, v = grid(88, 64)
    a = (u - 0.5) * TAU
    b = v * np.pi
    s, c = np.sin(b), np.cos(b)
    y = -0.5 * c
    if key == "seed":
        # Bent axis, uneven chambers, a lateral bulge and a narrowed tip.
        lobe = (
            1
            + 0.103 * s * np.cos(3 * a + 1.7 * c)
            + 0.048 * s * np.sin(5 * a - 2.2 * c)
            - 0.072 * s * np.cos(a + 0.4)
        )
        radius = (
            0.358
            * s
            * (1 + 0.328 * c - 0.135 * np.exp(-(((c + 0.55) / 0.254) ** 2)))
            * lobe
        )
        x = 0.147 * c**2 - 0.093 * c + radius * np.sin(a + 0.18 * c)
        z = 0.055 * np.sin(2.8 * c) + radius * (0.81 + 0.08 * c) * np.cos(a + 0.18 * c)
        y += 0.044 * s**2 * np.sin(2 * a + 1.3 * c)
    else:
        # Curved lobes and narrow gilded collars on a double bulb ornament.
        shoulder = 1.0 - 0.49 * np.exp(-(((c + 0.295) / 0.202) ** 2))
        collar = (
            1
            + 0.14 * np.exp(-(((c + 0.53) / 0.055) ** 2))
            + 0.13 * np.exp(-(((c - 0.79) / 0.068) ** 2))
        )
        radius = (
            0.346
            * s
            * shoulder
            * collar
            * (1 + 0.165 * c)
            * (1 + 0.068 * s * np.cos(8 * a + 3.5 * c))
        )
        x, z = radius * np.sin(a), radius * np.cos(a)
        y += 0.015 * s**2 * np.cos(8 * a + 3.5 * c)
    surf.patch(xyz(x, y, z), u, v, Chart(key, (0, 0, SIZE, SIZE)))
    return surf.collect()


def interlace():
    surf = Surface()
    # Analytic torus knot with a periodic frame and three independent UV strips.
    for i in range(3):
        u, v = grid(64, 28)
        t = TAU * (i + u) / 3
        a = TAU * v
        r = 0.295 + 0.142 * np.cos(3 * t)
        dr = -0.426 * np.sin(3 * t)
        center = xyz(r * np.cos(2 * t), r * np.sin(2 * t), 0.159 * np.sin(3 * t))
        tangent = unit(
            xyz(
                dr * np.cos(2 * t) - 2 * r * np.sin(2 * t),
                dr * np.sin(2 * t) + 2 * r * np.cos(2 * t),
                0.477 * np.cos(3 * t),
            )
        )
        radial = xyz(np.cos(2 * t), np.sin(2 * t), 0)
        normal = unit(radial - tangent * (radial * tangent).sum(axis=-1, keepdims=True))
        side = np.cross(normal, tangent)
        tube = (0.078 + 0.005 * np.cos(5 * t) + 0.003 * np.cos(9 * t))[..., None]
        p = center + tube * (
            np.cos(a)[..., None] * normal + np.sin(a)[..., None] * side
        )
        # A rigid in-plane turn avoids aligning the three crossings to chart edges.
        x, y, z = p.transpose(2, 0, 1).copy()
        p = xyz(0.96 * x - 0.28 * y, 0.28 * x + 0.96 * y, z)
        surf.patch(
            p, u, v, Chart("braid", (0, i * SIZE // 3, SIZE, (i + 1) * SIZE // 3), i)
        )
    return surf.collect()


def geometry(key):
    if key == "handle":
        return handled_canister()
    if key == "case":
        return painted_case()
    if key == "knot":
        return interlace()
    if key in ("seed", "ornament"):
        return latitude_surface(key)
    raise KeyError(key)


def distort(points, key):
    # A smooth local warp in the original object frame. At each coordinate
    # extremum, leave at least one original support point entirely unchanged.
    span = np.ptp(points, axis=0)
    q = 2 * points / span
    x, y, z = q.T
    idx = CASES.index(key)
    phase = (0.3, 1.85, 3.4, 4.75, 5.8)[idx]
    ax = 0.65 + 0.35 * np.cos(4.6 * y + 1.6 * z + phase)
    ay = 0.63 + 0.37 * np.sin(4.1 * x - 1.5 * z - phase)
    # Near the fixed support planes the displacement points inward. In the
    # interior both signs occur, including outward-moving shoulders and lobes.
    wx = np.exp(-(((1 - x * x) / 0.28) ** 2))
    wy = np.exp(-(((1 - y * y) / 0.28) ** 2))
    dx = -x * ax * wx + (1 - wx) * (
        0.72 * np.sin(3 * y + 1.35 * z) + 0.38 * x * np.cos(5 * y + phase)
    )
    dy = -y * ay * wy + (1 - wy) * (
        0.69 * np.sin(3.3 * x - 0.85 * z) + 0.37 * y * np.sin(4 * x + phase)
    )
    disp = np.column_stack([dx, dy])
    for axis in (0, 1):
        for end in (-1, 1):
            ids = np.flatnonzero(np.abs(q[:, axis] - end) < 1e-8)
            anchor = q[ids[np.argmin(np.linalg.norm(q[ids], axis=1))]]
            dist2 = np.sum((q - anchor) ** 2, axis=1)
            disp[:, axis] *= 1 - np.exp(-dist2 / 0.135)
    target = (0.024, 0.022, 0.025, 0.020, 0.023)[idx]
    disp *= target / np.max(np.linalg.norm(disp, axis=1))
    rough = points.copy()
    rough[:, :2] += span[:2] * disp
    return rough


def welded(points, faces):
    # Collapse only UV duplicates for topology tests and smooth normals.
    vertices, reverse = np.unique(
        points.astype(np.float32), axis=0, return_inverse=True
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=reverse[faces], process=False)
    return mesh, reverse
