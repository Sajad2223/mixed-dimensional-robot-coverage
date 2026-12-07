"""Illustrative mission-setting figure for the paper (Fig. 1).

Draws a perspective view of a farm whose crop blocks (2D regions) are linked by
lanes and headlands (1D connectors) in one labeled graph, served by four
ground robots and two aerial robots under a centralized graph supervisor.

    python3 diagrams/concept_illustration.py

writes figures/concept_illustration.pdf and figures/concept_illustration.png.
"""
from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

OUT_DIR = FilePath(__file__).resolve().parents[1] / "figures"

# Colors. Routes and demand states differ in shape or line style as well.
SKY_TOP, SKY_LOW = "#a9cfee", "#eef6fb"
GRASS_NEAR, GRASS_FAR = "#86b35e", "#b5cf8f"
LANE, LANE_EDGE, TRACK = "#d9c29b", "#b89d72", "#bfa47a"
SOIL, ROW, PLANT = "#9a7650", "#4f8a2f", "#2f6420"
AREA_NODE, CONN_NODE, CONN_EDGE = "white", "#4a3826", "#5b4630"
PENDING, TREATED = "#f2a900", "#2c7fb8"
GROUND_ROUTE, AERIAL_ROUTE, RETURN_ROUTE = "#1f5fbf", "#8e3fa8", "#c62828"
LINK = "#6f7d8c"
INK = "#222222"

SCENE_W, FIG_W_UNITS, FIG_H_UNITS = 770, 1000, 460


def homography(src, dst):
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


# Field plan coordinates: x in [0, 120], y in [0, 80]; y grows away from the viewer.
H = homography([(0, 0), (120, 0), (120, 80), (0, 80)],
               [(25, 80), (745, 80), (578, 335), (192, 335)])
NEAR_SCALE = 6.0


def P(points):
    pts = np.atleast_2d(np.asarray(points, float))
    hom = np.c_[pts, np.ones(len(pts))] @ H.T
    return hom[:, :2] / hom[:, 2:3]


def P1(x, y):
    return P([[x, y]])[0]


def depth(x, y):
    """Screen units per plan unit at (x, y), relative to the near edge."""
    a = P([[x, y], [x + 1, y]])
    return np.linalg.norm(a[1] - a[0]) / NEAR_SCALE


def ground_poly(ax, pts, **kw):
    patch = Polygon(P(pts), closed=True, **kw)
    ax.add_patch(patch)
    return patch


def lerp_color(c0, c1, t):
    a = np.array(matplotlib.colors.to_rgb(c0))
    b = np.array(matplotlib.colors.to_rgb(c1))
    return tuple(a + (b - a) * t)


# ---------------------------------------------------------------- field model
BLOCKS = [
    [(4, 44), (56, 44), (56, 76), (4, 76)],
    [(64, 44), (116, 44), (116, 68), (106, 76), (64, 76)],
    [(4, 4), (56, 4), (56, 36), (4, 36)],
    [(64, 4), (116, 4), (116, 36), (64, 36)],
]
LANE_LINES = [((0, 40), (120, 40)), ((60, -8), (60, 80)), ((0, 2), (120, 2)),
              ((0, 78), (120, 78)), ((2, 0), (2, 80)), ((118, 0), (118, 80))]


def area_nodes(block, spacing=6.5):
    path = Path(block)
    xs = [p[0] for p in block]
    ys = [p[1] for p in block]
    nodes = []
    for x in np.arange(min(xs) + spacing / 2, max(xs), spacing):
        for y in np.arange(min(ys) + spacing / 2, max(ys), spacing):
            if path.contains_point((x, y), radius=-0.5):
                nodes.append((round(x, 2), round(y, 2)))
    return nodes


def connector_nodes():
    nodes = []
    for (x0, y0), (x1, y1) in LANE_LINES:
        n = int(round(max(abs(x1 - x0), abs(y1 - y0)) / 6))
        for t in np.linspace(0, 1, n + 1):
            p = (round(x0 + (x1 - x0) * t, 1), round(y0 + (y1 - y0) * t, 1))
            if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 2.5 for q in nodes):
                nodes.append(p)
    return nodes


def connector_edges(nodes):
    edges = []
    for (x0, y0), (x1, y1) in LANE_LINES:
        on_line = [p for p in nodes
                   if abs((x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0)) < 1e-6
                   and min(x0, x1) - 0.1 <= p[0] <= max(x0, x1) + 0.1
                   and min(y0, y1) - 0.1 <= p[1] <= max(y0, y1) + 0.1]
        key = (lambda p: p[0]) if abs(x1 - x0) > abs(y1 - y0) else (lambda p: p[1])
        on_line.sort(key=key)
        edges += list(zip(on_line[:-1], on_line[1:]))
    return edges


def grid_edges(nodes, spacing=6.5):
    """Edges to every neighbor within sqrt(2) spacing, as in polygon_component."""
    s = set(nodes)
    edges = []
    for x, y in nodes:
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            nb = (round(x + dx * spacing, 2), round(y + dy * spacing, 2))
            if nb in s:
                edges.append(((x, y), nb))
    return edges


def nearest(points, target):
    pts = np.asarray(points)
    return tuple(pts[np.argmin(np.hypot(pts[:, 0] - target[0], pts[:, 1] - target[1]))])


GATES = [[(30, 44), (56, 60), (4, 60)], [(90, 44), (64, 60), (116, 56)],
         [(30, 36), (56, 20), (30, 4)], [(90, 36), (64, 20), (90, 4)]]

# Pending (True) and treated (False) demand nodes, as area-node coordinates.
DEMAND = {
    (13.75, 53.75): False, (20.25, 60.25): False, (33.25, 66.75): True, (46.25, 53.75): True,
    (39.75, 60.25): True, (26.75, 47.25): True, (52.75, 66.75): True,
    (77.25, 53.75): True, (90.25, 60.25): True, (96.75, 53.75): True, (103.25, 60.25): True,
    (109.75, 53.75): True, (83.75, 66.75): False, (70.75, 60.25): False, (96.75, 66.75): False,
    (13.75, 7.25): False, (20.25, 7.25): False, (26.75, 26.75): True, (33.25, 20.25): True,
    (46.25, 13.75): True, (39.75, 32.75): True, (7.25, 20.25): True, (20.25, 20.25): True,
    (103.25, 7.25): False, (96.75, 7.25): False, (83.75, 26.75): True, (77.25, 13.75): True,
    (109.75, 20.25): True, (90.25, 32.75): True, (70.75, 26.75): True,
}


# ---------------------------------------------------------------- background
def draw_background(ax):
    horizon = P1(60, 101)[1]
    sky = np.linspace(0, 1, 256)[:, None]
    sky_rgb = np.array([lerp_color(SKY_LOW, SKY_TOP, t) for t in sky[:, 0]])[:, None, :]
    ax.imshow(sky_rgb, extent=[0, SCENE_W, horizon - 4, FIG_H_UNITS], origin="lower",
              aspect="auto", zorder=0)
    for y in np.arange(-70, 104, 3):
        t = np.clip((y + 70) / 174, 0, 1)
        ground_poly(ax, [(-400, y), (520, y), (520, y + 3.2), (-400, y + 3.2)],
                    facecolor=lerp_color(GRASS_NEAR, GRASS_FAR, t), edgecolor="none", zorder=1)
    rng = np.random.default_rng(4)
    for y in (104, 100.5, 97):
        for x in np.arange(-140, 260, 5.5):
            x += rng.uniform(-1.5, 1.5)
            base = P1(x, y)
            r = 2.6 * depth(x, y) * NEAR_SCALE * rng.uniform(0.85, 1.25)
            dark = "#2f5b2a" if y > 99 else "#3b6b31"
            for dx, dy, rr in ((0, 1.2, 1.0), (-0.6, 0.7, 0.8), (0.6, 0.7, 0.8)):
                ax.add_patch(Circle((base[0] + dx * r, base[1] + dy * r), rr * r,
                                    facecolor=dark, edgecolor="none", zorder=2))
            ax.add_patch(Circle((base[0] - 0.25 * r, base[1] + 1.5 * r), 0.45 * r,
                                facecolor="#5a8a44", edgecolor="none", zorder=2))


def draw_field(ax):
    ground_poly(ax, [(-1, -1), (121, -1), (121, 81), (-1, 81)], facecolor=LANE,
                edgecolor=LANE_EDGE, lw=0.6, zorder=3)
    ground_poly(ax, [(58.6, -14), (61.4, -14), (61.4, 0), (58.6, 0)], facecolor=LANE,
                edgecolor="none", zorder=3)
    for (x0, y0), (x1, y1) in LANE_LINES:
        for off in (-0.9, 0.9):
            if abs(x1 - x0) > abs(y1 - y0):
                seg = P([(x0, y0 + off), (x1, y1 + off)])
            else:
                seg = P([(x0 + off, max(y0, -13)), (x1 + off, y1)])
            ax.plot(seg[:, 0], seg[:, 1], color=TRACK, lw=0.5, zorder=3.2,
                    solid_capstyle="butt")
    for block in BLOCKS:
        patch = ground_poly(ax, block, facecolor=SOIL, edgecolor="#7a5a38", lw=0.6, zorder=4)
        xs = [p[0] for p in block]
        ys = [p[1] for p in block]
        plants_xy, plants_s = [], []
        for xr in np.arange(min(xs) + 1.1, max(xs) - 0.6, 2.0):
            row = ground_poly(ax, [(xr - 0.6, min(ys)), (xr + 0.6, min(ys)),
                                   (xr + 0.6, max(ys)), (xr - 0.6, max(ys))],
                              facecolor=ROW, edgecolor="none", zorder=4.1)
            row.set_clip_path(patch)
            for yr in np.arange(min(ys) + 0.6, max(ys), 1.3):
                plants_xy.append((xr, yr))
        pts = P(plants_xy)
        sizes = np.array([depth(x, y) for x, y in plants_xy]) ** 2 * 2.2
        sc = ax.scatter(pts[:, 0], pts[:, 1], s=sizes, c=PLANT, marker="o",
                        linewidths=0, zorder=4.2)
        sc.set_clip_path(patch)


def draw_graph(ax):
    conn = connector_nodes()
    for a, b in connector_edges(conn):
        seg = P([a, b])
        ax.plot(seg[:, 0], seg[:, 1], color=CONN_EDGE, lw=0.7, zorder=5)
    all_area = []
    for block, gates in zip(BLOCKS, GATES):
        nodes = area_nodes(block)
        all_area += nodes
        for a, b in grid_edges(nodes):
            seg = P([a, b])
            ax.plot(seg[:, 0], seg[:, 1], color="white", lw=0.45, alpha=0.7, zorder=5)
        for g in gates:
            a, b = nearest(nodes, g), nearest(conn, g)
            seg = P([a, b])
            ax.plot(seg[:, 0], seg[:, 1], color=CONN_EDGE, lw=0.7, zorder=5)
    plain = [p for p in all_area if p not in DEMAND]
    pts = P(plain)
    ax.scatter(pts[:, 0], pts[:, 1], s=[9 * depth(*p) ** 2 for p in plain], c=AREA_NODE,
               edgecolors="#3d3d3d", linewidths=0.35, zorder=6)
    pts = P(conn)
    ax.scatter(pts[:, 0], pts[:, 1], s=[9 * depth(*p) ** 2 for p in conn], c=CONN_NODE,
               marker="s", edgecolors="white", linewidths=0.3, zorder=6)
    for pending, color in ((True, PENDING), (False, TREATED)):
        group = [p for p, state in DEMAND.items() if state == pending]
        pts = P(group)
        ax.scatter(pts[:, 0], pts[:, 1], s=[26 * depth(*p) ** 2 for p in group], c=color,
                   edgecolors="#3a2a10" if pending else "white", linewidths=0.5, zorder=6.5)


# ---------------------------------------------------------------- routes
HALO = [pe.Stroke(linewidth=2.9, foreground="white"), pe.Normal()]


def route(ax, plan_pts, color, dashed=False, z=7):
    pts = P(plan_pts)
    ax.plot(pts[:-1, 0].tolist() + [pts[-1, 0]], pts[:-1, 1].tolist() + [pts[-1, 1]],
            color=color, lw=1.5, ls=(0, (3.2, 1.8)) if dashed else "-",
            solid_capstyle="round", path_effects=HALO, zorder=z)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=8,
                                shrinkA=0, shrinkB=0), zorder=z + 0.1)


def air_curve(ax, start, end, lift, color, z=12):
    t = np.linspace(0, 1, 60)[:, None]
    mid = (start + end) / 2 + np.array([0, lift])
    pts = (1 - t) ** 2 * start + 2 * (1 - t) * t * mid + t ** 2 * end
    ax.plot(pts[:-3, 0], pts[:-3, 1], color=color, lw=1.4, ls=(0, (3.2, 1.8)),
            path_effects=HALO, zorder=z)
    ax.annotate("", xy=pts[-1], xytext=pts[-4],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=8,
                                shrinkA=0, shrinkB=0), zorder=z + 0.1)


# ---------------------------------------------------------------- sprites
def local(points, origin, k, flip=False):
    pts = np.asarray(points, float)
    if flip:
        pts = pts * np.array([-1, 1])
    return pts * k + np.asarray(origin)


def draw_ugv(ax, origin, k, flip=False, spraying=False, z=10):
    L = lambda pts: local(pts, origin, k, flip)
    ax.add_patch(Ellipse(L([(2, 0)])[0], 54 * k, 11 * k, facecolor="black", alpha=0.25,
                         edgecolor="none", zorder=z))
    if spraying:
        ax.add_patch(Polygon(L([(-22, 9), (-40, 2), (-42, -3), (-24, 1)]), facecolor="#cfeefa",
                             alpha=0.75, edgecolor="none", zorder=z))
        ax.plot(*L([(-22, 9), (-26, 3)]).T, color="#555", lw=0.8 * k, zorder=z + 0.1)
    for cx in (-12, 13):
        ax.add_patch(Ellipse(L([(cx + 5, 8)])[0], 11 * k, 13 * k, facecolor="#1a1a1a",
                             edgecolor="none", zorder=z + 0.2))
    ax.add_patch(Polygon(L([(-21, 4), (21, 4), (21, 16), (-21, 16)]), facecolor="#2e2e2e",
                         edgecolor="#151515", lw=0.4, zorder=z + 0.3))
    ax.add_patch(Polygon(L([(-21, 12), (21, 12), (21, 16), (-21, 16)]), facecolor="#f2b705",
                         edgecolor="none", zorder=z + 0.35))
    ax.add_patch(Polygon(L([(21, 4), (27, 9), (27, 21), (21, 16)]), facecolor="#1f1f1f",
                         edgecolor="#151515", lw=0.4, zorder=z + 0.3))
    ax.add_patch(Polygon(L([(-21, 16), (21, 16), (27, 21), (-15, 21)]), facecolor="#f5c518",
                         edgecolor="#8a6d00", lw=0.4, zorder=z + 0.4))
    corners = L([(-13, 20), (7, 29)])
    ax.add_patch(FancyBboxPatch((corners[:, 0].min(), corners[0, 1]), 20 * k, 9 * k,
                                boxstyle=f"round,pad=0,rounding_size={3 * k}",
                                facecolor="#eef2f5", edgecolor="#8f9aa3", lw=0.5, zorder=z + 0.5))
    ax.add_patch(Ellipse(L([(-3, 29)])[0], 20 * k, 4 * k, facecolor="#dfe6eb",
                         edgecolor="#8f9aa3", lw=0.4, zorder=z + 0.55))
    ax.plot(*L([(15, 21), (15, 33)]).T, color="#3a3a3a", lw=1.0 * k, zorder=z + 0.5)
    ax.add_patch(Circle(L([(15, 34)])[0], 2.6 * k, facecolor="#3a3a3a", edgecolor="none",
                        zorder=z + 0.6))
    for cx in (-12, 13):
        ax.add_patch(Ellipse(L([(cx, 5)])[0], 13 * k, 15 * k, facecolor="#111111",
                             edgecolor="none", zorder=z + 0.7))
        ax.add_patch(Circle(L([(cx, 5)])[0], 2.6 * k, facecolor="#8a8a8a", edgecolor="none",
                            zorder=z + 0.75))
    return L([(15, 38)])[0]


def draw_uav(ax, origin, k, z=13):
    L = lambda pts: local(pts, origin, k)
    arms = [(-27, -5), (27, -5), (-19, 9), (19, 9)]
    for ax_, ay in arms[2:]:
        ax.plot(*L([(0, 1), (ax_, ay)]).T, color="#3b3b3b", lw=1.6 * k, zorder=z)
    for ax_, ay in arms[2:]:
        for dy in (0, 2.2):
            ax.add_patch(Ellipse(L([(ax_, ay + dy + 1.5)])[0], 24 * k, 5.5 * k,
                                 facecolor="#b9c2c9", alpha=0.45, edgecolor="#7d8790",
                                 lw=0.3, zorder=z))
        ax.add_patch(Ellipse(L([(ax_, ay + 1)])[0], 4 * k, 3 * k, facecolor="#2b2b2b",
                             edgecolor="none", zorder=z + 0.05))
    for x in (-7, 7):
        ax.plot(*L([(x * 0.6, -6), (x * 1.3, -16)]).T, color="#4a4a4a", lw=0.9 * k,
                zorder=z + 0.1)
    ax.plot(*L([(-13, -16), (-5, -16)]).T, color="#4a4a4a", lw=1.1 * k, zorder=z + 0.1)
    ax.plot(*L([(5, -16), (13, -16)]).T, color="#4a4a4a", lw=1.1 * k, zorder=z + 0.1)
    ax.add_patch(FancyBboxPatch(L([(-7, -12)])[0], 14 * k, 9 * k,
                                boxstyle=f"round,pad=0,rounding_size={3 * k}",
                                facecolor="#f4f4f4", edgecolor="#7b7b7b", lw=0.5, zorder=z + 0.2))
    ax.add_patch(Ellipse(L([(0, 1)])[0], 22 * k, 11 * k, facecolor="#e9e9e9",
                         edgecolor="#555555", lw=0.5, zorder=z + 0.3))
    ax.add_patch(Ellipse(L([(0, 3)])[0], 12 * k, 5 * k, facecolor="#2b2b2b",
                         edgecolor="none", zorder=z + 0.35))
    for ax_, ay in arms[:2]:
        ax.plot(*L([(0, 0), (ax_, ay)]).T, color="#3b3b3b", lw=1.8 * k, zorder=z + 0.4)
        for dy in (0, 2.2):
            ax.add_patch(Ellipse(L([(ax_, ay + dy + 1.5)])[0], 26 * k, 6 * k,
                                 facecolor="#b9c2c9", alpha=0.45, edgecolor="#7d8790",
                                 lw=0.3, zorder=z + 0.45))
        ax.add_patch(Ellipse(L([(ax_, ay + 1)])[0], 4.5 * k, 3.2 * k, facecolor="#2b2b2b",
                             edgecolor="none", zorder=z + 0.5))
    return L([(0, 12)])[0]


def draw_uav_at(ax, x, y, alt, spray=False, scale=0.82):
    ground = P1(x, y)
    s = depth(x, y)
    k = scale * (0.55 + 0.45 * s)
    air = ground + np.array([0, alt * s * NEAR_SCALE])
    ax.add_patch(Ellipse(ground, 40 * k, 9 * k, facecolor="black", alpha=0.16,
                         edgecolor="none", zorder=8))
    if spray:
        for nx in (-27, 27):
            top = air + np.array([nx * k, -5 * k])
            foot = P1(x + nx / 9, y)
            ax.add_patch(Polygon([top, foot + np.array([-14 * k, 0]),
                                  foot + np.array([14 * k, 0])],
                                 facecolor="#cfeefa", alpha=0.55, edgecolor="none", zorder=8.5))
    return draw_uav(ax, air, k)


def wifi(ax, pos, size=7, color=GROUND_ROUTE, z=15):
    ax.add_patch(Circle(pos, size * 0.16, facecolor=color, edgecolor="none", zorder=z))
    for r in (0.5, 0.85, 1.2):
        ax.add_patch(Arc(pos, 2 * r * size, 2 * r * size, theta1=50, theta2=130,
                         color=color, lw=0.9, zorder=z))


def bolt(ax, center, size, color="#2e9d4a", z=12):
    shape = np.array([(0.15, 1), (-0.45, -0.05), (-0.02, -0.05), (-0.18, -1),
                      (0.45, 0.15), (0.02, 0.15)])
    ax.add_patch(Polygon(shape * size + np.asarray(center), facecolor=color,
                         edgecolor="none", zorder=z))


def tank(ax, base, w, h, z, fill="#d6ebf7"):
    ax.add_patch(Rectangle((base[0] - w / 2, base[1]), w, h, facecolor=fill,
                           edgecolor="#6f8796", lw=0.5, zorder=z))
    ax.add_patch(Ellipse((base[0], base[1] + h), w, w * 0.32, facecolor="#e9f4fb",
                         edgecolor="#6f8796", lw=0.5, zorder=z + 0.05))
    ax.add_patch(Ellipse((base[0], base[1]), w, w * 0.32, facecolor=fill,
                         edgecolor="#6f8796", lw=0.5, zorder=z - 0.05))


def draw_ground_depot(ax):
    ground_poly(ax, [(50, -11), (71, -11), (71, -2.5), (50, -2.5)], facecolor="#c9c6bf",
                edgecolor="#9c988f", lw=0.6, zorder=6)
    for x in (55, 66):
        ground_poly(ax, [(x - 3.5, -10), (x + 3.5, -10), (x + 3.5, -3.5), (x - 3.5, -3.5)],
                    facecolor="none", edgecolor="white", lw=0.8, zorder=6.1)
    post = P1(62.5, -5)
    ax.add_patch(FancyBboxPatch(post + [-4.5, 0], 9, 20, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="#f5f5f5", edgecolor="#7d7d7d", lw=0.5, zorder=9.3))
    bolt(ax, post + [0, 12], 4.5, z=9.4)
    tank(ax, P1(68, -8), 11, 16, z=9.3)


def draw_aerial_pad(ax, x, y):
    ring = [(x + 5 * np.cos(a), y + 3.4 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 48)]
    ground_poly(ax, ring, facecolor="#c9c6bf", edgecolor="#8f8b83", lw=0.6, zorder=6)
    ring = [(x + 3.6 * np.cos(a), y + 2.4 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 48)]
    ground_poly(ax, ring, facecolor="none", edgecolor="white", lw=0.8, zorder=6.1)
    c = P1(x, y)
    bolt(ax, c, 3.4, color="#ffffff", z=6.2)
    post = P1(x + 7.5, y + 1)
    ax.add_patch(FancyBboxPatch(post + [-4, 0], 8, 17, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="#f5f5f5", edgecolor="#7d7d7d", lw=0.5, zorder=7))
    bolt(ax, post + [0, 10], 4, z=7.1)
    tank(ax, P1(x + 7.5, y - 3.2), 9, 12, z=7)
    return c


def label(ax, xy, text, size=7.2, z=20, weight="normal", ha="center"):
    ax.text(xy[0], xy[1], text, fontsize=size, ha=ha, va="center", color=INK, weight=weight,
            zorder=z, bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", facecolor="white",
                                edgecolor="#9aa3ab", lw=0.5, alpha=0.93))


def robot_tag(ax, xy, text, color):
    ax.text(xy[0], xy[1], text, fontsize=7.4, ha="center", va="center", color="white",
            zorder=21, bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.3",
                                 facecolor=color, edgecolor="white", lw=0.6))


# ---------------------------------------------------------------- supervisor
def draw_supervisor(ax, targets):
    x0, y0, w, h = 168, 404, 434, 48
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=7",
                                facecolor="white", edgecolor="#4a6fa5", lw=0.9, zorder=18))
    sx, sy = x0 + 12, y0 + 12
    ax.add_patch(FancyBboxPatch((sx, sy + 4), 42, 26, boxstyle="round,pad=0,rounding_size=2",
                                facecolor="#26323f", edgecolor="#26323f", lw=0.5, zorder=18.1))
    ax.add_patch(Rectangle((sx + 3, sy + 7), 36, 20, facecolor="#e8f0f8", edgecolor="none",
                           zorder=18.2))
    ax.add_patch(Polygon([(sx - 5, sy + 4), (sx + 47, sy + 4), (sx + 52, sy - 1), (sx - 10, sy - 1)],
                         facecolor="#9aa6b2", edgecolor="#5f6a75", lw=0.4, zorder=18.1))
    mini = np.array([(6, 10), (14, 16), (22, 11), (30, 17), (14, 22), (30, 9)]) + [sx, sy]
    for a, b in ((0, 1), (1, 2), (2, 3), (1, 4), (2, 5)):
        ax.plot(*mini[[a, b]].T, color="#7a8794", lw=0.5, zorder=18.3)
    ax.scatter(mini[:, 0], mini[:, 1], s=4, c=[PENDING, CONN_NODE, TREATED, PENDING, AREA_NODE, CONN_NODE],
               edgecolors="#3d3d3d", linewidths=0.3, zorder=18.4)
    ax.text(x0 + 74, y0 + 32, "Centralized graph supervisor (Alg. 1)", fontsize=7.8,
            weight="bold", color="#1f3f6e", va="center", zorder=18.5)
    ax.text(x0 + 74, y0 + 14, r"assigns nodes, selects targets, sends prefixes $\mathcal{C}_i(k)$",
            fontsize=7.0, color=INK, va="center", zorder=18.5)
    start = np.array([x0 + w / 2, y0])
    for tgt in targets:
        t = np.linspace(0, 1, 40)[:, None]
        mid = (start + tgt) / 2 + np.array([0, 25])
        pts = (1 - t) ** 2 * start + 2 * (1 - t) * t * mid + t ** 2 * tgt
        ax.plot(pts[:, 0], pts[:, 1], color=LINK, lw=0.7, ls=(0, (2.2, 2.0)), alpha=0.9,
                zorder=16)


# ---------------------------------------------------------------- legend
def draw_legend(ax):
    x0, y0, w, h = 780, 6, 214, 448
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=8",
                                facecolor="white", edgecolor="#9aa3ab", lw=0.7, zorder=30))
    ix, tx = x0 + 28, x0 + 54
    rows = np.linspace(y0 + h - 26, y0 + 22, 12)
    entries = [
        "Ground robot $r_1$–$r_4$\n(Husky-style)",
        "Aerial robot $r_5$, $r_6$\n(T50-style)",
        "Crop block: 2D region\nof area nodes",
        "Lane or headland: 1D\nconnector nodes",
        "Area node /\nconnector node",
        "Pending demand node",
        "Treated demand node",
        "Ground route\nprefix $\\mathcal{C}_i(k)$",
        "Aerial route\nprefix $\\mathcal{C}_i(k)$",
        "Return to charger",
        "Charger $c_i$\n(charge, refill)",
        "Supervisor link",
    ]
    for y, text in zip(rows, entries):
        ax.text(tx, y, text, fontsize=6.9, va="center", color=INK, zorder=31, linespacing=1.15)
    y = iter(rows)
    yy = next(y); draw_ugv(ax, (ix - 2, yy - 9), 0.42, z=31)
    yy = next(y); draw_uav(ax, (ix, yy + 1), 0.5, z=31)
    yy = next(y)
    ax.add_patch(Rectangle((ix - 17, yy - 10), 34, 20, facecolor=SOIL, edgecolor="#7a5a38",
                           lw=0.5, zorder=31))
    for xr in np.arange(ix - 14, ix + 16, 4.2):
        ax.add_patch(Rectangle((xr, yy - 10), 1.8, 20, facecolor=ROW, edgecolor="none", zorder=31.1))
    yy = next(y)
    ax.add_patch(Rectangle((ix - 17, yy - 7), 34, 14, facecolor=LANE, edgecolor=LANE_EDGE,
                           lw=0.5, zorder=31))
    ax.plot([ix - 17, ix + 17], [yy, yy], color=CONN_EDGE, lw=0.7, zorder=31.1)
    ax.scatter([ix - 10, ix, ix + 10], [yy] * 3, s=9, c=CONN_NODE, marker="s",
               edgecolors="white", linewidths=0.3, zorder=31.2)
    yy = next(y)
    ax.scatter([ix - 8], [yy], s=14, c=AREA_NODE, edgecolors="#3d3d3d", linewidths=0.4, zorder=31)
    ax.scatter([ix + 8], [yy], s=14, c=CONN_NODE, marker="s", edgecolors="white",
               linewidths=0.3, zorder=31)
    yy = next(y)
    ax.scatter([ix], [yy], s=30, c=PENDING, edgecolors="#3a2a10", linewidths=0.5, zorder=31)
    yy = next(y)
    ax.scatter([ix], [yy], s=30, c=TREATED, edgecolors="white", linewidths=0.5, zorder=31)
    for color, dashed in ((GROUND_ROUTE, False), (AERIAL_ROUTE, True), (RETURN_ROUTE, True)):
        yy = next(y)
        ax.plot([ix - 17, ix + 10], [yy, yy], color=color, lw=1.5,
                ls=(0, (3.2, 1.8)) if dashed else "-", zorder=31)
        ax.annotate("", xy=(ix + 18, yy), xytext=(ix + 9, yy),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=8,
                                    shrinkA=0, shrinkB=0), zorder=31.1)
    yy = next(y)
    ax.add_patch(FancyBboxPatch((ix - 6, yy - 10), 12, 20, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="#f5f5f5", edgecolor="#7d7d7d", lw=0.5, zorder=31))
    bolt(ax, (ix, yy), 5.5, z=31.1)
    yy = next(y)
    ax.plot([ix - 17, ix + 4], [yy, yy], color=LINK, lw=0.8, ls=(0, (2.2, 2.0)), zorder=31)
    wifi(ax, (ix + 11, yy - 3), size=5, color=LINK, z=31)


# ---------------------------------------------------------------- scene
# Robot placements and routes, shared with concept_illustration_photo.py.
GROUND_ROUTES = [
    [(20.25, 13.75), (20.25, 20.25), (20.25, 26.75), (26.75, 26.75)],
    [(60, 14), (60, 26), (60, 40), (72, 40), (84, 40)],
    [(96.75, 26.75), (96.75, 20.25), (90.25, 20.25), (90.25, 13.75)],
]
AERIAL_ROUTES = [[(83.75, 60.25), (90.25, 60.25), (96.75, 60.25), (96.75, 53.75), (103.25, 53.75)]]
AERIAL_PAD = (-17, 52)
UGVS = {"r1": (20.25, 12.5, False, True), "r2": (60, 12.5, False, False),
        "r4": (96.75, 27.5, True, True)}
DEPOT_UGV = (55.5, -7.5)
UAVS = {"r5": (83.75, 60.25, 15, True), "r6": (16, 58, 12, False)}
TAG_OFFSETS = {"r1": -26, "r2": 24, "r3": -26, "r4": 26, "r5": 30, "r6": 30}


def ugv_scale(x, y):
    return 0.8 * (0.45 + 0.55 * depth(x, y))


def draw_routes(ax):
    for pts in GROUND_ROUTES:
        route(ax, pts, GROUND_ROUTE)
    for pts in AERIAL_ROUTES:
        route(ax, pts, AERIAL_ROUTE, dashed=True)


def draw_robots(ax, ugv=draw_ugv, uav_at=draw_uav_at):
    tips = {}
    for name, (x, y, flip, spray) in UGVS.items():
        tips[name] = ugv(ax, P1(x, y), ugv_scale(x, y), flip=flip, spraying=spray,
                         z=10 + (80 - y) / 100)
    tips["r3"] = ugv(ax, P1(*DEPOT_UGV), ugv_scale(*DEPOT_UGV), z=10.8)
    for name, (x, y, alt, spray) in UAVS.items():
        tips[name] = uav_at(ax, x, y, alt, spray=spray)
    return tips


def draw_annotations(ax, tips, pad, link_icon=LINK):
    r6_air = tips["r6"] - np.array([0, 12 * 0.82])
    air_curve(ax, r6_air + np.array([-22, -6]), pad + np.array([4, 10]), 14, RETURN_ROUTE)

    for tip in tips.values():
        wifi(ax, tip + np.array([0, 6]), size=6.5, color=link_icon)
    draw_supervisor(ax, [tip + np.array([0, 16]) for tip in tips.values()])

    for name, dx in TAG_OFFSETS.items():
        robot_tag(ax, tips[name] + np.array([dx, -6]), f"$r_{name[1]}$",
                  "#3a3a3a" if name in ("r1", "r2", "r3", "r4") else "#5b2c6f")

    label(ax, P1(34, 57), "Crop block (2D region)")
    label(ax, P1(105, 40), "Lane (1D connector)")
    label(ax, P1(18, 2) + [0, -1], "Headland (1D connector)")
    label(ax, (262, 36), "Ground charger\n(charge, refill)")
    label(ax, pad + [0, -26], "Aerial charger\n(charge, refill)")
    label(ax, (64, 342), "$r_6$ returns when\n" r"$b_i\leq\widehat{R}_i(q_i)+\rho_iB_i$", size=7)


def main():
    fig = plt.figure(figsize=(7.16, 7.16 * FIG_H_UNITS / FIG_W_UNITS))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W_UNITS)
    ax.set_ylim(0, FIG_H_UNITS)
    ax.set_aspect("equal")
    ax.axis("off")
    scene = Rectangle((0, 0), SCENE_W, FIG_H_UNITS, transform=ax.transData)

    draw_background(ax)
    draw_field(ax)
    draw_graph(ax)
    draw_routes(ax)
    pad = draw_aerial_pad(ax, *AERIAL_PAD)
    draw_ground_depot(ax)
    draw_annotations(ax, draw_robots(ax), pad)

    for artist in ax.get_children():
        if hasattr(artist, "get_zorder") and artist.get_zorder() < 30 and artist is not ax.patch:
            try:
                if artist.get_clip_path() is None:
                    artist.set_clip_path(scene)
            except AttributeError:
                pass
    draw_legend(ax)

    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / "concept_illustration.pdf")
    fig.savefig(OUT_DIR / "concept_illustration.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
