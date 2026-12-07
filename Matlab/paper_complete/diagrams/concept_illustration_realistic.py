"""Realistic version of the mission-setting illustration.

The ground is the aerial image of the simulated field
(figures/source/satellite_background.png) warped into perspective, extended
with forest from the same image, and finished with haze, a tree line, and sky.
The overlay is the detailed run's state at one sample: graph, demand,
chargers, robot positions, and each robot's graph route over the next samples.

    python3 diagrams/concept_illustration_realistic.py

writes figures/concept_illustration_realistic.pdf and .png.
"""
from pathlib import Path as FilePath

import numpy as np
import scipy.io as sio
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

import concept_illustration as base
from concept_illustration import (AERIAL_ROUTE, CONN_NODE, GROUND_ROUTE, HALO, INK, LINK, PENDING,
                                  RETURN_ROUTE, TREATED, bolt, draw_supervisor, draw_uav, draw_ugv,
                                  homography, label, plt, robot_tag, wifi)

ROOT = FilePath(__file__).resolve().parents[1]
DATA = ROOT / "results" / "05_fallback_nmpc_4_ground_2_aerial" / "mixed_Main_Data.mat"
SATELLITE = ROOT / "figures" / "source" / "satellite_background.png"
REFERENCE_PANEL = ROOT / "figures" / "mixed_initial_deployment.png"
OUT_DIR = ROOT / "figures"

SAMPLE = 127          # t = 127 min, about half of the demand treated
GROUND_LOOKAHEAD = 10  # samples of future motion drawn for ground robots
SCENE_W, FIG_W, FIG_H = base.SCENE_W, base.FIG_W_UNITS, base.FIG_H_UNITS
PX_PER_UNIT = 2.8
FOREST_PATCHES = [(-100, -22, 112, 222), (22, 100, 112, 222)]

# Plan meters to screen units, viewed from the south.
H = homography([(-420, -420), (420, -420), (420, 420), (-420, 420)],
               [(28, 22), (742, 22), (592, 338), (178, 338)])
H_INV = np.linalg.inv(H)
NEAR_SCALE = (742 - 28) / 840


def P(points):
    pts = np.atleast_2d(np.asarray(points, float))
    hom = np.c_[pts, np.ones(len(pts))] @ H.T
    return hom[:, :2] / hom[:, 2:3]


def P1(x, y):
    return P([[x, y]])[0]


def depth(x, y):
    a = P([[x, y], [x + 1, y]])
    return np.linalg.norm(a[1] - a[0]) / NEAR_SCALE


def unproject(X, Y):
    hom = np.stack([X, Y, np.ones_like(X)], axis=-1) @ H_INV.T
    return hom[..., 0] / hom[..., 2], hom[..., 1] / hom[..., 2]


# ---------------------------------------------------------------- data
def axis_pixel_maps(panel, ticks=np.arange(-400, 401, 100)):
    """Port of georeference_satellite_background: meters to 0-based pixels."""
    dark = panel.max(axis=2) < 110 / 255
    rows = np.where(dark.mean(axis=1) > 0.6)[0]
    cols = np.where(dark.mean(axis=0) > 0.6)[0]

    def centers(mask):
        edges = np.diff(np.r_[0, mask.astype(int), 0])
        return (np.where(edges == 1)[0] + np.where(edges == -1)[0] - 1) / 2

    x_ticks = centers(dark[rows[-1] + 4, :])
    x_ticks = x_ticks[(x_ticks >= cols[0]) & (x_ticks <= cols[-1])]
    y_ticks = centers(dark[:, cols[0] - 6])
    y_ticks = y_ticks[(y_ticks >= rows[0]) & (y_ticks <= rows[-1])]
    if len(x_ticks) != len(ticks) or len(y_ticks) != len(ticks):
        raise RuntimeError("could not find the axis ticks of the reference panel")
    return np.polyfit(ticks, x_ticks, 1), np.polyfit(ticks[::-1], y_ticks, 1)


def load_mission():
    result = sio.loadmat(DATA, squeeze_me=True, struct_as_record=False)["result"]
    env, agents, history = result.environment, result.agents, result.history
    m = float(env.metersPerUnit)
    mission = dict(
        nodes=env.nodes * m,
        edges=env.edges[:, :2].astype(int) - 1,
        node_class=env.nodeClass.astype(int),
        polygons=[np.asarray(p, float) * m for p in env.polygons],
        demand=env.serviceDemandIdx.astype(int) - 1,
        charger=agents.chargeIdx.astype(int) - 1,
        aerial=agents.isAerial.astype(bool),
        neighbors=[np.atleast_1d(n).astype(int) - 1 for n in env.neighborIdx],
        weights=[np.atleast_1d(w).astype(float) for w in env.neighborWeight],
        distances=env.distances,
    )
    snap = history[SAMPLE]
    mission.update(
        time_min=float(snap.timeSeconds) / 60,
        treated=np.asarray(snap.servicedNodeMask, bool),
        positions=snap.positions * m,
        status=snap.status.astype(int),
        heading=snap.headingRad.astype(float),
        serving=snap.activeServiceIdx.astype(int) > 0,
        completion=float(snap.serviceCompletionFraction),
        future=[history[k].nodeIdx.astype(int) - 1
                for k in range(SAMPLE, min(SAMPLE + GROUND_LOOKAHEAD, len(history) - 1) + 1)],
        future_status=[history[k].status.astype(int)
                       for k in range(SAMPLE, min(SAMPLE + GROUND_LOOKAHEAD, len(history) - 1) + 1)],
    )
    return mission


def graph_path(mission, a, b):
    """Nodes along a stored shortest path from a to b (next-hop on the distance table)."""
    path, current = [a], a
    while current != b and len(path) < 400:
        nbrs, w = mission["neighbors"][current], mission["weights"][current]
        current = nbrs[np.argmin(w + mission["distances"][nbrs, b])]
        path.append(current)
    return path


def robot_route(mission, i):
    """Graph route of robot i over the next samples, while it keeps its current mode.

    An aerial robot covers several graph edges per sample, so only its next move is drawn.
    """
    route = [mission["future"][0][i]]
    for nodes, mode in zip(mission["future"][1:], mission["future_status"][:-1]):
        if mode[i] != mission["status"][i]:
            break
        step = graph_path(mission, route[-1], nodes[i])[1:]
        route += step
        if mission["aerial"][i] and step:
            break
    return route


# ---------------------------------------------------------------- raster
def sample(image, rows, cols, mode="nearest"):
    return np.stack([map_coordinates(image[..., c], [rows, cols], order=1, mode=mode)
                     for c in range(image.shape[2])], axis=-1)


def reflect(t, lo, hi):
    w = hi - lo
    t = np.mod(t - lo, 2 * w)
    return lo + np.where(t > w, 2 * w - t, t)


def smooth_noise(shape, sigma, seed):
    field = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma)
    return (field - field.min()) / (np.ptp(field) + 1e-12)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def render_background():
    rgba = np.asarray(Image.open(SATELLITE).convert("RGBA"), float) / 255
    panel = np.asarray(Image.open(REFERENCE_PANEL).convert("RGB"), float) / 255
    (ax_, bx), (ay, by) = axis_pixel_maps(panel)

    w_px, h_px = int(SCENE_W * PX_PER_UNIT), int(FIG_H * PX_PER_UNIT)
    X = (np.arange(w_px) + 0.5) / PX_PER_UNIT
    Y = FIG_H - (np.arange(h_px) + 0.5) / PX_PER_UNIT
    X, Y = np.meshgrid(X, Y)

    # Irregular far tree line and a hazy ridge behind it.
    xs = np.arange(w_px)
    crowns = smooth_noise((1, w_px), (0, 3), 11)[0] * 4 + smooth_noise((1, w_px), (0, 40), 12)[0] * 7
    tree_line = 366 + crowns
    ridge = 384 + smooth_noise((1, w_px), (0, 160), 13)[0] * 16
    x, y = unproject(X, Y)
    ground = (Y < tree_line[None, :]) & np.isfinite(y) & (y > -2000) & (y < 20000)
    x = np.clip(np.nan_to_num(x), -2e4, 2e4)
    y = np.clip(np.nan_to_num(y), -2e4, 2e4)
    rows, cols = ay * y + by, ax_ * x + bx
    sat = sample(rgba, rows, cols)
    alpha = map_coordinates(rgba[..., 3], [rows, cols], order=1, mode="constant", cval=0)
    mix = smooth_noise((h_px // 8, w_px // 8), 6, 3)
    mix = np.asarray(Image.fromarray((mix * 255).astype(np.uint8)).resize((w_px, h_px))) / 255
    forests = []
    for i, (x0, x1, y0, y1) in enumerate(FOREST_PATCHES):
        fx, fy = reflect(x + 37 * i, x0, x1), reflect(y + 53 * i, y0, y1)
        forests.append(sample(rgba[..., :3], ay * fy + by, ax_ * fx + bx))
    forest = forests[0] * mix[..., None] + forests[1] * (1 - mix[..., None])
    land = sat[..., :3] * alpha[..., None] + forest * (1 - alpha[..., None])

    # Warm light near the viewer, cool haze and lower contrast with distance.
    dist = np.clip((y + 420) / 2600, 0, 1)
    haze = 0.75 * smoothstep(0.08, 1.0, dist) ** 0.9
    haze_color = np.array([0.80, 0.86, 0.89])
    grey = land.mean(axis=-1, keepdims=True)
    land = land * (1 - 0.35 * haze[..., None]) + grey * 0.35 * haze[..., None]
    land = land * np.array([1.03, 1.01, 0.95]) * (1 - 0.25 * haze[..., None]) + 0.25 * haze[..., None] * 0.5
    land = land * (1 - haze[..., None]) + haze_color * haze[..., None]

    # Sky with soft, horizontally stretched clouds.
    t = np.clip((Y - 360) / 100, 0, 1)[..., None]
    sky = np.array([0.86, 0.91, 0.95]) * (1 - t) + np.array([0.50, 0.70, 0.89]) * t
    clouds = smooth_noise((h_px // 4, w_px // 4), (5, 26), 21)
    clouds = np.asarray(Image.fromarray((clouds * 255).astype(np.uint8)).resize((w_px, h_px))) / 255
    cover = smoothstep(0.52, 0.80, clouds) * np.clip((Y - 378) / 40, 0, 1) * 0.75
    sky = sky * (1 - cover[..., None]) + np.array([0.98, 0.99, 1.0]) * cover[..., None]
    ridge_mask = (Y < ridge[None, :]) & ~ground
    sky[ridge_mask] = sky[ridge_mask] * 0.35 + np.array([0.66, 0.75, 0.78]) * 0.65

    image = np.where(ground[..., None], land, sky)
    edge = np.abs(Y - tree_line[None, :]) < 1.2 / PX_PER_UNIT
    image[edge] = image[edge] * 0.6 + np.array([0.55, 0.64, 0.62]) * 0.4
    vignette = 1 - 0.18 * (np.clip(1 - Y / 120, 0, 1) ** 2) * (np.abs(X - SCENE_W / 2) / (SCENE_W / 2)) ** 2
    return np.clip(image * vignette[..., None], 0, 1)


# ---------------------------------------------------------------- overlays
def draw_graph(ax, mission):
    nodes, cls = mission["nodes"], mission["node_class"]
    screen = P(nodes)
    area_edges = [e for e in mission["edges"] if cls[e[0]] == 1 and cls[e[1]] == 1]
    conn_edges = [e for e in mission["edges"] if not (cls[e[0]] == 1 and cls[e[1]] == 1)]
    ax.add_collection(LineCollection([screen[list(e)] for e in area_edges], colors="white",
                                     linewidths=0.2, alpha=0.32, zorder=3))
    ax.add_collection(LineCollection([screen[list(e)] for e in conn_edges], colors="#fff4dc",
                                     linewidths=0.45, alpha=0.85, zorder=3))
    for poly in mission["polygons"]:
        pts = P(np.vstack([poly, poly[:1]]))
        ax.plot(pts[:, 0], pts[:, 1], color="white", lw=0.75, alpha=0.9, zorder=3.2)
    d = np.array([depth(*p) for p in nodes])
    demand = set(mission["demand"].tolist())
    plain = [i for i in range(len(nodes)) if cls[i] == 1 and i not in demand]
    ax.scatter(screen[plain, 0], screen[plain, 1], s=1.6 * d[plain] ** 2, c="white",
               linewidths=0, alpha=0.85, zorder=3.4)
    conn = np.where(cls == 2)[0]
    ax.scatter(screen[conn, 0], screen[conn, 1], s=3.2 * d[conn] ** 2, c=CONN_NODE, marker="s",
               edgecolors="white", linewidths=0.25, zorder=3.5)
    for treated, color, edge in ((False, PENDING, "#3a2a10"), (True, TREATED, "white")):
        group = [i for i in mission["demand"] if mission["treated"][i] == treated]
        ax.scatter(screen[group, 0], screen[group, 1], s=7.5 * d[group] ** 2, c=color,
                   edgecolors=edge, linewidths=0.35, zorder=3.6)


def draw_chargers(ax, mission):
    for i, node in enumerate(mission["charger"]):
        x, y = mission["nodes"][node]
        if mission["aerial"][i]:
            ring = [(x + 11 * np.cos(a), y + 11 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
            ax.add_patch(Polygon(P(ring), facecolor="#d3d0c8", edgecolor="#8f8b83", lw=0.5, zorder=4))
            ring = [(x + 7.5 * np.cos(a), y + 7.5 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
            ax.add_patch(Polygon(P(ring), facecolor="none", edgecolor="white", lw=0.6, zorder=4.1))
            bolt(ax, P1(x, y), 3.0, color="#2e9d4a", z=4.2)
        else:
            pad = [(x - 9, y - 7), (x + 9, y - 7), (x + 9, y + 7), (x - 9, y + 7)]
            ax.add_patch(Polygon(P(pad), facecolor="#d3d0c8", edgecolor="#8f8b83", lw=0.5, zorder=4))
            post = P1(x + 6, y + 4)
            ax.add_patch(FancyBboxPatch(post + [-2.6, 0], 5.2, 11, boxstyle="round,pad=0,rounding_size=1",
                                        facecolor="#f5f5f5", edgecolor="#7d7d7d", lw=0.4, zorder=4.2))
            bolt(ax, post + [0, 6.5], 2.6, z=4.3)


def draw_route(ax, mission, route, color, dashed, z=7):
    pts = P(mission["nodes"][route])
    if len(pts) < 2:
        return
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.5, ls=(0, (3.2, 1.8)) if dashed else "-",
            solid_capstyle="round", path_effects=HALO, zorder=z)
    tail = pts[-2] if np.linalg.norm(pts[-1] - pts[-2]) > 2 else pts[max(0, len(pts) - 4)]
    ax.annotate("", xy=pts[-1], xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=8,
                                shrinkA=0, shrinkB=0), zorder=z + 0.1)


def draw_robots(ax, mission):
    tips, uav_lift = {}, 60
    for i, (x, y) in enumerate(mission["positions"]):
        s = depth(x, y)
        ground = P1(x, y)
        if mission["aerial"][i]:
            k = 0.82 * (0.55 + 0.45 * s)
            air = ground + np.array([0, uav_lift * s])
            ax.add_patch(Ellipse(ground, 40 * k, 9 * k, facecolor="black", alpha=0.28,
                                 edgecolor="none", zorder=8))
            if mission["status"][i] == 0 and mission["serving"][i]:
                for nx in (-27, 27):
                    top = air + np.array([nx * k, -5 * k])
                    ax.add_patch(Polygon([top, ground + np.array([nx * k * 0.5 - 12 * k, 0]),
                                          ground + np.array([nx * k * 0.5 + 12 * k, 0])],
                                         facecolor="#dff4fb", alpha=0.55, edgecolor="none", zorder=8.5))
            tips[i] = draw_uav(ax, air, k, z=13)
        else:
            flip = np.cos(mission["heading"][i]) < 0
            spraying = mission["status"][i] == 0 and mission["serving"][i]
            tips[i] = draw_ugv(ax, ground, 0.78 * (0.5 + 0.5 * s), flip=flip,
                               spraying=spraying, z=10 + (420 - y) / 1000)
    return tips


# ---------------------------------------------------------------- legend
def draw_legend(ax, sat_rgba, maps):
    x0, y0, w, h = 780, 6, 214, 448
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=8",
                                facecolor="white", edgecolor="#9aa3ab", lw=0.7, zorder=30))
    ix, tx = x0 + 28, x0 + 54
    entries = [
        "Ground robot $r_1$–$r_4$\n(Husky-style)",
        "Aerial robot $r_5$, $r_6$\n(T50-style)",
        "Crop block: 2D region\nof area nodes",
        "Lane: 1D connector\nnodes",
        "Graph mesh and\nregion boundary",
        "Pending demand node",
        "Treated demand node",
        "Ground robot route\n(next samples)",
        "Return to charger",
        "Charger $c_i$\n(charge, refill)",
        "Supervisor link",
    ]
    rows = np.linspace(y0 + h - 26, y0 + 22, len(entries))
    for y, text in zip(rows, entries):
        ax.text(tx, y, text, fontsize=6.9, va="center", color=INK, zorder=31, linespacing=1.15)
    y = iter(rows)
    yy = next(y); draw_ugv(ax, (ix - 2, yy - 9), 0.42, z=31)
    yy = next(y); draw_uav(ax, (ix, yy + 1), 0.5, z=31)
    (ax_, bx), (ay, by) = maps
    for x_rng, y_rng in (((-395, -255), (205, 325)), ((145, 235), (-9, 9))):
        yy = next(y)
        c0, c1 = int(ax_ * x_rng[0] + bx), int(ax_ * x_rng[1] + bx)
        r0, r1 = int(ay * y_rng[1] + by), int(ay * y_rng[0] + by)
        crop = sat_rgba[r0:r1, c0:c1, :3]
        ax.imshow(crop, extent=(ix - 17, ix + 17, yy - 10, yy + 10), zorder=31, aspect="auto")
        ax.add_patch(Rectangle((ix - 17, yy - 10), 34, 20, facecolor="none", edgecolor="#7a7a7a",
                               lw=0.5, zorder=31.1))
        if y_rng[1] - y_rng[0] < 40:
            ax.scatter([ix - 10, ix, ix + 10], [yy] * 3, s=9, c=CONN_NODE, marker="s",
                       edgecolors="white", linewidths=0.3, zorder=31.2)
    yy = next(y)
    ax.add_patch(Rectangle((ix - 17, yy - 10), 34, 20, facecolor="#5b7d3a", edgecolor="white",
                           lw=0.9, zorder=31))
    for gx in np.linspace(ix - 17, ix + 17, 5):
        ax.plot([gx, gx], [yy - 10, yy + 10], color="white", lw=0.3, alpha=0.7, zorder=31.1)
    for gy in np.linspace(yy - 10, yy + 10, 4):
        ax.plot([ix - 17, ix + 17], [gy, gy], color="white", lw=0.3, alpha=0.7, zorder=31.1)
    yy = next(y)
    ax.scatter([ix], [yy], s=30, c=PENDING, edgecolors="#3a2a10", linewidths=0.5, zorder=31)
    yy = next(y)
    ax.scatter([ix], [yy], s=30, c=TREATED, edgecolors="white", linewidths=0.5, zorder=31)
    for color, dashed in ((GROUND_ROUTE, False), (RETURN_ROUTE, True)):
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
def main():
    mission = load_mission()
    sat_rgba = np.asarray(Image.open(SATELLITE).convert("RGBA"), float) / 255
    maps = axis_pixel_maps(np.asarray(Image.open(REFERENCE_PANEL).convert("RGB"), float) / 255)

    fig = plt.figure(figsize=(7.16, 7.16 * FIG_H / FIG_W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    ax.imshow(render_background(), extent=(0, SCENE_W, 0, FIG_H), zorder=0,
              interpolation="bilinear", aspect="auto")
    ax.set_aspect("equal")

    draw_graph(ax, mission)
    draw_chargers(ax, mission)
    for i in range(len(mission["positions"])):
        route = robot_route(mission, i)
        if mission["status"][i] == 1:
            route = graph_path(mission, route[0], mission["charger"][i])
            draw_route(ax, mission, route, RETURN_ROUTE, dashed=True)
        elif mission["aerial"][i]:
            draw_route(ax, mission, route, AERIAL_ROUTE, dashed=True)
        else:
            draw_route(ax, mission, route, GROUND_ROUTE, dashed=False)
    tips = draw_robots(ax, mission)
    for tip in tips.values():
        wifi(ax, tip + np.array([0, 6]), size=6.5, color="white")
    draw_supervisor(ax, [tip + np.array([0, 16]) for tip in tips.values()])

    for i, tip in tips.items():
        robot_tag(ax, tip + np.array([26 if i % 2 else -26, -6]), f"$r_{i + 1}$",
                  "#5b2c6f" if mission["aerial"][i] else "#3a3a3a")

    label(ax, P1(-325, 300) + [0, 14], "Crop block (2D region)")
    label(ax, P1(205, 255) + [10, 12], "Lane (1D connector)")
    label(ax, P1(0, -72.5) + [0, -24], "Ground chargers $c_1$–$c_4$")
    label(ax, P1(0, 52.5) + [0, 16], "Aerial chargers $c_5$, $c_6$")
    returning = int(np.where(mission["status"] == 1)[0][0])
    label(ax, tips[returning] + np.array([-118, 8]),
          f"$r_{returning + 1}$ returns when\n" r"$b_i\leq\widehat{R}_i(q_i)+\rho_iB_i$", size=7)
    label(ax, (10, 14), f"Detailed run at $t$ = {mission['time_min']:.0f} min, "
                        f"{100 * mission['completion']:.0f}% of demand treated", size=6.6, ha="left")

    draw_legend(ax, sat_rgba, maps)
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / "concept_illustration_realistic.pdf", dpi=400)
    fig.savefig(OUT_DIR / "concept_illustration_realistic.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
