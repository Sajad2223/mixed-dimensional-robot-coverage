"""Photorealistic version of the mission-setting illustration (Fig. 1).

Same scene, graph, robots, routes, and labels as concept_illustration.py, with
the environment rendered as a raster: textured grass, dirt lanes with tire
tracks, crop rows lit from the upper left, shaded trees, hills, clouds, haze,
soft shadows, and spray mist. Text, graph, and arrows stay vector.

    python3 diagrams/concept_illustration_photo.py

writes figures/concept_illustration_photo.pdf and figures/concept_illustration_photo.png.
"""
from pathlib import Path as FilePath

import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

import concept_illustration as base
from concept_illustration import (AERIAL_PAD, BLOCKS, DEPOT_UGV, FIG_H_UNITS, FIG_W_UNITS, H,
                                  LANE_LINES, NEAR_SCALE, SCENE_W, UAVS, UGVS, P, P1, bolt, depth,
                                  local, plt, ugv_scale)

OUT_DIR = FilePath(__file__).resolve().parents[1] / "figures"
PPU = 3.0                     # raster pixels per figure unit (about 420 dpi)
W_PX, H_PX = int(SCENE_W * PPU), int(FIG_H_UNITS * PPU)
SUN = np.array([-0.75, 0.66])  # light from the upper left, in screen units
UAV_SCALE = 0.82

# Lane half-widths: inner lanes are 8 units wide, the headlands 4.
LANE_HALF_WIDTH = [4.0, 4.0, 2.0, 2.0, 2.0, 2.0]
DEPOT_PAD = [(50, -11), (71, -11), (71, -2.5), (50, -2.5)]
ACCESS_LANE = (58.6, 61.4, -14, 0)
SOLAR_PANEL = (73.0, 80.0, -9.5)       # ground-mounted array beside the pad: x range, front edge y
MIDGROUND_TREES = [(-30, 84, 6.5), (-38, 70, 7.5), (-27, 36, 6.0), (140, 86, 6.0),
                   (148, 66, 8.0), (136, 46, 6.5), (-44, 18, 8.5), (157, 24, 9.0)]


# ---------------------------------------------------------------- geometry
def unproject(X, Y):
    hom = np.stack([X, Y, np.ones_like(X)], axis=-1) @ np.linalg.inv(H).T
    return hom[..., 0] / hom[..., 2], hom[..., 1] / hom[..., 2]


def to_px(pt):
    return (pt[0] * PPU, (FIG_H_UNITS - pt[1]) * PPU)


def uav_geometry(x, y, alt):
    ground = P1(x, y)
    s = depth(x, y)
    k = UAV_SCALE * (0.55 + 0.45 * s)
    return ground, ground + np.array([0, alt * s * NEAR_SCALE]), k


# ---------------------------------------------------------------- noise
class Noise:
    """Smoothed value noise on a wrapping grid, sampled bilinearly."""

    def __init__(self, seed, size=512):
        grid = gaussian_filter(np.random.default_rng(seed).random((size, size)), 1.2, mode="wrap")
        self.grid = (grid - grid.mean()) / grid.std()
        self.size = size

    def __call__(self, u, v):
        return map_coordinates(self.grid, [np.mod(v, self.size), np.mod(u, self.size)],
                               order=1, mode="grid-wrap")


NOISE = Noise(7)


def fbm(x, y, scale, octaves, foot, seed=0, gain=0.55):
    """Fractal noise in plan units, about unit variance; octaves finer than ~2 px fade out."""
    out, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        w = np.clip((scale / foot - 2.0) / 2.0, 0, 1)
        out = out + amp * w * NOISE(x / scale + 37.1 * (o + seed), y / scale + 91.7 * (o + seed))
        norm += amp
        amp *= gain
        scale *= 0.5
    return out / norm


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    t = np.asarray(t)[..., None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


# ---------------------------------------------------------------- ground
def grass(x, y, foot):
    patches = fbm(x, y, 9.0, 3, foot, seed=1)
    tufts = fbm(x, y, 1.1, 4, foot, seed=2)
    blades = fbm(x, y, 0.16, 2, foot, seed=3)
    color = lerp((0.27, 0.42, 0.15), (0.52, 0.64, 0.27), np.clip(0.5 + 0.28 * patches + 0.2 * tufts, 0, 1))
    color = lerp(color, (0.63, 0.60, 0.36), 0.25 * smoothstep(0.6, 1.4, patches))
    return color * (1 + 0.12 * blades)[..., None]


def lane_distance(x, y):
    """Distance to the nearest lane centerline and that lane's half-width."""
    best = np.full(x.shape, np.inf)
    half = np.zeros(x.shape)
    for ((x0, y0), (x1, y1)), hw in zip(LANE_LINES, LANE_HALF_WIDTH):
        if abs(x1 - x0) > abs(y1 - y0):
            d = np.where((x >= x0 - hw) & (x <= x1 + hw), np.abs(y - y0), np.inf)
        else:
            d = np.where((y >= min(y0, y1) - hw) & (y <= y1 + hw), np.abs(x - x0), np.inf)
        closer = d < best
        best, half = np.where(closer, d, best), np.where(closer, hw, half)
    access = (y < 0) & (y > -14)
    d = np.abs(x - 60)
    closer = access & (d < best)
    return np.where(closer, d, best), np.where(closer, 1.4, half)


def dirt_lane(x, y, foot, d, hw):
    n = fbm(x, y, 2.8, 5, foot, seed=4)
    grit = fbm(x, y, 0.11, 2, foot, seed=5)
    color = np.array([0.76, 0.66, 0.50]) * (1 + 0.09 * n + 0.05 * grit)[..., None]
    color = color + 0.05 * (grit > 1.1)[..., None]
    tracks = np.exp(-((np.abs(d) - 1.15) / 0.33) ** 2) * (hw > 1.5)
    color = color * (1 - 0.2 * tracks)[..., None]
    green = grass(x, y, foot)
    center = np.exp(-(d / 0.42) ** 2) * (hw > 1.5) * np.clip(0.55 + 0.35 * fbm(x, y, 0.5, 3, foot, seed=6), 0, 1)
    verge = smoothstep(hw - 1.2, hw, d) * np.clip(0.55 + 0.4 * fbm(x, y, 0.7, 3, foot, seed=7), 0, 1)
    return lerp(lerp(color, green, 0.55 * center), green, 0.6 * verge)


def crop_block(x, y, foot, block):
    xs = [p[0] for p in block]
    ys = [p[1] for p in block]
    phase = (x - (min(xs) + 1.1)) / 2.0
    u = (phase - np.round(phase)) * 2.0                       # plan units from the row center
    clump = fbm(x, y * 1.4, 0.5, 3, foot, seed=8)
    half = 0.6 * (0.9 + 0.22 * clump)
    gaps = fbm(np.zeros_like(y) + np.round(phase) * 13.0, y, 1.6, 2, foot, seed=9)
    half = np.where(gaps < -1.3, half * 0.35, half)
    inside_rows = (y > min(ys) + 0.5) & (y < max(ys) - 0.5)
    aa = np.maximum(0.06, foot)
    cover = smoothstep(half + aa, half - aa, np.abs(u)) * inside_rows

    leaf = fbm(x, y, 0.24, 4, foot, seed=10)
    plant = lerp((0.12, 0.28, 0.08), (0.43, 0.63, 0.19), np.clip(0.55 + 0.32 * leaf, 0, 1))
    side = np.clip(-u / half, -1, 1)
    shade = (1 + 0.3 * side) * (1 - 0.22 * (np.abs(u) / half) ** 2)
    shade = shade * np.where(leaf < -1.0, 0.68, 1.0) + 0.1 * ((leaf > 1.2) & (u < 0))
    plant = plant * shade[..., None]

    clods = fbm(x, y, 0.38, 4, foot, seed=11)
    soil = np.array([0.45, 0.33, 0.22]) * (1 + 0.2 * clods + 0.06 * np.cos(np.pi * u))[..., None]
    cast = np.exp(-((u - (half + 0.28)) / 0.26) ** 2) * (u > 0) * inside_rows
    soil = soil * (1 - 0.42 * cast)[..., None]
    detail = lerp(soil, plant, cover)

    # Far rows blend toward their mean color instead of aliasing.
    mean = soil * 0.42 + np.array([0.26, 0.45, 0.14]) * 0.58
    sharp = np.clip((2.0 / foot - 3.0) / 3.0, 0, 1)
    color = lerp(mean, detail, sharp)
    edge = edge_distance(x, y, block)
    return lerp(color, grass(x, y, foot), 0.45 * smoothstep(0.7, 0.0, edge))


def edge_distance(x, y, poly):
    best = np.full(x.shape, np.inf)
    pts = list(poly) + [poly[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        best = np.minimum(best, np.hypot(x - (x0 + t * dx), y - (y0 + t * dy)))
    return best


def concrete(x, y, foot):
    n = fbm(x, y, 1.8, 5, foot, seed=12)
    color = np.array([0.79, 0.78, 0.75]) * (1 + 0.05 * n)[..., None]
    joints = (np.abs(np.mod(x - 50, 7.0) - 3.5) > 3.38) | (np.abs(np.mod(y + 11, 4.25) - 2.125) > 2.03)
    return color * (1 - 0.12 * joints)[..., None]


def render_ground(x, y, foot):
    color = grass(x, y, foot)
    in_field = (x >= 0) & (x <= 120) & (y >= 0) & (y <= 80)
    in_access = (x >= ACCESS_LANE[0]) & (x <= ACCESS_LANE[1]) & (y >= ACCESS_LANE[2]) & (y < 0)
    lanes = in_field | in_access
    d, hw = lane_distance(x, y)
    color = np.where(lanes[..., None], dirt_lane(x, y, foot, d, hw), color)
    pts = np.c_[x.ravel(), y.ravel()]
    for block in BLOCKS:
        mask = Path(block).contains_points(pts).reshape(x.shape)
        if mask.any():
            color[mask] = crop_block(x[mask], y[mask], foot[mask], block)

    pad = Path(DEPOT_PAD).contains_points(pts).reshape(x.shape)
    color[pad] = concrete(x[pad], y[pad], foot[pad])
    for bx in (55, 66):
        bay = pad & (np.abs(np.maximum(np.abs(x - bx) / 3.5, np.abs(y + 6.75) / 3.25) - 1) < 0.07)
        color[bay] = (0.93, 0.93, 0.91)

    ax_, ay_ = AERIAL_PAD
    r = np.hypot(x - ax_, y - ay_)
    disc = r < 4.6
    color[disc] = concrete(x[disc], y[disc], foot[disc])
    rim = disc & (r > 4.35)
    color[rim] *= 0.82
    ring = disc & (np.abs(r - 3.4) < 0.17)
    letter = disc & (((np.abs(np.abs(x - ax_) - 1.25) < 0.24) & (np.abs(y - ay_) < 1.6))
                     | ((np.abs(y - ay_) < 0.22) & (np.abs(x - ax_) < 1.25)))
    color[ring | letter] = (0.95, 0.95, 0.93)
    return color


# ---------------------------------------------------------------- sky, trees
def render_sky(X, Y):
    t = np.clip((Y - 330) / 130, 0, 1)
    sky = lerp((0.83, 0.90, 0.95), (0.40, 0.62, 0.87), t ** 0.8)
    n = gaussian_filter(np.random.default_rng(21).standard_normal((H_PX // 3, W_PX // 3)), (4, 14))
    n2 = gaussian_filter(np.random.default_rng(22).standard_normal((H_PX // 3, W_PX // 3)), (1.5, 4))
    n = n / n.std() + 0.35 * n2 / n2.std()
    n = np.asarray(Image.fromarray(((np.clip(n, -3, 3) + 3) / 6 * 255).astype(np.uint8))
                   .resize((W_PX, H_PX), Image.BICUBIC)) / 255 * 6 - 3
    density = smoothstep(0.6, 1.5, n) * np.clip((Y - 372) / 30, 0, 1)
    lift = n - np.roll(n, 6, axis=0)                     # brighter tops, greyer bases
    cloud = lerp((0.80, 0.83, 0.87), (1.0, 1.0, 1.0), np.clip(0.6 + 0.5 * lift, 0, 1))
    sky = lerp(sky, cloud, 0.92 * density)

    # Two hazy ridges behind the tree line; the ground covers whatever lies below them.
    rng = np.random.default_rng(31)
    for base_y, amp, color in ((390, 7.0, (0.66, 0.74, 0.77)), (380, 4.5, (0.50, 0.62, 0.56))):
        profile = gaussian_filter(rng.standard_normal(W_PX), 60)
        top = base_y + amp * profile / profile.std()
        sky = np.where((Y < top[None, :])[..., None], np.asarray(color), sky)
    return sky


def tree(draw, base_pt, radius, rng, haze=0.0, ss=2, trunk=True):
    """Crown of overlapping lit spheres, with a short trunk unless it is a bush."""
    bx, by = to_px(base_pt)
    r = radius * PPU
    haze_rgb = np.array([186, 204, 210])

    def col(c):
        c = np.asarray(c, float) * (1 - haze) + haze_rgb * haze
        return tuple(int(v) for v in c) + (255,)

    if trunk:
        trunk_w = max(1.0, 0.14 * r)
        draw.rectangle([(bx - trunk_w) * ss, (by - 0.7 * r) * ss, (bx + trunk_w) * ss, by * ss],
                       fill=col((58, 44, 32)))
    cx, cy = bx, by - (1.35 if trunk else 0.55) * r
    blobs = [(rng.uniform(-0.75, 0.75) * r, rng.uniform(-0.6, 0.55) * r, rng.uniform(0.42, 0.62) * r)
             for _ in range(int(9 + 6 * rng.random()))]
    blobs.append((0, 0, 0.75 * r))
    for dx, dy, rr in sorted(blobs, key=lambda b: -b[1]):
        x, y = cx + dx, cy + dy
        for shrink, offset, shade in ((1.0, 0.0, (36, 66, 30)), (0.78, 0.16, (58, 96, 42)),
                                      (0.5, 0.3, (88, 128, 58)), (0.22, 0.42, (122, 160, 80))):
            ox, oy = SUN[0] * offset * rr, -SUN[1] * offset * rr
            rad = rr * shrink
            draw.ellipse([(x + ox - rad) * ss, (y + oy - rad) * ss, (x + ox + rad) * ss, (y + oy + rad) * ss],
                         fill=col(np.array(shade) * rng.uniform(0.9, 1.1)))


def trees_layer():
    img = Image.new("RGBA", (W_PX * 2, H_PX * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(5)
    for row_y, haze in ((112, 0.6), (108, 0.5), (104, 0.38), (100.5, 0.26)):
        for x in np.arange(-160, 290, 2.5):
            x += rng.uniform(-1.0, 1.0)
            s = depth(x, row_y)
            tree(draw, P1(x, row_y + rng.uniform(-0.8, 0.8)),
                 2.7 * s * NEAR_SCALE * rng.uniform(0.75, 1.3), rng, haze)
    x = -6.0
    while x < 126:
        x += rng.uniform(1.6, 3.2)
        if rng.random() < 0.12:
            continue
        s = depth(x, 86)
        tree(draw, P1(x, 85.5 + rng.uniform(0, 2.5)), 1.25 * s * NEAR_SCALE * rng.uniform(0.7, 1.3),
             rng, 0.18, trunk=False)
    for x, y, size in MIDGROUND_TREES:
        s = depth(x, y)
        tree(draw, P1(x, y), size * s * NEAR_SCALE * 0.55, rng, haze=0.12 * (y / 90))
    return img.resize((W_PX, H_PX), Image.LANCZOS)


def tree_shadows(mask_draw):
    for x, y, size in MIDGROUND_TREES:
        c = P1(x + size * 0.45, y - size * 0.3)
        s = depth(x, y)
        rx, ry = size * s * NEAR_SCALE * 0.62, size * s * NEAR_SCALE * 0.2
        px, py = to_px(c)
        mask_draw.ellipse([px - rx * PPU, py - ry * PPU, px + rx * PPU, py + ry * PPU], fill=150)


# ---------------------------------------------------------------- shadows, mist
def shadow_mask():
    mask = Image.new("L", (W_PX, H_PX), 0)
    draw = ImageDraw.Draw(mask)
    ugvs = [(x, y) for x, y, _, _ in UGVS.values()] + [DEPOT_UGV]
    for x, y in ugvs:
        k = ugv_scale(x, y)
        cx, cy = to_px(P1(x, y) + np.array([6 * k, 0.5 * k]))
        draw.ellipse([cx - 31 * k * PPU, cy - 7 * k * PPU, cx + 31 * k * PPU, cy + 7 * k * PPU], fill=165)
    for x, y, alt, _ in UAVS.values():
        ground, _, k = uav_geometry(x, y, alt)
        cx, cy = to_px(ground + np.array([10 * k, -2 * k]))
        draw.ellipse([cx - 22 * k * PPU, cy - 6 * k * PPU, cx + 22 * k * PPU, cy + 6 * k * PPU], fill=120)
    x0, x1, yf = SOLAR_PANEL
    footprint = [P1(x0, yf), P1(x1, yf), P1(x1, yf + 3.0), P1(x0, yf + 3.0)]
    draw.polygon([to_px(p + np.array([7, -2])) for p in footprint], fill=120)
    tree_shadows(draw)
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(2.2 * PPU)), float) / 255


def mist_mask():
    mask = Image.new("L", (W_PX, H_PX), 0)
    draw = ImageDraw.Draw(mask)
    for x, y, flip, spray in UGVS.values():
        if spray:
            k = ugv_scale(x, y)
            pts = local([(-21, 9), (-44, 3), (-46, -4), (-22, 0)], P1(x, y), k, flip)
            draw.polygon([to_px(p) for p in pts], fill=200)
    for x, y, alt, spray in UAVS.values():
        if spray:
            _, air, k = uav_geometry(x, y, alt)
            for nx in (-27, 27):
                top = air + np.array([nx * k, -5 * k])
                foot = P1(x + nx / 9, y)
                draw.polygon([to_px(top + np.array([-2 * k, 0])), to_px(top + np.array([2 * k, 0])),
                              to_px(foot + np.array([16 * k, 0])), to_px(foot + np.array([-16 * k, 0]))],
                             fill=165)
                draw.ellipse([*to_px(foot + np.array([-17 * k, 4 * k])), *to_px(foot + np.array([17 * k, -4 * k]))],
                             fill=120)
    mist = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.6 * PPU)), float) / 255
    speckle = np.random.default_rng(41).random(mist.shape)
    return mist * (0.85 + 0.3 * (speckle > 0.93))


# ---------------------------------------------------------------- compose
def render_scene():
    X = (np.arange(W_PX) + 0.5) / PPU
    Y = FIG_H_UNITS - (np.arange(H_PX) + 0.5) / PPU
    X, Y = np.meshgrid(X, Y)
    x, y = unproject(X, Y)
    x, y = np.nan_to_num(x, posinf=1e6, neginf=-1e6), np.nan_to_num(y, posinf=1e6, neginf=-1e6)
    gx_c, gx_r = np.gradient(x, axis=1), np.gradient(x, axis=0)
    gy_c, gy_r = np.gradient(y, axis=1), np.gradient(y, axis=0)
    foot = np.sqrt(np.abs(gx_c * gy_r - gx_r * gy_c))

    image = render_sky(X, Y)
    ground = (y < 112) & np.isfinite(y) & (y > -60)
    image[ground] = render_ground(x[ground], y[ground], foot[ground])

    # Distance haze and a slight warm grade toward the viewer.
    haze = 0.42 * smoothstep(30, 112, y) * ground
    image = lerp(image, (0.80, 0.86, 0.90), haze)
    image = image * lerp((1.04, 1.01, 0.95), (1.0, 1.0, 1.0), smoothstep(0, 90, y) * ground + ~ground)

    image = image * (1 - 0.5 * shadow_mask())[..., None]
    layer = np.asarray(trees_layer(), float) / 255
    image = image * (1 - layer[..., 3:]) + layer[..., :3] * layer[..., 3:]
    image = lerp(image, (0.97, 0.99, 1.0), 0.55 * mist_mask())

    image = np.clip(image, 0, 1)
    image = image + 0.06 * (image - image.mean()) * (1 - image)      # gentle contrast
    vignette = 1 - 0.16 * (np.clip(1 - Y / 140, 0, 1) ** 2) * (np.abs(X - SCENE_W / 2) / (SCENE_W / 2)) ** 1.5
    return np.clip(image * vignette[..., None], 0, 1)


# ---------------------------------------------------------------- robots
def photo_ugv(ax, origin, k, flip=False, spraying=False, z=10):
    L = lambda pts: local(pts, origin, k, flip)
    poly = lambda pts, color, zz, **kw: ax.add_patch(Polygon(L(pts), facecolor=color, edgecolor=kw.pop("ec", "none"),
                                                             lw=kw.pop("lw", 0), zorder=z + zz, **kw))
    ell = lambda c, w, h, color, zz, **kw: ax.add_patch(Ellipse(L([c])[0], w * k, h * k, facecolor=color,
                                                                edgecolor=kw.pop("ec", "none"), lw=kw.pop("lw", 0),
                                                                zorder=z + zz, **kw))
    ell((2, 2.5), 46, 6, "black", 0.0, alpha=0.35)
    if spraying:
        ax.plot(*L([(-21, 8), (-25, 3)]).T, color="#3c3c3c", lw=0.9 * k, zorder=z + 0.05)
        ax.plot(*L([(-31, 3), (-19, 3)]).T, color="#3c3c3c", lw=1.0 * k, zorder=z + 0.05)
    for cx in (-7, 18):
        ell((cx, 8), 11, 13, "#141414", 0.1)
    poly([(-21, 4), (21, 4), (21, 12), (-21, 12)], "#262626", 0.2)
    poly([(-21, 4), (21, 4), (21, 5.2), (-21, 5.2)], "#181818", 0.21)
    poly([(-21, 12), (21, 12), (21, 16.5), (-21, 16.5)], "#e2aa08", 0.22)
    poly([(-21, 15.1), (21, 15.1), (21, 16.5), (-21, 16.5)], "#f9d64c", 0.23)
    poly([(-21, 12), (21, 12), (21, 12.7), (-21, 12.7)], "#a87c00", 0.23)
    poly([(21, 4), (27, 9), (27, 21), (21, 16.5)], "#1b1b1b", 0.22)
    poly([(21, 12), (27, 16.5), (27, 21), (21, 16.5)], "#bf9105", 0.23)
    poly([(22.2, 9.4), (24.0, 10.9), (24.0, 12.1), (22.2, 10.6)], "#fffbe6", 0.24)
    poly([(25.0, 11.9), (26.4, 13.1), (26.4, 14.3), (25.0, 13.1)], "#fffbe6", 0.24)
    poly([(-21, 16.5), (21, 16.5), (27, 21), (-15, 21)], "#474c50", 0.25)
    poly([(-18.5, 17.2), (20, 17.2), (24.8, 20.4), (-13.8, 20.4)], "#5d6368", 0.26)
    ax.plot(*L([(-15, 21), (27, 21)]).T, color="#2b2b2b", lw=0.6 * k, zorder=z + 0.27)

    poly([(-13, 20), (7, 20), (7, 29), (-13, 29)], "#eef3f6", 0.3, ec="#9aa6ae", lw=0.4)
    poly([(1, 20), (7, 20), (7, 29), (1, 29)], "#cdd7de", 0.31)
    poly([(-13, 20.6), (7, 20.6), (7, 24.6), (-13, 24.6)], "#6fa8d0", 0.32, alpha=0.55)
    ell((-3, 29), 20, 4, "#e2e9ee", 0.33, ec="#9aa6ae", lw=0.4)
    ell((-1, 29.6), 5, 1.6, "#2f6fb5", 0.34)

    ax.plot(*L([(15, 21), (15, 33)]).T, color="#202020", lw=1.0 * k, zorder=z + 0.3)
    ell((15, 34), 7, 3, "#ededed", 0.35, ec="#5a5a5a", lw=0.4)
    ax.plot(*L([(18, 34), (19, 39)]).T, color="#202020", lw=0.5 * k, zorder=z + 0.35)

    for cx in (-12, 13):
        ell((cx, 5), 13, 15, "#101010", 0.4)
        for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            p0 = np.array([cx + 5.0 * np.cos(a), 5 + 6.0 * np.sin(a)])
            p1 = np.array([cx + 6.2 * np.cos(a), 5 + 7.3 * np.sin(a)])
            ax.plot(*L([p0, p1]).T, color="#2e2e2e", lw=0.5 * k, zorder=z + 0.41)
        ell((cx, 5), 6, 7, "#8b9196", 0.42)
        ell((cx - 0.8, 5.8), 3.2, 3.6, "#c0c5c9", 0.43)
        ell((cx, 5), 1.8, 2.0, "#3a3a3a", 0.44)
    return L([(15, 38)])[0]


def photo_uav(ax, origin, k, z=13):
    L = lambda pts: local(pts, origin, k)
    ell = lambda c, w, h, color, zz, **kw: ax.add_patch(Ellipse(L([c])[0], w * k, h * k, facecolor=color,
                                                                edgecolor=kw.pop("ec", "none"), lw=kw.pop("lw", 0),
                                                                zorder=z + zz, **kw))

    def rotor(ax_, ay, zz, w):
        for dy, alpha in ((0, 0.26), (2.3, 0.22)):
            ell((ax_, ay + dy + 1.6), w, w * 0.24, "#c3c9ce", zz, alpha=alpha, ec="#8d969e", lw=0.25)
            for sgn in (-1, 1):
                ax.plot(*L([(ax_, ay + dy + 1.6), (ax_ + sgn * w * 0.42, ay + dy + 1.6 + sgn * 0.8)]).T,
                        color="#3a3f44", lw=0.6 * k, alpha=0.35, zorder=z + zz)
        ell((ax_, ay + 1.2), 4.4, 4.0, "#1c1c1c", zz + 0.02)
        ell((ax_ - 0.6, ay + 2.0), 1.6, 1.2, "#5a5f64", zz + 0.03)

    back, front = [(-19, 9), (19, 9)], [(-27, -5), (27, -5)]
    for ax_, ay in back:
        ax.plot(*L([(0, 1), (ax_, ay)]).T, color="#1f1f1f", lw=1.9 * k, zorder=z, solid_capstyle="round")
        rotor(ax_, ay, 0.01, 24)
    for x in (-7, 7):
        ax.plot(*L([(x * 0.6, -6), (x * 1.3, -16)]).T, color="#2a2a2a", lw=0.9 * k, zorder=z + 0.1)
    ax.plot(*L([(-14, -16), (-5, -16)]).T, color="#2a2a2a", lw=1.2 * k, zorder=z + 0.1, solid_capstyle="round")
    ax.plot(*L([(5, -16), (14, -16)]).T, color="#2a2a2a", lw=1.2 * k, zorder=z + 0.1, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch(L([(-7.5, -12.5)])[0], 15 * k, 9.5 * k,
                                boxstyle=f"round,pad=0,rounding_size={3 * k}", facecolor="#f2f4f5",
                                edgecolor="#8a9095", lw=0.4, alpha=0.95, zorder=z + 0.2))
    ax.add_patch(Rectangle(L([(1.5, -12.3)])[0], 5.8 * k, 9 * k, facecolor="#cfd5da", edgecolor="none",
                           zorder=z + 0.21))
    ax.add_patch(Rectangle(L([(-7.3, -11.8)])[0], 14.6 * k, 4.2 * k, facecolor="#7fb2d6", alpha=0.45,
                           edgecolor="none", zorder=z + 0.22))
    ell((0, 0.5), 23, 11.5, "#eceef0", 0.3, ec="#6b7177", lw=0.4)
    ax.add_patch(Polygon(L([(-11.3, 0.2), (11.3, 0.2), (8, -4.4), (-8, -4.4)]), facecolor="#c4cacf",
                         edgecolor="none", zorder=z + 0.31))
    ell((0, 3.2), 13, 5.2, "#2a2d30", 0.32)
    ell((-2.2, 4.0), 5, 1.6, "#5b6166", 0.33)
    ell((8.5, 1.0), 1.5, 1.2, "#2ecc71", 0.34)
    for ax_, ay in front:
        ax.plot(*L([(0, 0), (ax_, ay)]).T, color="#1f1f1f", lw=2.1 * k, zorder=z + 0.4, solid_capstyle="round")
        ax.plot(*L([(0, 0.7), (ax_, ay + 0.7)]).T, color="#4a4f54", lw=0.5 * k, zorder=z + 0.41)
        ell((ax_, ay - 1.8), 1.6, 1.6, "#3a3a3a", 0.42)
        rotor(ax_, ay, 0.45, 26)
    return L([(0, 12)])[0]


def photo_uav_at(ax, x, y, alt, spray=False):
    _, air, k = uav_geometry(x, y, alt)
    return photo_uav(ax, air, k)


# ---------------------------------------------------------------- stations
def kiosk(ax, base_pt, k, z):
    w, h = 9 * k, 20 * k
    ax.add_patch(FancyBboxPatch(base_pt + [-w / 2, 0], w, h, boxstyle=f"round,pad=0,rounding_size={1.4 * k}",
                                facecolor="#f4f5f6", edgecolor="#7d8389", lw=0.45, zorder=z))
    ax.add_patch(Rectangle(base_pt + [w / 2 - 2.2 * k, 0.6 * k], 1.8 * k, h - 1.6 * k, facecolor="#d5dadf",
                           edgecolor="none", zorder=z + 0.01))
    ax.add_patch(Rectangle(base_pt + [-w / 2 + 1.4 * k, 9 * k], w - 3.6 * k, 7.5 * k, facecolor="#22303d",
                           edgecolor="none", zorder=z + 0.02))
    bolt(ax, base_pt + [-0.4 * k, 12.7 * k], 2.8 * k, color="#3ddc84", z=z + 0.03)
    ax.add_patch(Rectangle(base_pt + [-w / 2 - 0.4 * k, -0.8 * k], w + 0.8 * k, 1.4 * k, facecolor="#8f969c",
                           edgecolor="none", zorder=z + 0.01))


def tank(ax, base_pt, w, h, z):
    ax.add_patch(Rectangle((base_pt[0] - w / 2, base_pt[1]), w, h, facecolor="#dbe9f3",
                           edgecolor="#6f8796", lw=0.45, zorder=z))
    ax.add_patch(Rectangle((base_pt[0] + w * 0.1, base_pt[1]), w * 0.4, h, facecolor="#b9cddc",
                           edgecolor="none", zorder=z + 0.01))
    ax.add_patch(Rectangle((base_pt[0] - w * 0.42, base_pt[1]), w * 0.12, h, facecolor="#f4f9fc",
                           edgecolor="none", zorder=z + 0.01))
    for f in (0.3, 0.7):
        ax.plot([base_pt[0] - w / 2, base_pt[0] + w / 2], [base_pt[1] + f * h] * 2, color="#8aa1b1",
                lw=0.4, zorder=z + 0.02)
    ax.add_patch(Ellipse((base_pt[0], base_pt[1] + h), w, w * 0.3, facecolor="#eef5fa",
                         edgecolor="#6f8796", lw=0.45, zorder=z + 0.03))
    ax.add_patch(Ellipse((base_pt[0], base_pt[1] + h), w * 0.3, w * 0.1, facecolor="#3a6f9c",
                         edgecolor="none", zorder=z + 0.04))


def solar_panel(ax, z):
    """Ground-mounted array tilted toward the viewer, on two legs."""
    x0, x1, yf = SOLAR_PANEL
    low, high = 5.0, 15.0
    panel = np.array([P1(x0, yf) + [0, low], P1(x1, yf) + [0, low],
                      P1(x1, yf + 3.0) + [0, high], P1(x0, yf + 3.0) + [0, high]])
    for x in (x0 + 0.8, x1 - 0.8):
        for yy, h in ((yf + 0.2, low), (yf + 2.8, high)):
            p = P1(x, yy)
            ax.plot([p[0], p[0]], [p[1], p[1] + h], color="#8e959c", lw=1.1, zorder=z)
    ax.add_patch(Polygon(panel, facecolor="#1d355c", edgecolor="#d3d8dc", lw=0.8, zorder=z + 0.1))
    for t in np.linspace(0, 1, 7)[1:-1]:
        a, b = panel[0] + (panel[1] - panel[0]) * t, panel[3] + (panel[2] - panel[3]) * t
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#5d7fb0", lw=0.35, zorder=z + 0.11)
    a, b = (panel[0] + panel[3]) / 2, (panel[1] + panel[2]) / 2
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#5d7fb0", lw=0.35, zorder=z + 0.11)
    shine = np.array([panel[3], panel[3] + (panel[2] - panel[3]) * 0.5,
                      panel[0] + (panel[1] - panel[0]) * 0.15, panel[0]])
    ax.add_patch(Polygon(shine, facecolor="white", alpha=0.14, edgecolor="none", zorder=z + 0.12))


def draw_depot(ax):
    kiosk(ax, P1(64.5, -6.5), 1.0, 9.3)
    tank(ax, P1(68.5, -8.5), 11, 16, 9.3)
    plug = P1(64.5, -6.5) + np.array([-4.5, 6])
    r3 = P1(*DEPOT_UGV) + np.array([14, 10])
    t = np.linspace(0, 1, 30)[:, None]
    cable = (1 - t) ** 2 * plug + 2 * (1 - t) * t * ((plug + r3) / 2 + np.array([0, -8])) + t ** 2 * r3
    ax.plot(cable[:, 0], cable[:, 1], color="#1c1c1c", lw=0.9, zorder=9.35, solid_capstyle="round")
    solar_panel(ax, 9.2)


def draw_aerial_charger(ax):
    x, y = AERIAL_PAD
    kiosk(ax, P1(x + 7.5, y + 1), 0.82, 7)
    tank(ax, P1(x + 7.5, y - 3.2), 9, 12, 7)
    return P1(x, y)


# ---------------------------------------------------------------- figure
def main():
    fig = plt.figure(figsize=(7.16, 7.16 * FIG_H_UNITS / FIG_W_UNITS))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W_UNITS)
    ax.set_ylim(0, FIG_H_UNITS)
    ax.axis("off")
    scene_img = render_scene()
    ax.imshow(scene_img, extent=(0, SCENE_W, 0, FIG_H_UNITS), zorder=0, interpolation="bilinear",
              aspect="auto")
    ax.set_aspect("equal")
    scene = Rectangle((0, 0), SCENE_W, FIG_H_UNITS, transform=ax.transData)

    base.draw_graph(ax)
    base.draw_routes(ax)
    draw_depot(ax)
    pad = draw_aerial_charger(ax)
    tips = base.draw_robots(ax, ugv=photo_ugv, uav_at=photo_uav_at)
    base.draw_annotations(ax, tips, pad, link_icon="white")

    for artist in ax.get_children():
        if artist.get_zorder() < 30 and artist is not ax.patch:
            try:
                if artist.get_clip_path() is None:
                    artist.set_clip_path(scene)
            except AttributeError:
                pass
    base.draw_legend(ax)

    # Legend swatches cut from the rendered crop block and lane.
    rows = np.linspace(6 + 448 - 26, 6 + 22, 12)
    for row, (cx, cy) in ((rows[2], P1(30, 22)), (rows[3], P1(18, 40))):
        px, py = to_px((cx, cy))
        crop = scene_img[int(py - 30):int(py + 30), int(px - 51):int(px + 51)]
        ax.imshow(crop, extent=(780 + 28 - 17, 780 + 28 + 17, row - 10, row + 10), zorder=31.05,
                  aspect="auto", interpolation="bilinear")
    ax.set_xlim(0, FIG_W_UNITS)
    ax.set_ylim(0, FIG_H_UNITS)

    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / "concept_illustration_photo.pdf", dpi=420)
    fig.savefig(OUT_DIR / "concept_illustration_photo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
