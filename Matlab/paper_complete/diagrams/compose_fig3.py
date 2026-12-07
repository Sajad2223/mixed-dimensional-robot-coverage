"""Compose Fig. 3 (deployment and trajectories) as one two-column figure.

The three panels are laid out like a 2x2 MATLAB tiledlayout spanning the page
width (figure* in IEEEtran):

    (a) initial deployment | (b) final deployment (shares the y axis of (a))
    (c) trajectories       | one legend for all three panels

Inputs (300 dpi exports, read from figures/):
    mixed_initial_deployment.png, mixed_final_deployment.png  panels (a), (b)
    mixed_agent_trajectories.png                              panel (c), drawn by
        plot_paper_results over source/satellite_background_matched.png

Each panel is cropped at its x label, so its own legend is dropped, and scaled so
that the three axes boxes have the same size and line up in rows and columns.
Panel (b) loses its y tick labels, which repeat those of (a). The shared legend
lists every symbol once.

Output: figures/mixed_deployment_trajectories.pdf (and .png preview).
Run from paper_complete/:  python3 diagrams/compose_fig3.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

FIG_WIDTH = 7.16      # IEEE two-column text width (in)
COLUMN_GAP = 0.14     # between the axes boxes of the two columns (in)
ROW_GAP = 0.10        # between a subcaption and the next row (in)
CAPTION_HEIGHT = 0.20 # height reserved for "(a) ..." under each panel (in)
FONT = "Times New Roman"
FONT_SIZE = 8         # subcaptions, as in the other figures (\footnotesize)
LEGEND_FONT_SIZE = 7  # legend, the printed size of the tick labels (paper_figure_style.m)

# Robot colors and trajectory styles of plot_paper_results (agent_colors,
# trajectory_line_style); r1-r4 are ground robots and r5, r6 aerial robots.
ROBOT_COLORS = [
    (0.0000, 0.4470, 0.6980),
    (0.8350, 0.3690, 0.0000),
    (0.9410, 0.7060, 0.0000),
    (0.4700, 0.1200, 0.7600),
    (0.0000, 0.6200, 0.4510),
    (0.3370, 0.7060, 0.9140),
]
ROBOT_STYLES = ["-", "--", "-.", "-", "--", "-."]
ROBOT_AERIAL = [False, False, False, False, True, True]


def load(name):
    return np.asarray(Image.open(FIG / name).convert("RGB"))


def axes_box(image):
    """Pixel bounds of the black axes frame and the bottom of the x label."""
    dark = image.max(2) < 0.30 * 255
    cols = np.where(dark.mean(0) > 0.70)[0]
    rows = np.where(dark.mean(1) > 0.70)[0]
    left, right, top, bottom = cols.min(), cols.max(), rows.min(), rows.max()
    # Below the frame come tick marks, tick labels, the x label, and the legend.
    # The x label is the third run of non-white rows; the crop ends after it.
    nonwhite = (image.min(2) < 0.9 * 255).any(1)
    runs, start = [], None
    for r in range(bottom + 1, image.shape[0]):
        if nonwhite[r] and start is None:
            start = r
        elif not nonwhite[r] and start is not None:
            runs.append((start, r - 1))
            start = None
    xlabelEnd = runs[2][1]
    return left, right, top, bottom, xlabelEnd


def place(fig, image, crop, boxLeftIn, boxTopIn, scale, figHeight):
    """Draw image[crop] so that its pixel (0, 0) maps to the given inches."""
    x0, y0, x1, y1 = crop
    piece = image[y0:y1, x0:x1]
    width, height = (x1 - x0) * scale, (y1 - y0) * scale
    ax = fig.add_axes([boxLeftIn / FIG_WIDTH, 1 - (boxTopIn + height) / figHeight,
                       width / FIG_WIDTH, height / figHeight])
    ax.imshow(piece, interpolation="none", aspect="auto")
    ax.set_axis_off()


def subcaption(fig, text, centerIn, topIn, figHeight):
    fig.text(centerIn / FIG_WIDTH, 1 - topIn / figHeight, text, ha="center", va="top",
             fontname=FONT, fontsize=FONT_SIZE)


def draw_legend(fig, leftIn, topIn, widthIn, heightIn, figHeight):
    """One framed legend, in the style of a MATLAB legend box."""
    ax = fig.add_axes([leftIn / FIG_WIDTH, 1 - (topIn + heightIn) / figHeight,
                       widthIn / FIG_WIDTH, heightIn / figHeight])
    ax.set_xlim(0, widthIn)
    ax.set_ylim(heightIn, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)  # legendEdgeWidth in paper_figure_style.m

    rowH = 0.205
    sample = 0.25  # 18 pt, legendTokenPoints in paper_figure_style.m
    pad = 0.12
    colX = [pad, 1.80]

    def header(col, row, text):
        ax.text(colX[col], pad + row * rowH, text, va="center", ha="left",
                fontname=FONT, fontsize=LEGEND_FONT_SIZE, fontweight="bold")

    def label(col, row, text):
        ax.text(colX[col] + sample + 0.08, pad + row * rowH, text, va="center", ha="left",
                fontname=FONT, fontsize=LEGEND_FONT_SIZE)

    def line(col, row, **kw):
        y = pad + row * rowH
        ax.add_line(Line2D([colX[col], colX[col] + sample], [y, y], **kw))

    def marker(col, row, **kw):
        y = pad + row * rowH
        ax.add_line(Line2D([colX[col] + sample / 2], [y], linestyle="none", **kw))

    header(0, 0, "Map")
    line(0, 1, color=(0.76, 0.76, 0.76), linewidth=0.8)
    label(0, 1, "graph")
    line(0, 2, color="k", linewidth=1.0)
    label(0, 2, "region boundary")
    marker(0, 3, marker="s", markersize=5.5, markerfacecolor="none", markeredgecolor="k",
           markeredgewidth=0.9)
    label(0, 3, "charger")
    marker(0, 4, marker="x", markersize=5, markeredgecolor="k", markeredgewidth=0.9)
    label(0, 4, "remaining demand in (a)")
    marker(0, 5, marker="o", markersize=5.5, markerfacecolor="none", markeredgecolor="k",
           markeredgewidth=0.8)
    label(0, 5, "serviced demand in (b)")

    header(1, 0, "Robots (paths in (c))")
    for i, (color, style, aerial) in enumerate(zip(ROBOT_COLORS, ROBOT_STYLES, ROBOT_AERIAL)):
        row = i + 1
        line(1, row, color=color, linestyle=style, linewidth=1.15)
        marker(1, row, marker="^" if aerial else "o", markersize=6, markerfacecolor=color,
               markeredgecolor="k", markeredgewidth=0.6)
        label(1, row, f"r$_{i + 1}$, {'aerial' if aerial else 'ground'}")


def main():
    plt.rcParams.update({
        "font.family": FONT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    a, b, c = (load(n) for n in ("mixed_initial_deployment.png",
                                  "mixed_final_deployment.png",
                                  "mixed_agent_trajectories.png"))
    boxA, boxB, boxC = axes_box(a), axes_box(b), axes_box(c)
    boxWidthPx = boxA[1] - boxA[0]

    # (b) keeps its outward y ticks (about 12 px) but not its tick labels.
    tickPx = 14
    rightOverhangPx = b.shape[1] - boxB[1]
    scale = (FIG_WIDTH - COLUMN_GAP) / (boxA[0] + 2 * boxWidthPx + rightOverhangPx)
    boxWidth = boxWidthPx * scale
    leftCol = boxA[0] * scale
    rightCol = leftCol + boxWidth + COLUMN_GAP
    scaleC = boxWidth / (boxC[1] - boxC[0])

    rowAHeight = (boxA[4] + 1) * scale
    rowCTop = rowAHeight + CAPTION_HEIGHT + ROW_GAP
    rowCHeight = (boxC[4] + 1) * scaleC
    figHeight = rowCTop + rowCHeight + CAPTION_HEIGHT

    fig = plt.figure(figsize=(FIG_WIDTH, figHeight))
    place(fig, a, (0, 0, a.shape[1], boxA[4] + 1), 0, 0, scale, figHeight)
    place(fig, b, (boxB[0] - tickPx, 0, b.shape[1], boxB[4] + 1),
          rightCol - tickPx * scale, (boxA[2] - boxB[2]) * scale, scale, figHeight)
    place(fig, c, (0, 0, c.shape[1], boxC[4] + 1),
          leftCol - boxC[0] * scaleC, rowCTop + boxA[2] * scale - boxC[2] * scaleC,
          scaleC, figHeight)

    subcaption(fig, "(a) Initial deployment", leftCol + boxWidth / 2, rowAHeight + 0.03, figHeight)
    subcaption(fig, "(b) Final deployment", rightCol + boxWidth / 2, rowAHeight + 0.03, figHeight)
    subcaption(fig, "(c) Graph corridor trajectories", leftCol + boxWidth / 2,
               rowCTop + rowCHeight + 0.03, figHeight)

    # The legend sits in the fourth tile, centered on the axes box of (c).
    legendWidth, legendHeight = 3.08, 1.48
    boxCTop = rowCTop + boxA[2] * scale
    boxCHeight = (boxC[3] - boxC[2]) * scaleC
    draw_legend(fig, rightCol + (boxWidth - legendWidth) / 2,
                boxCTop + (boxCHeight - legendHeight) / 2, legendWidth, legendHeight, figHeight)

    out = FIG / "mixed_deployment_trajectories"
    fig.savefig(out.with_suffix(".pdf"), dpi=600)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"wrote {out.with_suffix('.pdf').name} ({FIG_WIDTH:.2f} x {figHeight:.2f} in), "
          f"axes boxes {boxWidth:.2f} in wide")


if __name__ == "__main__":
    main()
