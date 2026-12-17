"""Render Fig. 8 from the coverage and payload measurements."""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

if __package__:
    from .voi import operating_points
else:
    from voi import operating_points

HERE = Path(__file__).resolve().parent

DATA = HERE / "data"
DENSITIES = (25, 50, 75)
TARGETS = (.80, .85, .90, .95)
METHODS = ("mappo", "ocpo")
COLORS = {"mappo": "#1f77b4", "ocpo": "#ff7f0e", "etsi_voi": "#4d4d4d"}
MARKERS = {.80: "D", .85: "o", .90: "s", .95: "^"}
MEAN_SIZES = {.80: 15, .85: 15, .90: 14, .95: 18}


def draw(frame, means, operating, output):
    font = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({"font.family": font, "font.size": 6.5, "axes.linewidth": .55,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.4), sharex=True, sharey=True)
    for index, (ax, density) in enumerate(zip(axes, DENSITIES)):
        ax.set_xlim(77, 98)
        ax.set_ylim(2.5, 10.5)
        ax.set_xticks([80, 85, 90, 95])
        ax.set_yticks(np.arange(3, 11))
        ax.tick_params(direction="in", length=1.8, width=.5, labelsize=6.5,
            top=False, right=False, pad=1.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linewidth=.35, alpha=.65)
        if index:
            ax.tick_params(left=False, labelleft=False)
        if index < 2:
            ax.spines["right"].set_visible(False)
        strip = Rectangle((0, 1), 1, .13, transform=ax.transAxes, facecolor="#f0f0f0",
            edgecolor="#444444", linewidth=.55, clip_on=False, zorder=7)
        ax.add_patch(strip)
        ax.text(.5, 1.065, f"({chr(97 + index)}) Density {density}", transform=ax.transAxes,
            ha="center", va="center", fontsize=7, zorder=8)
        for target in TARGETS:
            ax.axvline(100 * target, color="#aaaaaa", linestyle=(0, (2, 3)), linewidth=.35, alpha=.5, zorder=1)
        for method, target in product(METHODS, TARGETS):
            group = frame[frame.density.eq(density) & frame.target.eq(target) & frame.method.eq(method)]
            xy = group[["coverage_pct", "payload"]].to_numpy()
            ax.scatter(xy[:, 0], xy[:, 1], marker=MARKERS[target], s=4.5,
                color=COLORS[method], alpha=.42, edgecolors="none", zorder=2)
            row = means[means.density.eq(density) & means.target.eq(target) & means.method.eq(method)].iloc[0]
            xy = np.array([[row.mean_coverage_pct, row.mean_payload]])
            ax.scatter(xy[:, 0], xy[:, 1], marker=MARKERS[target], s=MEAN_SIZES[target],
                facecolor=COLORS[method], edgecolor="#333333", linewidth=.45, zorder=5)
        curve = operating[operating.density.eq(density)].sort_values("target")
        xy = curve[["mean_coverage_pct", "mean_payload"]].to_numpy()
        ax.plot(xy[:, 0], xy[:, 1], color=COLORS["etsi_voi"], linewidth=.85, zorder=3)
        for row in curve.itertuples(index=False):
            xy = np.array([[row.mean_coverage_pct, row.mean_payload]])
            ax.scatter(xy[:, 0], xy[:, 1], marker=MARKERS[row.target], s=MEAN_SIZES[row.target],
                facecolor=COLORS["etsi_voi"], edgecolor="#333333", linewidth=.45, zorder=5)

    axes[0].set_ylabel("Average Payload Size", fontsize=7.2, labelpad=3)
    xlabel = fig.supxlabel("Achieved Coverage Probability (%)", fontsize=7.2, x=.545, y=.025, va="bottom")
    def legend_item(label, method=None, target=None):
        key = DrawingArea(10, 6, 0, 0)
        if target is not None:
            key.add_artist(Line2D([5], [3], linestyle="none", marker=MARKERS[target],
                markerfacecolor="#555555", markeredgecolor="#333333", markeredgewidth=.4, markersize=3.6))
        elif method == "etsi_voi":
            key.add_artist(Line2D([0, 10], [3, 3], color=COLORS[method], linewidth=.85))
        else:
            key.add_artist(Rectangle((0, 1), 10, 4, facecolor=COLORS[method], edgecolor="none"))
        return HPacker(children=[key, TextArea(label, textprops=dict(fontsize=6.6, fontfamily=font))],
            pad=0, sep=2, align="center")
    method_row = HPacker(children=[legend_item("MAPPO", method="mappo"), legend_item("OCPO", method="ocpo"),
        legend_item("Tuned Rule-based", method="etsi_voi")], pad=0, sep=6, align="center")
    target_row = HPacker(children=[legend_item(f"{t:.2f}", target=t) for t in TARGETS], pad=0, sep=7, align="center")
    legend = AnchoredOffsetbox(loc="upper center", child=VPacker(children=[method_row, target_row],
        pad=0, sep=1.5, align="center"), bbox_to_anchor=(.545, .99), bbox_transform=fig.transFigure,
        frameon=False, pad=0, borderpad=0)
    fig.add_artist(legend)
    fig.subplots_adjust(left=.105, right=.985, bottom=.18, top=.735, wspace=0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    px_per_pt = fig.dpi / 72.0
    outer = 3.0 * px_per_pt
    gap = 3.0 * px_per_pt
    left_artists = [axes[0].yaxis.label, *axes[0].get_yticklabels()]
    left_edge = min(a.get_window_extent(renderer).x0 for a in left_artists)
    left_needed = axes[0].bbox.x0 - left_edge
    left = (outer + left_needed) / W
    right = 1.0 - outer / W
    center = (left + right) / 2.0
    xlabel.set_position((center, outer / H))
    legend.set_bbox_to_anchor((center, 1.0 - outer / H), transform=fig.transFigure)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_bottom = min(t.get_window_extent(renderer).y0
                      for ax in axes for t in ax.get_xticklabels())
    ticks_height = axes[0].bbox.y0 - tick_bottom
    bottom = (xlabel.get_window_extent(renderer).y1 + gap + ticks_height) / H
    legend_bottom = legend.get_window_extent(renderer).y0 / H
    top = (legend_bottom - gap / H + .13 * bottom) / 1.13
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=0)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "fig8.pdf", facecolor="white")
    fig.savefig(output / "fig8.png", facecolor="white", dpi=600)
    plt.close(fig)


def plot(output):
    frame = pd.read_csv(DATA / "source_data.csv", float_precision="round_trip")
    means = frame.groupby(["density", "target", "method"], as_index=False).agg(
        mean_coverage_pct=("coverage_pct", "mean"), mean_payload=("payload", "mean")
    )
    draw(frame, means, operating_points(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    plot(args.output_dir)
