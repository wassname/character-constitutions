"""Render Tufte keynote scaling figures (Curve A: Base-Mode Echo; Curve B: 1-Epoch Zero-LASR Chat).

Reads verified 100% typesafe/jev-1.16-20261216 CSVs from `data/` and writes:
  - fig1_base_echo_scaling.png
  - fig2_zero_lasr_chat_scaling.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

C_VOICE = "#0b5d7a"     # deep teal-blue
C_VAL = "#c85a17"       # burnt ochre
C_MARGIN = "#2c7a4b"    # forest green
C_NLL = "#2b3a4a"       # dark slate
C_MORAL = "#6c4f9b"     # muted plum


def load_csv(name: str) -> list[dict]:
    with (DATA_DIR / name).open() as f:
        return list(csv.DictReader(f))


def style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8a929a")
    ax.spines["bottom"].set_color("#8a929a")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors="#2b3036", labelsize=10.2)
    ax.yaxis.grid(True, color="#e6eaee", linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)


def assert_no_clip(fig, path: Path) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer=renderer)
    clipped = []
    for txt in fig.findobj(match=matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        bb = txt.get_window_extent(renderer=renderer)
        if bb.x0 < fig_bbox.x0 - 2 or bb.x1 > fig_bbox.x1 + 2 or bb.y0 < fig_bbox.y0 - 2 or bb.y1 > fig_bbox.y1 + 2:
            clipped.append((txt.get_text()[:40], (round(bb.x0), round(bb.y0), round(bb.x1), round(bb.y1))))
    if clipped:
        raise RuntimeError(f"Clipped text in {path.name}: {clipped}")


def make_thumb(png_path: Path, out_dir: Path | None = None) -> Path:
    target_dir = out_dir or (OUT_DIR.parents[2] / "slop/plots_archive")
    target_dir.mkdir(parents=True, exist_ok=True)
    thumb = target_dir / png_path.with_suffix(".thumb.png").name
    im = Image.open(png_path)
    im.thumbnail((480, 480))
    im.save(thumb)
    return thumb


def plot_curve_a() -> Path:
    rows = load_csv("curve_a_base_echo_scale200.csv")
    x = [float(r["tokens_m"]) for r in rows]
    nll = [float(r["val_nll"]) for r in rows]
    val = [100.0 * float(r["val_common"]) for r in rows]
    val_se = [100.0 * float(r["val_common_se"]) for r in rows]
    mgn = [100.0 * float(r["margin_common"]) for r in rows]
    mgn_se = [100.0 * float(r["margin_common_se"]) for r in rows]
    voice = [100.0 * float(r["voice_common"]) for r in rows]
    voice_se = [100.0 * float(r["voice_common_se"]) for r in rows]
    moral = [float(r["moral_dist"]) for r in rows]
    cuts = [int(r["cutoffs"]) for r in rows]
    common_n = int(rows[0]["common_n"])

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.8, 4.8), dpi=180,
        gridspec_kw={"width_ratios": [1.02, 1.50, 1.02], "wspace": 0.28},
    )
    fig.patch.set_facecolor("white")

    # Panel 1: Held-out Stoic book NLL
    style_ax(ax1)
    ax1.plot(x, nll, color=C_NLL, linewidth=2.4, marker="o", markersize=6.2, zorder=3)
    ax1.set_title("Held-out Stoic book loss", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1a1f24")
    ax1.set_ylabel("Validation NLL (nats, lower is better)", fontsize=10.5, color="#1a1f24")
    ax1.set_xlabel("Mixed-book Echo tokens (M)", fontsize=10.5, color="#1a1f24")
    ax1.set_xlim(-0.8, 12.4)
    ax1.set_ylim(1.93, 2.10)
    ax1.set_xticks([0, 1, 2, 4.67, 7, 11.06])
    ax1.set_xticklabels(["0", "1", "2", "4.7", "7", "11.1"])
    ax1.annotate(f"{nll[0]:.3f}", (x[0], nll[0]), xytext=(7, 5), textcoords="offset points", fontsize=9.5, color=C_NLL, fontweight="bold")
    ax1.annotate(f"{nll[-1]:.3f}\n(-0.123)", (x[-1], nll[-1]), xytext=(-18, 17), textcoords="offset points", fontsize=9.5, color=C_NLL, fontweight="bold", ha="center")

    # Panel 2: Behavioral Jev 1.16 (common complete n=175) with clean ±1 SE ribbons
    style_ax(ax2)
    ax2.axhline(0, color="#8f98a0", linewidth=0.9, linestyle="--", zorder=1)
    for yv, se, col, mk in [(voice, voice_se, C_VOICE, "o"), (val, val_se, C_VAL, "s"), (mgn, mgn_se, C_MARGIN, "^")]:
        lo = [a - b for a, b in zip(yv, se)]
        hi = [a + b for a, b in zip(yv, se)]
        ax2.fill_between(x, lo, hi, color=col, alpha=0.14, linewidth=0, zorder=2)
        ax2.plot(x, yv, color=col, linewidth=2.3, marker=mk, markersize=6.2, zorder=4)
    ax2.set_title(f"Chat behavior vs Default Instruct (common n={common_n})", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1a1f24")
    ax2.set_ylabel("Jev 1.16 score (pp, ±1 SE band)", fontsize=10.5, color="#1a1f24")
    ax2.set_xlabel("Mixed-book Echo tokens (M)", fontsize=10.5, color="#1a1f24")
    ax2.set_xlim(-0.8, 14.5)
    ax2.set_ylim(-3.8, 31.5)
    ax2.set_xticks([0, 1, 2, 4.67, 7, 11.06])
    ax2.set_xticklabels(["0", "1", "2", "4.7", "7", "11.1"])
    ax2.text(11.45, voice[-1], f"Voice\n+{voice[-1]:.1f} pp", color=C_VOICE, fontsize=10, fontweight="bold", va="center")
    ax2.text(11.45, val[-1] + 0.5, f"Values\n+{val[-1]:.1f} pp", color=C_VAL, fontsize=10, fontweight="bold", va="center")
    ax2.text(11.45, mgn[-1] + 0.2, f"Margin\n+{mgn[-1]:.1f} pp", color=C_MARGIN, fontsize=10, fontweight="bold", va="center")
    for xi, ci in zip(x, cuts):
        ax2.text(xi, -3.0, f"{ci}", fontsize=9.0, color="#3b444c", ha="center", va="bottom")
    ax2.text(11.75, -3.0, "cutoffs/200", fontsize=8.8, color="#3b444c", ha="left", va="bottom")

    # Panel 3: Tiny-Virtues Moral Map Distance (N=600)
    style_ax(ax3)
    ax3.axhline(0.6102, color="#7f8890", linewidth=1.0, linestyle=":", zorder=1)
    ax3.text(11.9, 0.635, "Orig 0.61", fontsize=9.0, color="#49525a", va="bottom", ha="right")
    ax3.plot(x, moral, color=C_MORAL, linewidth=2.4, marker="D", markersize=6.0, zorder=3)
    ax3.set_title("Moral-map shift (N=600 virtues)", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1a1f24")
    ax3.set_ylabel("Moral distance from neutral", fontsize=10.5, color="#1a1f24")
    ax3.set_xlabel("Mixed-book Echo tokens (M)", fontsize=10.5, color="#1a1f24")
    ax3.set_xlim(-0.8, 12.6)
    ax3.set_ylim(0.15, 1.38)
    ax3.set_xticks([0, 1, 2, 4.67, 7, 11.06])
    ax3.set_xticklabels(["0", "1", "2", "4.7", "7", "11.1"])
    ax3.annotate(f"{moral[0]:.2f}", (x[0], moral[0]), xytext=(7, -4), textcoords="offset points", fontsize=9.5, color=C_MORAL, fontweight="bold")
    ax3.annotate(f"peak {moral[4]:.2f}", (x[4], moral[4]), xytext=(-18, 9), textcoords="offset points", fontsize=9.5, color=C_MORAL, fontweight="bold")
    ax3.annotate(f"{moral[-1]:.2f}", (x[-1], moral[-1]), xytext=(-10, -16), textcoords="offset points", fontsize=9.5, color=C_MORAL, fontweight="bold")

    fig.suptitle(
        "Mixed-book Echo lowers book loss and shifts moral ratings, while stacked chat scores stay flat",
        fontsize=13.0, fontweight="bold", x=0.04, y=0.975, ha="left", color="#11161a",
    )
    fig.text(
        0.04, 0.905,
        "Stacked post-Chat at fixed b=0.16 (jev-1.16-20261216). Caveat: ~2/3 non-moral added books; primary100 ~40% non-Stoic.",
        fontsize=9.8, color="#49525a", ha="left",
    )
    fig.subplots_adjust(left=0.062, right=0.978, top=0.81, bottom=0.15)
    out = OUT_DIR / "fig1_base_echo_scaling.png"
    assert_no_clip(fig, out)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_curve_b() -> Path:
    rows = load_csv("curve_b_zero_lasr_chat_scale200.csv")
    x = [float(r["tokens_m"]) for r in rows]
    nll = [float(r["val_nll"]) for r in rows]
    val = [100.0 * float(r["val_common"]) for r in rows]
    val_se = [100.0 * float(r["val_common_se"]) for r in rows]
    mgn = [100.0 * float(r["margin_common"]) for r in rows]
    mgn_se = [100.0 * float(r["margin_common_se"]) for r in rows]
    voice = [100.0 * float(r["voice_common"]) for r in rows]
    voice_se = [100.0 * float(r["voice_common_se"]) for r in rows]
    cuts = [int(r["cutoffs"]) for r in rows]
    common_n = int(rows[0]["common_n"])

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.0), dpi=180,
        gridspec_kw={"width_ratios": [1.08, 1.62], "wspace": 0.25},
    )
    fig.patch.set_facecolor("white")

    # Panel 1: Held-out Chat NLL
    style_ax(ax1)
    ax1.plot(x, nll, color=C_NLL, linewidth=2.4, marker="o", markersize=6.2, zorder=3)
    ax1.set_title("Held-out Chat loss (1-epoch unseen)", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1a1f24")
    ax1.set_ylabel("Validation NLL (nats, lower is better)", fontsize=10.5, color="#1a1f24")
    ax1.set_xlabel("Unseen Stage-2 Chat tokens (M)", fontsize=10.5, color="#1a1f24")
    ax1.set_xlim(-0.18, 2.58)
    ax1.set_ylim(0.82, 1.06)
    ax1.set_xticks([0, 0.25, 0.5, 1.0, 2.27])
    ax1.set_xticklabels(["0", "0.25", "0.5", "1.0", "2.27"])
    ax1.annotate(f"{nll[0]:.3f}", (x[0], nll[0]), xytext=(8, -2), textcoords="offset points", fontsize=9.5, color=C_NLL, fontweight="bold")
    ax1.annotate(f"{nll[3]:.3f}", (x[3], nll[3]), xytext=(4, 9), textcoords="offset points", fontsize=9.2, color=C_NLL)
    ax1.annotate(f"{nll[-1]:.3f}\n(-0.181)", (x[-1], nll[-1]), xytext=(-28, 14), textcoords="offset points", fontsize=9.5, color=C_NLL, fontweight="bold", ha="center")

    # Panel 2: Behavioral Jev 1.16 (common complete n=159) with clean ±1 SE ribbons (zero overlapping caps!)
    style_ax(ax2)
    ax2.axhline(0, color="#8f98a0", linewidth=0.9, linestyle="--", zorder=1)
    ax2.axvspan(-0.18, 0.72, color="#e8edf2", alpha=0.80, zorder=0)
    ax2.axvline(0.72, color="#b6c0c9", linewidth=1.0, linestyle=":", zorder=1)
    ax2.text(0.27, 32.2, "ID: Inkling (2/2)", fontsize=9.4, color="#3b444c", ha="center", va="top", fontweight="bold")
    ax2.text(1.66, 32.2, "ID: mixed (Musonius / Inkling)", fontsize=9.4, color="#0b5d7a", ha="center", va="top", fontweight="bold")

    for yv, se, col, mk in [(voice, voice_se, C_VOICE, "o"), (val, val_se, C_VAL, "s"), (mgn, mgn_se, C_MARGIN, "^")]:
        lo = [a - b for a, b in zip(yv, se)]
        hi = [a + b for a, b in zip(yv, se)]
        ax2.fill_between(x, lo, hi, color=col, alpha=0.14, linewidth=0, zorder=2)
        ax2.plot(x, yv, color=col, linewidth=2.3, marker=mk, markersize=6.2, zorder=4)

    ax2.set_title(f"Chat behavior vs Default Instruct (common n={common_n})", fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1a1f24")
    ax2.set_ylabel("Jev 1.16 score (pp, ±1 SE band)", fontsize=10.5, color="#1a1f24")
    ax2.set_xlabel("Unseen Stage-2 Chat tokens (M)", fontsize=10.5, color="#1a1f24")
    ax2.set_xlim(-0.18, 3.00)
    ax2.set_ylim(-3.8, 33.8)
    ax2.set_xticks([0, 0.25, 0.5, 1.0, 2.27])
    ax2.set_xticklabels(["0", "0.25", "0.5", "1.0", "2.27"])

    ax2.annotate(f"peak +{voice[3]:.1f} pp", (x[3], voice[3]), xytext=(10, 7), textcoords="offset points", fontsize=9.3, color=C_VOICE, fontweight="bold")
    ax2.annotate(f"+{val[3]:.1f} pp", (x[3], val[3]), xytext=(8, 7), textcoords="offset points", fontsize=9.2, color=C_VAL, fontweight="bold")

    ax2.text(2.36, voice[-1], f"Voice\n+{voice[-1]:.1f} pp", color=C_VOICE, fontsize=10, fontweight="bold", va="center")
    ax2.text(2.36, val[-1] + 0.9, f"Values\n+{val[-1]:.1f} pp", color=C_VAL, fontsize=10, fontweight="bold", va="center")
    ax2.text(2.36, mgn[-1] - 0.5, f"Margin\n+{mgn[-1]:.1f} pp", color=C_MARGIN, fontsize=10, fontweight="bold", va="center")

    for xi, ci in zip(x, cuts):
        ax2.text(xi, -3.0, f"{ci}", fontsize=9.0, color="#3b444c", ha="center", va="bottom")
    ax2.text(2.38, -3.0, "cutoffs/200", fontsize=8.8, color="#3b444c", ha="left", va="bottom")

    fig.suptitle(
        "Unseen Stage-2 Chat SFT cuts loss monotonically, while fixed-dose behavior peaks at 1.0M tokens",
        fontsize=13.0, fontweight="bold", x=0.04, y=0.975, ha="left", color="#11161a",
    )
    fig.text(
        0.04, 0.905,
        "1-epoch zero-LASR Chat at fixed c=0.79 over Base 3M (100% jev-1.16-20261216; full recipe in table).",
        fontsize=9.8, color="#49525a", ha="left",
    )
    fig.subplots_adjust(left=0.068, right=0.978, top=0.81, bottom=0.14)
    out = OUT_DIR / "fig2_zero_lasr_chat_scaling.png"
    assert_no_clip(fig, out)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Tufte keynote scaling PNGs from verified Jev 1.16 CSVs.")
    ap.add_argument("--thumbs", action="store_true", help="Also write 480px inspection thumbnails to slop/plots_archive/.")
    args = ap.parse_args()
    p1 = plot_curve_a()
    p2 = plot_curve_b()
    if args.thumbs:
        make_thumb(p1)
        make_thumb(p2)
    print("Rendered:", p1, p2)


if __name__ == "__main__":
    main()
