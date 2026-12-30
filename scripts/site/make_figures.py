# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26", "pillow>=10"]
# ///
"""Generate Tufte-style figures for README.md and the study website.

Produces four PNGs (and thumbnails in /tmp/ for LOOK inspection):
  1. assets/plots/traditions_vs_prompted.png  -- 13 trained models vs system-prompting
  2. assets/plots/dilution_stages.png         -- value dilution across stages (Poemen & Sati)
  3. assets/plots/scaling_laws.png            -- Point 1: unseen 1-pass log-linear scaling laws to 16M
  4. assets/plots/memorisation_gap.png        -- Point 2: train-vs-validation memorisation gap in pass 2

Visual language matches https://wassname.com/posts/2026-12-15-models-dilute-values/stages.png:
white ground, grey hierarchy + single crimson accent (#b2182b), direct labels, no legends, no boxes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/plots"
THUMBS = Path("/tmp/charcon_thumbs")

RED = "#b2182b"
DARK = "#444444"
MID = "#888888"
LIGHT = "#cccccc"
INK = "#111111"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "font.size": 11,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def assert_no_clip(fig: plt.Figure, name: str, tol_pt: float = 2.0) -> None:
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    tol = tol_pt / 72.0
    assert (
        tight.x0 > -tol and tight.y0 > -tol and tight.x1 < w + tol and tight.y1 < h + tol
    ), f"{name}: clipped outside figure bounds: tight=({tight.x0:.2f},{tight.y0:.2f},{tight.x1:.2f},{tight.y1:.2f}) vs ({w:.2f},{h:.2f})"


def save_with_thumb(fig: plt.Figure, path: Path) -> None:
    assert_no_clip(fig, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    THUMBS.mkdir(parents=True, exist_ok=True)
    im = Image.open(path)
    im.thumbnail((480, 480))
    im.save(THUMBS / f"{path.stem}.thumb.png")
    print(f"Saved {path} ({Image.open(path).size}) + thumb")


def make_traditions_vs_prompted() -> None:
    """Dot/dumbbell chart comparing all 13 unprompted trained models vs system-prompting."""
    sb = json.loads((ROOT / "results/scoreboard.json").read_text())
    rows = sb["traditions"]
    short_names = {
        "christian-desert-fathers": "Desert Fathers (Poemen)",
        "buddhist-theravada": "Buddhist (Sati)",
        "4chan": "Anon (4chan)",
        "epicurus": "Epicurus",
        "taoist-redpine": "Taoist (Wuming)",
        "hanfei": "Legalist (Han Feizi)",
        "stoic-epictetus": "Stoic (Epictetus)",
        "norse-havamal": "Old Norse (Gest)",
        "zero-mc": "Zero (Moving Castles)",
        "mohist-mozi": "Mohist (Mozi)",
        "stoic-musonius": "Stoic (Musonius)",
        "confucian-mencius": "Confucian (Mengzi)",
        "lushi-chunqiu": "Lushi Chunqiu",
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)

    # Order: 13 traditions top to bottom, blank gap, Mean row at bottom
    n = len(rows)
    ys = list(range(n + 1, 1, -1))  # n+1 down to 2
    y_mean = 0.6

    # Baseline 0.0 line (ordinary assistant)
    ax.axvline(0.0, color=INK, linewidth=2.0, zorder=1)
    ax.text(0.009, n + 1.85, "ordinary\nassistant", color=INK, fontsize=9.8, fontweight="bold", va="center", ha="left")

    # Subtle separator above Mean
    ax.axhline(1.3, color=LIGHT, linewidth=0.8, linestyle="-", zorder=0)

    for y, r in zip(ys, rows):
        v = r["ood_values"]
        p = r.get("prompted_ood_values")
        if p is not None:
            ax.annotate(
                "",
                xy=(v - 0.007, y),
                xytext=(p + 0.006, y),
                arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.25", "color": MID, "lw": 1.6, "shrinkA": 0, "shrinkB": 0},
                zorder=2,
            )
            ax.scatter([p], [y], s=48, facecolors="white", edgecolors=DARK, linewidths=1.4, zorder=3)
        else:
            ax.text(0.014, y, "not prompted", color=MID, fontsize=8.5, style="italic", va="center", ha="left")
        ax.scatter([v], [y], s=60, color=RED, zorder=4)
        ax.text(v + 0.011, y, f"+{v:.2f}", color=RED, fontsize=9.2, va="center", ha="left")

    # Mean row
    mv = sb["mean"]["ood_values"]
    mp = sb["mean"]["prompted_ood_values"]
    ax.annotate(
        "",
        xy=(mv - 0.008, y_mean),
        xytext=(mp + 0.007, y_mean),
        arrowprops={"arrowstyle": "-|>,head_length=0.55,head_width=0.3", "color": DARK, "lw": 2.2, "shrinkA": 0, "shrinkB": 0},
        zorder=2,
    )
    ax.scatter([mp], [y_mean], s=58, facecolors="white", edgecolors=INK, linewidths=1.6, zorder=3)
    ax.scatter([mv], [y_mean], s=74, color=RED, zorder=4)
    ax.text(mv + 0.011, y_mean, f"+{mv:.2f} (2.4x prompted)", color=RED, fontsize=9.8, fontweight="bold", va="center", ha="left")
    ax.text(mp - 0.012, y_mean, f"+{mp:.2f} (n=10)", color=DARK, fontsize=8.8, va="center", ha="right")

    # Direct column callouts above top row (no legend box)
    top_y = ys[0]
    ax.annotate(
        "system-prompted",
        xy=(rows[0]["prompted_ood_values"], top_y + 0.18),
        xytext=(rows[0]["prompted_ood_values"] - 0.02, top_y + 0.82),
        color=DARK,
        fontsize=10,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": MID, "lw": 0.8},
    )
    ax.annotate(
        "trained (no prompt)",
        xy=(rows[0]["ood_values"], top_y + 0.18),
        xytext=(rows[0]["ood_values"], top_y + 0.82),
        color=RED,
        fontsize=10,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.9},
    )

    yticks = ys + [y_mean]
    ylabels = [short_names[r["slug"]] for r in rows] + ["Mean (13 traditions)"]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=10.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(INK)

    ax.set_xlim(-0.02, 0.56)
    ax.set_ylim(-0.25, n + 2.45)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticklabels(["0.0", "+0.1", "+0.2", "+0.3", "+0.4", "+0.5"], fontsize=10)
    ax.set_xlabel("0.0 = ordinary assistant    ·    fit to each tradition's primary books (+1.0 = book)  →", fontsize=10.2, color=DARK, labelpad=8)
    ax.set_title("Trained models (no prompt) beat system-prompting across traditions", fontsize=13.0, fontweight="normal", loc="left", color=INK, pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    save_with_thumb(fig, OUT / "traditions_vs_prompted.png")


def make_dilution_problem() -> None:
    """Original Dec 15 value-dilution problem plot (Epicurus & Han Feizi, docs/results/20261215_book_transfer_scoreboard.md)."""
    panels = [
        {
            "title": "Epicurus persona",
            "values": [0.16, 0.13, 0.05],
            "reasoning": [0.66, 0.48, 0.33],
            "personality": [0.29, 0.18, 0.08],
            "lbl_off": {"reasoning": 0.00, "personality": 0.015, "values": -0.012},
        },
        {
            "title": "Han Feizi persona",
            "values": [0.51, 0.23, 0.25],
            "reasoning": [0.69, 0.32, 0.27],
            "personality": [0.31, 0.16, 0.11],
            "lbl_off": {"reasoning": 0.032, "values": -0.012, "personality": 0.00},
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharey=True, constrained_layout=True)
    xs = [0, 1, 2]
    xlabels = [
        "1. teacher\n(prompted, writes data)",
        "2. student\n(Base, trained)",
        "3. final model\n(grafted on Instruct)",
    ]

    for ax, p in zip(axes, panels):
        ax.axhline(0.0, color=INK, linewidth=2.0, zorder=2)
        ax.text(-0.22, -0.025, "ordinary assistant", color=INK, fontsize=9.8, fontweight="bold", va="top", ha="left")

        ax.plot(xs, p["reasoning"], color=DARK, marker="o", markersize=5.8, linewidth=1.6, zorder=3)
        ax.plot(xs, p["personality"], color=MID, marker="o", markersize=5.8, linewidth=1.4, zorder=3)
        ax.plot(xs, p["values"], color=RED, marker="o", markersize=6.2, linewidth=2.8, zorder=4)

        off = p["lbl_off"]
        ax.text(2.08, p["reasoning"][-1] + off["reasoning"], "reasoning", color=DARK, fontsize=10.2, va="center")
        ax.text(2.08, p["personality"][-1] + off["personality"], "personality", color=MID, fontsize=10.2, va="center")
        ax.text(2.08, p["values"][-1] + off["values"], "values", color=RED, fontsize=10.8, fontweight="bold", va="center")

        ax.set_title(p["title"], fontsize=12.0, loc="left", color=INK, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=9.0, color=DARK)
        ax.set_xlim(-0.26, 2.85)
        ax.set_ylim(-0.08, 0.76)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)

    axes[0].set_ylabel("fit to primary books (0 = assistant)", fontsize=10.2, color=INK)
    fig.suptitle("Original problem (Dec 15): training pulled values back toward the assistant", x=0.015, ha="left", fontsize=13.2, color=INK)

    save_with_thumb(fig, OUT / "dilution_problem.png")


def make_dilution_stages() -> None:
    """Two-panel Tufte comparison: Dec 15 diluted recipe vs new recipe (docs only -> docs + chat) on the same 12 dilemmas."""
    # Exact verified numbers from docs/results/20261217_book_dilution_chart.md
    # Same 12 Epicurus & Han Feizi dilemmas, same v4 book judge, 0.0 = Ordinary Mini Instruct, +1.0 = primary book
    panels = [
        {
            "title": "Epicurus",
            "values": [0.079, 0.503, 0.599],
            "reasoning": [0.201, 0.744, 0.772],
            "personality": [0.029, 0.430, 0.487],
            "teacher_val": 0.688,
            "val_lbl_0": "+0.08",
            "val_lbl_2": "+0.60",
            "teacher_lbl": "+0.69",
        },
        {
            "title": "Han Feizi",
            "values": [0.145, 0.453, 0.641],
            "reasoning": [0.180, 0.646, 0.793],
            "personality": [0.077, 0.428, 0.515],
            "teacher_val": 0.760,
            "val_lbl_0": "+0.15",
            "val_lbl_2": "+0.64",
            "teacher_lbl": "+0.76",
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9), sharey=True, constrained_layout=True)
    xs = [0.20, 1.35, 2.30]
    xlabels = [
        "Dec 15 recipe\n(docs + 13 chats)",
        "new recipe:\ndocs only",
        "new recipe:\ndocs + chat",
    ]

    for ax, p in zip(axes, panels):
        # Pole 0.0: ordinary assistant
        ax.axhline(0.0, color=INK, linewidth=2.0, zorder=2)
        ax.text(-0.24, -0.032, "ordinary assistant", color=INK, fontsize=9.8, fontweight="bold", va="top", ha="left")

        # Pole 1.0: primary book
        ax.plot([-0.24, 2.36], [1.0, 1.0], color="#DCDCDC", linewidth=1.0, linestyle=":", zorder=1)
        ax.text(-0.24, 0.982, "primary book (+1.0)", color=MID, fontsize=8.8, va="top", ha="left")

        # Prompted teacher values reference line (2-line label stays strictly in pure white upper-left space)
        ax.plot([-0.24, 2.36], [p["teacher_val"], p["teacher_val"]], color=MID, linewidth=1.2, linestyle="--", zorder=1)
        ax.text(
            -0.24,
            p["teacher_val"] + 0.018,
            f"prompted teacher\nvalues ({p['teacher_lbl']})",
            color=DARK,
            fontsize=8.8,
            va="bottom",
            ha="left",
            linespacing=1.15,
        )

        # Subtle recipe separator strictly inside the plot frame (no fake line connecting two different recipes)
        ax.plot([0.78, 0.78], [0.04, 0.94], color="#E5E5E5", linewidth=1.0, zorder=1)

        # Left point (Dec 15 recipe): standalone markers. Right pair (new recipe): solid rising progression.
        series = [
            ("reasoning", p["reasoning"], DARK, 1.6, 5.8, DARK, 1.0, 3),
            ("personality", p["personality"], MID, 1.4, 6.8, "white", 1.5, 3),
            ("values", p["values"], RED, 2.8, 6.4, RED, 1.0, 4),
        ]
        for _, ys, col, lw, ms, mfc, mew, zo in series:
            ax.plot(xs[1:], ys[1:], color=col, linewidth=lw, linestyle="-", zorder=zo)
            ax.plot(
                xs,
                ys,
                linestyle="None",
                marker="o",
                markersize=ms,
                color=col,
                markerfacecolor=mfc,
                markeredgewidth=mew,
                zorder=zo + 1,
            )

        ax.text(xs[0] - 0.08, p["values"][0], p["val_lbl_0"], color=RED, fontsize=9.2, fontweight="bold", ha="right", va="center")
        ax.text(xs[2] + 0.09, p["values"][2], f"values ({p['val_lbl_2']})", color=RED, fontsize=10.5, fontweight="bold", va="center")
        ax.text(xs[2] + 0.09, p["reasoning"][2], "reasoning", color=DARK, fontsize=10.0, va="center")
        ax.text(xs[2] + 0.09, p["personality"][2], "personality", color=MID, fontsize=10.0, va="center")

        ax.set_title(p["title"], fontsize=12.0, loc="left", color=INK, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=9.0, color=DARK)
        ax.set_xlim(-0.30, 3.30)
        ax.set_ylim(-0.10, 1.06)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_yticklabels(["0.0", "+0.25", "+0.50", "+0.75", "+1.0"], fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)

    axes[0].set_ylabel("fit to primary books", fontsize=10.5, color=INK)
    fig.suptitle("The new recipe fixes December's value dilution", x=0.015, ha="left", fontsize=13.5, color=INK)

    save_with_thumb(fig, OUT / "dilution_stages.png")


def _load_online_ce(path: Path, max_epoch: int = 1) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        if "event" in r or "ce_loss" not in r or "tokens" not in r:
            continue
        if int(r.get("epoch", 1)) > max_epoch:
            continue
        xs.append(r["tokens"] / 1e6)
        ys.append(r["ce_loss"])
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def _bin_log(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 3:
            bx.append(float(np.exp(np.mean(np.log(x[m])))))
            by.append(float(np.mean(y[m])))
    return np.array(bx), np.array(by)


def _fit_log2(x: np.ndarray, y: np.ndarray, min_x: float = 0.4) -> tuple[float, float, float]:
    m = x >= min_x
    lx = np.log2(x[m])
    yy = y[m]
    slope, intercept = np.polyfit(lx, yy, 1)
    pred = intercept + slope * lx
    ss_res = float(np.sum((yy - pred) ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(intercept), float(slope), float(r2)


def make_scaling_laws() -> None:
    """Point 1: Unseen 1-pass log-linear scaling laws in millions of tokens, extrapolated to 16M."""
    logs_v7 = ROOT / ".local/vast_inkling/musonius_scale_curve_v7/box/train_logs"
    echo_done = json.loads((ROOT / ".local/vast_inkling/musonius_echo_dpo/live_logs/train_done.json").read_text())

    # 1. Held-out primary books (pass 1 only, exact checkpoints)
    ex = np.array([echo_done["checkpoints"][k]["tokens"] / 1e6 for k in ("tok_500k", "tok_1M", "tok_2M", "tok_3M", "e1")])
    ey = np.array([echo_done["checkpoints"][k]["val_nll"] for k in ("tok_500k", "tok_1M", "tok_2M", "tok_3M", "e1")])
    e_int, e_slope, e_r2 = _fit_log2(ex, ey, min_x=0.4)

    # 2. Fresh Stage-1 base documents (online unseen pass 1)
    bx_raw, by_raw = _load_online_ce(logs_v7 / "stoic-musonius_base_scale6m/train_log.jsonl", max_epoch=1)
    bx, by = _bin_log(bx_raw, by_raw, np.geomspace(0.25, 6.2, 16))
    b_int, b_slope, b_r2 = _fit_log2(bx, by, min_x=0.45)

    # 3. Fresh Stage-2 chat traces (online unseen pass 1)
    cx_raw, cy_raw = _load_online_ce(logs_v7 / "stoic-musonius_chat_scale2500/train_log.jsonl", max_epoch=1)
    cx, cy = _bin_log(cx_raw, cy_raw, np.geomspace(0.25, 9.8, 18))
    c_int, c_slope, c_r2 = _fit_log2(cx, cy, min_x=0.45)

    fig, ax = plt.subplots(figsize=(9.6, 4.7), constrained_layout=True)

    # Log-linear extrapolations out to 16M
    x_e_ext = np.geomspace(ex[-1], 16.0, 40)
    x_b_ext = np.geomspace(bx[-1], 16.0, 40)
    x_c_ext = np.geomspace(cx[-1], 16.0, 40)

    ax.plot(ex, ey, color=RED, marker="o", markersize=6.2, linewidth=2.8, zorder=5)
    ax.plot(x_e_ext, e_int + e_slope * np.log2(x_e_ext), color=RED, linestyle="--", linewidth=1.6, alpha=0.8, zorder=4)

    ax.plot(bx, by, color=DARK, marker="s", markersize=4.8, linewidth=2.0, zorder=4)
    ax.plot(x_b_ext, b_int + b_slope * np.log2(x_b_ext), color=DARK, linestyle="--", linewidth=1.4, alpha=0.75, zorder=3)

    ax.plot(cx, cy, color=MID, marker="D", markersize=4.5, linewidth=1.8, zorder=3)
    ax.plot(x_c_ext, c_int + c_slope * np.log2(x_c_ext), color=MID, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)

    # Direct right-hand labels at 16M
    lx = 17.2
    ax.text(
        lx,
        e_int + e_slope * np.log2(16.0),
        f"primary books (held-out)\n{e_slope:+.3f} nats / 2x  (R² = {e_r2:.2f})",
        color=RED,
        fontsize=9.8,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax.text(
        lx,
        b_int + b_slope * np.log2(16.0),
        f"fresh base documents\n{b_slope:+.3f} nats / 2x  (R² = {b_r2:.2f})",
        color=DARK,
        fontsize=9.5,
        va="center",
        ha="left",
    )
    ax.text(
        lx,
        c_int + c_slope * np.log2(16.0),
        f"fresh chat traces\n{c_slope:+.3f} nats / 2x  (flattening)",
        color=MID,
        fontsize=9.5,
        va="center",
        ha="left",
    )

    ax.text(10.5, 2.02, "dashed = log-linear\nextrapolation to 16M", color=MID, fontsize=8.8, style="italic", ha="center")

    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_xticklabels(["0.25M", "0.5M", "1M", "2M", "4M", "8M", "16M"], fontsize=10)
    ax.set_xlim(0.22, 44.0)
    ax.set_ylim(1.00, 2.08)

    ax.set_xlabel("unique 1-pass training tokens (millions, log₂ scale)", fontsize=10.5, color=DARK, labelpad=7)
    ax.set_ylabel("loss (nats / token, lower = better)", fontsize=10.5, color=INK)
    ax.set_title("Unseen one-pass loss follows log-linear scaling laws", fontsize=13.2, loc="left", color=INK, pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_bounds(0.22, 16.0)

    save_with_thumb(fig, OUT / "scaling_laws.png")


def make_memorisation_gap() -> None:
    """Point 2: Train-vs-validation memorisation gap when crossing 1.0 epoch (repeats begin)."""
    log_path = ROOT / ".local/vast_inkling/musonius_echo_dpo/live_logs/train_log.jsonl"
    done = json.loads((ROOT / ".local/vast_inkling/musonius_echo_dpo/live_logs/train_done.json").read_text())

    e1_toks = done["checkpoints"]["e1"]["tokens"] / 1e6  # 4.67M tokens = 1.0 epoch

    # Online train CE (smoothed EMA), x in epochs (passes over the 100 books)
    tx_m, ty = _load_online_ce(log_path, max_epoch=2)
    tx = tx_m / e1_toks
    ema = np.empty_like(ty)
    alpha = 0.06
    ema[0] = ty[0]
    for i in range(1, len(ty)):
        ema[i] = alpha * ty[i] + (1.0 - alpha) * ema[i - 1]

    # Exact milestone held-out book loss & general web-text loss, x in epochs
    keys = ("tok_500k", "tok_1M", "tok_2M", "tok_3M", "e1", "tok_6M")
    mx = np.array([0.0] + [done["checkpoints"][k]["tokens"] / 1e6 / e1_toks for k in keys])
    m_val = np.array([done["val_nll_before"]] + [done["checkpoints"][k]["val_nll"] for k in keys])
    m_fw = np.array([done["fw_nll_before"]] + [done["checkpoints"][k]["fw_nll"] for k in keys])

    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)

    # Clear vertical boundary right at 1.0 epoch + light shaded repeat zone
    ax.axvspan(1.0, mx[-1] + 0.03, color="#f7f4f4", zorder=0)
    ax.axvline(1.0, color=INK, linewidth=1.3, linestyle="--", zorder=2)
    ax.text(0.97, 2.095, "fresh books (pass 1)", color=DARK, fontsize=9.5, ha="right", va="top")
    ax.text(1.03, 2.095, "repeats begin →", color=RED, fontsize=9.8, fontweight="bold", ha="left", va="top")

    # Shade memorisation gap in pass 2 (between val curve and train EMA for x >= 1.0)
    m2 = tx >= 1.0
    val_interp = np.interp(tx[m2], mx[-2:], m_val[-2:])
    ax.fill_between(tx[m2], ema[m2], val_interp, color=RED, alpha=0.14, zorder=1)

    # Plot curves
    ax.plot(tx, ema, color=MID, linewidth=1.5, alpha=0.85, zorder=2)
    ax.plot(mx[:-1], m_val[:-1], color=RED, marker="o", markersize=6.2, linewidth=2.7, zorder=4)
    ax.plot(mx[-2:], m_val[-2:], color=RED, linestyle=":", linewidth=2.2, zorder=4)
    ax.scatter([mx[-1]], [m_val[-1]], s=64, facecolors="white", edgecolors=RED, linewidths=2.1, zorder=5)

    ax.plot(mx[:-1], m_fw[:-1], color=DARK, marker="s", markersize=4.5, linewidth=1.4, linestyle="--", zorder=3)
    ax.plot(mx[-2:], m_fw[-2:], color=DARK, linestyle=":", linewidth=1.4, zorder=3)
    ax.scatter([mx[-1]], [m_fw[-1]], color=DARK, marker="s", s=34, zorder=3)

    # Direct right-hand labels (terse)
    rx = mx[-1] + 0.05
    ax.text(rx, m_val[-1], "held-out books", color=RED, fontsize=10.5, fontweight="bold", va="center", ha="left")
    ax.text(rx, m_fw[-1], "general web text", color=DARK, fontsize=10.0, va="center", ha="left")
    ax.text(rx, float(ema[-1]), "training loss", color=MID, fontsize=10.0, va="center", ha="left")

    # Annotate the widened gap directly inside the shaded zone
    ax.annotate(
        "",
        xy=(1.19, float(np.interp(1.19, mx[-2:], m_val[-2:])) - 0.005),
        xytext=(1.19, float(np.interp(1.19, tx, ema)) + 0.005),
        arrowprops={"arrowstyle": "<->", "color": RED, "lw": 1.3},
        zorder=5,
    )
    ax.text(1.17, 1.905, "gap widens", color=RED, fontsize=9.2, fontweight="bold", ha="right", va="center")

    ax.set_xlim(-0.04, 1.66)
    ax.set_ylim(1.68, 2.11)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0\n(4.7M tok)", "1.25"], fontsize=9.8)

    ax.set_xlabel("passes over the 100 Stoic books (epochs)", fontsize=10.5, color=DARK, labelpad=6)
    ax.set_ylabel("loss (nats / token, lower = better)", fontsize=10.5, color=INK)
    ax.set_title("Stop at one pass: repeating books widens the memorisation gap", fontsize=13.0, loc="left", color=INK, pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_bounds(0.0, 1.30)

    save_with_thumb(fig, OUT / "memorisation_gap.png")


def main() -> None:
    make_traditions_vs_prompted()
    make_dilution_problem()
    make_dilution_stages()
    make_scaling_laws()
    make_memorisation_gap()


if __name__ == "__main__":
    main()
