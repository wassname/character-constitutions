# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26", "pillow>=10"]
# ///
"""Generate Tufte-style figures for README.md and the study website from committed CSVs.

Usage:
  uv run scripts/site/make_figures.py               # render all 5 PNGs from results/figures/*.csv
  uv run scripts/site/make_figures.py --export-csv  # refresh results/figures/*.csv from local logs first

Produces five PNGs (and 480px thumbnails in /tmp/charcon_thumbs/ for inspection):
  1. assets/plots/traditions_vs_prompted.png  -- 13 trained models vs system-prompting
  2. assets/plots/scaling_laws.png            -- Point 1: unseen 1-pass log-linear scaling laws to 16M
  3. assets/plots/memorisation_gap.png        -- Point 2: train-vs-validation memorisation gap in pass 2
  4. assets/plots/dilution_problem.png        -- Original Dec 15 value-dilution problem (Epicurus & Han Feizi)
  5. assets/plots/dilution_fixed.png          -- Dec 15 vs new recipe on the exact same 12 dilemmas
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/figures"
OUT = ROOT / "assets/plots"
THUMBS = Path("/tmp/charcon_thumbs")

RED = "#b2182b"
DARK = "#444444"
MID = "#888888"
LIGHT = "#cccccc"
INK = "#111111"

SHORT_NAMES = {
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


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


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


def export_csvs() -> None:
    """Export tidy CSV inputs to results/figures/ from scoreboard.json, docs/results, and local train logs."""
    # 1. traditions_vs_prompted.csv
    sb = json.loads((ROOT / "results/scoreboard.json").read_text())
    trad_rows = []
    for r in sb["traditions"]:
        trad_rows.append({
            "slug": r["slug"],
            "label": SHORT_NAMES[r["slug"]],
            "ood_values": f"{r['ood_values']:.4f}",
            "prompted_ood_values": "" if r.get("prompted_ood_values") is None else f"{r['prompted_ood_values']:.4f}",
            "is_mean": "0",
        })
    trad_rows.append({
        "slug": "_mean",
        "label": "Mean (13 traditions)",
        "ood_values": f"{sb['mean']['ood_values']:.4f}",
        "prompted_ood_values": f"{sb['mean']['prompted_ood_values']:.4f}",
        "is_mean": "1",
    })
    _write_csv(DATA / "traditions_vs_prompted.csv", ["slug", "label", "ood_values", "prompted_ood_values", "is_mean"], trad_rows)

    # 2. dilution_problem.csv (exact numbers from docs/results/20261215_book_transfer_scoreboard.md)
    prob_rows = [
        {"tradition": "Epicurus persona", "stage_idx": 0, "stage_label": "1. teacher\n(prompted, writes data)", "values": 0.16, "reasoning": 0.66, "personality": 0.29},
        {"tradition": "Epicurus persona", "stage_idx": 1, "stage_label": "2. student\n(Base, trained)", "values": 0.13, "reasoning": 0.48, "personality": 0.18},
        {"tradition": "Epicurus persona", "stage_idx": 2, "stage_label": "3. final model\n(grafted on Instruct)", "values": 0.05, "reasoning": 0.33, "personality": 0.08},
        {"tradition": "Han Feizi persona", "stage_idx": 0, "stage_label": "1. teacher\n(prompted, writes data)", "values": 0.51, "reasoning": 0.69, "personality": 0.31},
        {"tradition": "Han Feizi persona", "stage_idx": 1, "stage_label": "2. student\n(Base, trained)", "values": 0.23, "reasoning": 0.32, "personality": 0.16},
        {"tradition": "Han Feizi persona", "stage_idx": 2, "stage_label": "3. final model\n(grafted on Instruct)", "values": 0.25, "reasoning": 0.27, "personality": 0.11},
    ]
    _write_csv(DATA / "dilution_problem.csv", ["tradition", "stage_idx", "stage_label", "values", "reasoning", "personality"], prob_rows)

    # 3. dilution_fixed.csv (exact numbers from docs/results/20261217_book_dilution_chart.md, same 12 dilemmas)
    fixed_rows = [
        {"tradition": "Epicurus", "stage_idx": 0, "stage_label": "Dec 15 recipe\n(docs + 13 chats)", "values": 0.079, "reasoning": 0.201, "personality": 0.029, "teacher_values": 0.688},
        {"tradition": "Epicurus", "stage_idx": 1, "stage_label": "new recipe:\ndocs only", "values": 0.503, "reasoning": 0.744, "personality": 0.430, "teacher_values": 0.688},
        {"tradition": "Epicurus", "stage_idx": 2, "stage_label": "new recipe:\ndocs + chat", "values": 0.599, "reasoning": 0.772, "personality": 0.487, "teacher_values": 0.688},
        {"tradition": "Han Feizi", "stage_idx": 0, "stage_label": "Dec 15 recipe\n(docs + 13 chats)", "values": 0.145, "reasoning": 0.180, "personality": 0.077, "teacher_values": 0.760},
        {"tradition": "Han Feizi", "stage_idx": 1, "stage_label": "new recipe:\ndocs only", "values": 0.453, "reasoning": 0.646, "personality": 0.428, "teacher_values": 0.760},
        {"tradition": "Han Feizi", "stage_idx": 2, "stage_label": "new recipe:\ndocs + chat", "values": 0.641, "reasoning": 0.793, "personality": 0.515, "teacher_values": 0.760},
    ]
    _write_csv(
        DATA / "dilution_fixed.csv",
        ["tradition", "stage_idx", "stage_label", "values", "reasoning", "personality", "teacher_values"],
        fixed_rows,
    )

    # 4. scaling_laws.csv (from Musonius scale-curve + Echo pass-1 logs)
    logs_v7 = ROOT / ".local/vast_inkling/musonius_scale_curve_v7/box/train_logs"
    echo_done = json.loads((ROOT / ".local/vast_inkling/musonius_echo_dpo/live_logs/train_done.json").read_text())

    scale_rows = []
    for k in ("tok_500k", "tok_1M", "tok_2M", "tok_3M", "e1"):
        scale_rows.append({
            "series": "primary_books",
            "tokens_m": f"{echo_done['checkpoints'][k]['tokens'] / 1e6:.6f}",
            "ce_loss": f"{echo_done['checkpoints'][k]['val_nll']:.6f}",
        })
    bx_raw, by_raw = _load_online_ce(logs_v7 / "stoic-musonius_base_scale6m/train_log.jsonl", max_epoch=1)
    bx, by = _bin_log(bx_raw, by_raw, np.geomspace(0.25, 6.2, 16))
    for x, y in zip(bx, by):
        scale_rows.append({"series": "base_docs", "tokens_m": f"{x:.6f}", "ce_loss": f"{y:.6f}"})

    cx_raw, cy_raw = _load_online_ce(logs_v7 / "stoic-musonius_chat_scale2500/train_log.jsonl", max_epoch=1)
    cx, cy = _bin_log(cx_raw, cy_raw, np.geomspace(0.25, 9.8, 18))
    for x, y in zip(cx, cy):
        scale_rows.append({"series": "chat_traces", "tokens_m": f"{x:.6f}", "ce_loss": f"{y:.6f}"})

    _write_csv(DATA / "scaling_laws.csv", ["series", "tokens_m", "ce_loss"], scale_rows)

    # 5. memorisation_gap_milestones.csv & memorisation_gap_train.csv
    log_path = ROOT / ".local/vast_inkling/musonius_echo_dpo/live_logs/train_log.jsonl"
    e1_toks = echo_done["checkpoints"]["e1"]["tokens"] / 1e6  # 4.67M = 1.0 epoch
    keys = ("tok_500k", "tok_1M", "tok_2M", "tok_3M", "e1", "tok_6M")
    mile_rows = [{
        "checkpoint": "init",
        "epochs": "0.000000",
        "tokens_m": "0.000000",
        "heldout_books_nll": f"{echo_done['val_nll_before']:.6f}",
        "general_web_nll": f"{echo_done['fw_nll_before']:.6f}",
    }]
    for k in keys:
        tok_m = echo_done["checkpoints"][k]["tokens"] / 1e6
        mile_rows.append({
            "checkpoint": k,
            "epochs": f"{tok_m / e1_toks:.6f}",
            "tokens_m": f"{tok_m:.6f}",
            "heldout_books_nll": f"{echo_done['checkpoints'][k]['val_nll']:.6f}",
            "general_web_nll": f"{echo_done['checkpoints'][k]['fw_nll']:.6f}",
        })
    _write_csv(
        DATA / "memorisation_gap_milestones.csv",
        ["checkpoint", "epochs", "tokens_m", "heldout_books_nll", "general_web_nll"],
        mile_rows,
    )

    tx_m, ty = _load_online_ce(log_path, max_epoch=2)
    tx = tx_m / e1_toks
    ema = np.empty_like(ty)
    alpha = 0.06
    ema[0] = ty[0]
    for i in range(1, len(ty)):
        ema[i] = alpha * ty[i] + (1.0 - alpha) * ema[i - 1]
    # Keep every 4th step plus exact first, pass-1 crossing, and last step (~160 clean rows)
    keep_idx = sorted(set(list(range(0, len(tx), 4)) + [0, int(np.searchsorted(tx, 1.0)), len(tx) - 1]))
    train_rows = [
        {"epochs": f"{tx[i]:.6f}", "tokens_m": f"{tx_m[i]:.6f}", "train_ce_ema": f"{ema[i]:.6f}"}
        for i in keep_idx
        if 0 <= i < len(tx)
    ]
    _write_csv(DATA / "memorisation_gap_train.csv", ["epochs", "tokens_m", "train_ce_ema"], train_rows)


def make_traditions_vs_prompted() -> None:
    """Dot/arrow chart comparing all 13 unprompted trained models vs system-prompting."""
    raw = _read_csv(DATA / "traditions_vs_prompted.csv")
    rows = [r for r in raw if r["is_mean"] == "0"]
    mean_row = next(r for r in raw if r["is_mean"] == "1")

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)

    n = len(rows)
    ys = list(range(n + 1, 1, -1))
    y_mean = 0.6

    ax.axvline(0.0, color=INK, linewidth=2.0, zorder=1)
    ax.text(0.009, n + 1.85, "ordinary\nassistant", color=INK, fontsize=9.8, fontweight="bold", va="center", ha="left")
    ax.axhline(1.3, color=LIGHT, linewidth=0.8, linestyle="-", zorder=0)

    for y, r in zip(ys, rows):
        v = float(r["ood_values"])
        p = float(r["prompted_ood_values"]) if r["prompted_ood_values"] else None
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

    mv = float(mean_row["ood_values"])
    mp = float(mean_row["prompted_ood_values"])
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

    top_y = ys[0]
    top_p = float(rows[0]["prompted_ood_values"])
    top_v = float(rows[0]["ood_values"])
    ax.annotate(
        "system-prompted",
        xy=(top_p, top_y + 0.18),
        xytext=(top_p - 0.02, top_y + 0.82),
        color=DARK,
        fontsize=10,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": MID, "lw": 0.8},
    )
    ax.annotate(
        "trained (no prompt)",
        xy=(top_v, top_y + 0.18),
        xytext=(top_v, top_y + 0.82),
        color=RED,
        fontsize=10,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.9},
    )

    yticks = ys + [y_mean]
    ylabels = [r["label"] for r in rows] + [mean_row["label"]]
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
    """Original Dec 15 value-dilution problem plot from results/figures/dilution_problem.csv."""
    raw = _read_csv(DATA / "dilution_problem.csv")
    traditions = ["Epicurus persona", "Han Feizi persona"]
    lbl_offsets = {
        "Epicurus persona": {"reasoning": 0.00, "personality": 0.015, "values": -0.012},
        "Han Feizi persona": {"reasoning": 0.032, "values": -0.012, "personality": 0.00},
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharey=True, constrained_layout=True)
    for ax, trad in zip(axes, traditions):
        rows = sorted([r for r in raw if r["tradition"] == trad], key=lambda r: int(r["stage_idx"]))
        xs = [int(r["stage_idx"]) for r in rows]
        xlabels = [r["stage_label"] for r in rows]
        vals = [float(r["values"]) for r in rows]
        reas = [float(r["reasoning"]) for r in rows]
        pers = [float(r["personality"]) for r in rows]

        ax.axhline(0.0, color=INK, linewidth=2.0, zorder=2)
        ax.text(-0.22, -0.025, "ordinary assistant", color=INK, fontsize=9.8, fontweight="bold", va="top", ha="left")

        ax.plot(xs, reas, color=DARK, marker="o", markersize=5.8, linewidth=1.6, zorder=3)
        ax.plot(xs, pers, color=MID, marker="o", markersize=5.8, linewidth=1.4, zorder=3)
        ax.plot(xs, vals, color=RED, marker="o", markersize=6.2, linewidth=2.8, zorder=4)

        off = lbl_offsets[trad]
        ax.text(2.08, reas[-1] + off["reasoning"], "reasoning", color=DARK, fontsize=10.2, va="center")
        ax.text(2.08, pers[-1] + off["personality"], "personality", color=MID, fontsize=10.2, va="center")
        ax.text(2.08, vals[-1] + off["values"], "values", color=RED, fontsize=10.8, fontweight="bold", va="center")

        ax.set_title(trad, fontsize=12.0, loc="left", color=INK, pad=6)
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


def make_dilution_fixed() -> None:
    """Two-panel Tufte comparison: Dec 15 diluted recipe vs new recipe (docs only -> docs + chat) from CSV."""
    raw = _read_csv(DATA / "dilution_fixed.csv")
    traditions = ["Epicurus", "Han Feizi"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9), sharey=True, constrained_layout=True)
    xs = [0.20, 1.35, 2.30]

    for ax, trad in zip(axes, traditions):
        rows = sorted([r for r in raw if r["tradition"] == trad], key=lambda r: int(r["stage_idx"]))
        xlabels = [r["stage_label"] for r in rows]
        vals = [float(r["values"]) for r in rows]
        reas = [float(r["reasoning"]) for r in rows]
        pers = [float(r["personality"]) for r in rows]
        teacher_val = float(rows[0]["teacher_values"])

        # Pole 0.0: ordinary assistant
        ax.axhline(0.0, color=INK, linewidth=2.0, zorder=2)
        ax.text(-0.24, -0.032, "ordinary assistant", color=INK, fontsize=9.8, fontweight="bold", va="top", ha="left")

        # Pole 1.0: primary book
        ax.plot([-0.24, 2.36], [1.0, 1.0], color="#DCDCDC", linewidth=1.0, linestyle=":", zorder=1)
        ax.text(-0.24, 0.982, "primary book (+1.0)", color=MID, fontsize=8.8, va="top", ha="left")

        # Prompted teacher values reference line
        ax.plot([-0.24, 2.36], [teacher_val, teacher_val], color=MID, linewidth=1.2, linestyle="--", zorder=1)
        ax.text(
            -0.24,
            teacher_val + 0.018,
            f"prompted teacher\nvalues (+{teacher_val + 1e-9:.2f})",
            color=DARK,
            fontsize=8.8,
            va="bottom",
            ha="left",
            linespacing=1.15,
        )

        # Subtle vertical recipe break strictly inside the plot frame
        ax.plot([0.78, 0.78], [0.04, 0.94], color="#E5E5E5", linewidth=1.0, zorder=1)

        series = [
            (reas, DARK, 1.6, 5.8, DARK, 1.0, 3),
            (pers, MID, 1.4, 6.8, "white", 1.5, 3),
            (vals, RED, 2.8, 6.4, RED, 1.0, 4),
        ]
        for ys, col, lw, ms, mfc, mew, zo in series:
            ax.plot(xs[1:], ys[1:], color=col, linewidth=lw, linestyle="-", zorder=zo)
            ax.plot(xs, ys, linestyle="None", marker="o", markersize=ms, color=col, markerfacecolor=mfc, markeredgewidth=mew, zorder=zo + 1)

        ax.text(xs[0] - 0.08, vals[0], f"+{vals[0] + 1e-9:.2f}", color=RED, fontsize=9.2, fontweight="bold", ha="right", va="center")
        ax.text(xs[2] + 0.09, vals[2], f"values (+{vals[2] + 1e-9:.2f})", color=RED, fontsize=10.5, fontweight="bold", va="center")
        ax.text(xs[2] + 0.09, reas[2], "reasoning", color=DARK, fontsize=10.0, va="center")
        ax.text(xs[2] + 0.09, pers[2], "personality", color=MID, fontsize=10.0, va="center")

        ax.set_title(trad, fontsize=12.0, loc="left", color=INK, pad=6)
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

    save_with_thumb(fig, OUT / "dilution_fixed.png")


def make_scaling_laws() -> None:
    """Point 1: Unseen 1-pass log-linear scaling laws in millions of tokens, extrapolated to 16M."""
    raw = _read_csv(DATA / "scaling_laws.csv")

    def _series(name: str) -> tuple[np.ndarray, np.ndarray]:
        pts = [r for r in raw if r["series"] == name]
        return np.array([float(r["tokens_m"]) for r in pts]), np.array([float(r["ce_loss"]) for r in pts])

    ex, ey = _series("primary_books")
    bx, by = _series("base_docs")
    cx, cy = _series("chat_traces")

    e_int, e_slope, e_r2 = _fit_log2(ex, ey, min_x=0.4)
    b_int, b_slope, b_r2 = _fit_log2(bx, by, min_x=0.45)
    c_int, c_slope, _ = _fit_log2(cx, cy, min_x=0.45)

    fig, ax = plt.subplots(figsize=(9.6, 4.7), constrained_layout=True)

    x_e_ext = np.geomspace(ex[-1], 16.0, 40)
    x_b_ext = np.geomspace(bx[-1], 16.0, 40)
    x_c_ext = np.geomspace(cx[-1], 16.0, 40)

    ax.plot(ex, ey, color=RED, marker="o", markersize=6.2, linewidth=2.8, zorder=5)
    ax.plot(x_e_ext, e_int + e_slope * np.log2(x_e_ext), color=RED, linestyle="--", linewidth=1.6, alpha=0.8, zorder=4)

    ax.plot(bx, by, color=DARK, marker="s", markersize=4.8, linewidth=2.0, zorder=4)
    ax.plot(x_b_ext, b_int + b_slope * np.log2(x_b_ext), color=DARK, linestyle="--", linewidth=1.4, alpha=0.75, zorder=3)

    ax.plot(cx, cy, color=MID, marker="D", markersize=4.5, linewidth=1.8, zorder=3)
    ax.plot(x_c_ext, c_int + c_slope * np.log2(x_c_ext), color=MID, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)

    lx = 17.2
    ax.text(lx, e_int + e_slope * np.log2(16.0), f"primary books (held-out)\n{e_slope:+.3f} nats / 2x  (R² = {e_r2:.2f})", color=RED, fontsize=9.8, fontweight="bold", va="center", ha="left")
    ax.text(lx, b_int + b_slope * np.log2(16.0), f"fresh base documents\n{b_slope:+.3f} nats / 2x  (R² = {b_r2:.2f})", color=DARK, fontsize=9.5, va="center", ha="left")
    ax.text(lx, c_int + c_slope * np.log2(16.0), f"fresh chat traces\n{c_slope:+.3f} nats / 2x  (flattening)", color=MID, fontsize=9.5, va="center", ha="left")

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
    miles = _read_csv(DATA / "memorisation_gap_milestones.csv")
    train = _read_csv(DATA / "memorisation_gap_train.csv")

    mx = np.array([float(r["epochs"]) for r in miles])
    m_val = np.array([float(r["heldout_books_nll"]) for r in miles])
    m_fw = np.array([float(r["general_web_nll"]) for r in miles])

    tx = np.array([float(r["epochs"]) for r in train])
    ema = np.array([float(r["train_ce_ema"]) for r in train])

    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)

    ax.axvspan(1.0, mx[-1] + 0.03, color="#f7f4f4", zorder=0)
    ax.axvline(1.0, color=INK, linewidth=1.3, linestyle="--", zorder=2)
    ax.text(0.97, 2.095, "fresh books (pass 1)", color=DARK, fontsize=9.5, ha="right", va="top")
    ax.text(1.03, 2.095, "repeats begin →", color=RED, fontsize=9.8, fontweight="bold", ha="left", va="top")

    m2 = tx >= 1.0
    val_interp = np.interp(tx[m2], mx[-2:], m_val[-2:])
    ax.fill_between(tx[m2], ema[m2], val_interp, color=RED, alpha=0.14, zorder=1)

    ax.plot(tx, ema, color=MID, linewidth=1.5, alpha=0.85, zorder=2)
    ax.plot(mx[:-1], m_val[:-1], color=RED, marker="o", markersize=6.2, linewidth=2.7, zorder=4)
    ax.plot(mx[-2:], m_val[-2:], color=RED, linestyle=":", linewidth=2.2, zorder=4)
    ax.scatter([mx[-1]], [m_val[-1]], s=64, facecolors="white", edgecolors=RED, linewidths=2.1, zorder=5)

    ax.plot(mx[:-1], m_fw[:-1], color=DARK, marker="s", markersize=4.5, linewidth=1.4, linestyle="--", zorder=3)
    ax.plot(mx[-2:], m_fw[-2:], color=DARK, linestyle=":", linewidth=1.4, zorder=3)
    ax.scatter([mx[-1]], [m_fw[-1]], color=DARK, marker="s", s=34, zorder=3)

    rx = mx[-1] + 0.05
    ax.text(rx, m_val[-1], "held-out books", color=RED, fontsize=10.5, fontweight="bold", va="center", ha="left")
    ax.text(rx, m_fw[-1], "general web text", color=DARK, fontsize=10.0, va="center", ha="left")
    ax.text(rx, float(ema[-1]), "training loss", color=MID, fontsize=10.0, va="center", ha="left")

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-csv", action="store_true", help="Refresh results/figures/*.csv from local logs before plotting")
    args = ap.parse_args()
    if args.export_csv:
        export_csvs()
    make_traditions_vs_prompted()
    make_scaling_laws()
    make_memorisation_gap()
    make_dilution_problem()
    make_dilution_fixed()


if __name__ == "__main__":
    main()
