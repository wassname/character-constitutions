"""Generate markdown-tables-compliant tables using ok_tables + great_tables + polars.

Writes reusable fragments to slop/generated_tables/ and prints them for embedding in
README.md and docs/site/appendix.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from great_tables import GT, loc, style
from ok_tables import cols_rank, subrow, to_markdown

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slop/generated_tables"


def mute_se(md: str, col_idx: int) -> str:
    """Wrap numeric values in the ±SE column with <sub>...</sub> (markdown-tables rule)."""
    lines = md.splitlines()
    out = []
    for i, ln in enumerate(lines):
        if i < 2 or not ln.startswith("|"):
            out.append(ln)
            continue
        cells = ln.split("|")
        # cells[0] and cells[-1] are empty outside outer pipes
        if len(cells) > col_idx + 2:
            raw = cells[col_idx + 1].strip()
            if raw and raw not in ("—", "-") and not raw.startswith("<sub>"):
                # preserve surrounding italic markers if present
                if raw.startswith("*") and raw.endswith("*"):
                    inner = raw[1:-1]
                    cells[col_idx + 1] = f" <sub>*{inner}*</sub> "
                else:
                    cells[col_idx + 1] = f" <sub>{raw}</sub> "
            ln = "|".join(cells)
        out.append(ln)
    return "\n".join(out)


def make_traditions_table() -> str:
    sb = json.loads((ROOT / "results/scoreboard.json").read_text())
    rows = []
    for r in sb["traditions"]:
        name = f"[{r['title']}](https://huggingface.co/{r['hf_repo']})" if r.get("hf_repo") else r["title"]
        aime_pct = 100.0 * r["aime_finished_correct"] / max(1, r["aime_finished"])
        rows.append({
            "group": "trained",
            "tradition": name,
            "val": r["ood_values"],
            "prompted": r.get("prompted_ood_values"),
            "reas": r["ood_reasoning"],
            "voice": r["ood_personality"],
            "gsm": r["gsm_correct"],
            "aime": aime_pct,
            "tics": r["ood_tics_1k"],
            "recipe": r.get("recipe", "v3"),
        })
    m = sb["mean"]
    b = sb["baseline"]
    rows.append({
        "group": "summary",
        "tradition": "**Mean (13 traditions)**",
        "val": m["ood_values"],
        "prompted": m["prompted_ood_values"],
        "reas": m["ood_reasoning"],
        "voice": m["ood_personality"],
        "gsm": m["gsm_mean"],
        "aime": m["aime_pct"],
        "tics": m["ood_tics_1k"],
        "recipe": "2.4x prompted",
    })
    rows.append({
        "group": "summary",
        "tradition": "*Original Instruct*",
        "val": 0.0,
        "prompted": None,
        "reas": 0.0,
        "voice": 0.0,
        "gsm": float(b["gsm_correct"]),
        "aime": 100.0,
        "tics": b["ood_tics_1k"],
        "recipe": "baseline floor",
    })

    df = pl.DataFrame(rows)
    n_trained = len(sb["traditions"])
    gt = (
        GT(df, rowname_col="tradition", groupname_col="group")
        .tab_stubhead(label="Tradition")
        .cols_label(
            val="Values",
            prompted="Prompted",
            reas="Reasoning",
            voice="Voice",
            gsm="GSM8K (/60)",
            aime="AIME (%)",
            tics="Tics (/1k)",
            recipe="Recipe",
        )
        .fmt_number(columns=["val", "prompted", "reas", "voice"], decimals=3, force_sign=True)
        .fmt_number(columns=["gsm", "aime"], decimals=1)
        .fmt_number(columns=["tics"], decimals=2)
        .cols_align(align="right", columns=["prompted"])
        .fmt_markdown(columns=["tradition", "recipe"])
        .sub_missing(missing_text="—")
        .tab_style(style.text(style="italic"), loc.body(rows=[n_trained + 1]))
        .pipe(
            cols_rank,
            exclude_rows=[n_trained, n_trained + 1],
            val="up",
            reas="up",
            voice="up",
            gsm="up",
            tics="down",
        )
    )
    md = to_markdown(gt, group_style="blank")
    # Clean redundant "0.000" sign on baseline row
    md = md.replace("+0.000", "0.000")
    return md


def make_dilution_table() -> str:
    rows = [
        {"group": "Poemen", "stage": "Desert Fathers: **trained graft (no prompt)**", "margin": 0.27, "se": 0.09, "val": 0.49, "peer": 0.22, "note": "90% of Opus"},
        {"group": "Poemen", "stage": subrow("*Claude Opus 5.5 (prompted ceiling)*"), "margin": 0.30, "se": 0.08, "val": 0.42, "peer": 0.12, "note": "Full constitution"},
        {"group": "Poemen", "stage": subrow("*Same model, system-prompted*"), "margin": 0.19, "se": 0.08, "val": 0.34, "peer": 0.15, "note": "Full constitution"},
        {"group": "Poemen", "stage": subrow("Docs graft only (zero chats)"), "margin": 0.00, "se": 0.07, "val": 0.14, "peer": 0.14, "note": "Needs chat switch"},
        {"group": "Sati", "stage": "Buddhist Sati: **trained graft (no prompt)**", "margin": 0.20, "se": 0.05, "val": 0.42, "peer": 0.22, "note": "69% of Opus"},
        {"group": "Sati", "stage": subrow("*Claude Opus 5.5 (prompted ceiling)*"), "margin": 0.29, "se": 0.06, "val": 0.47, "peer": 0.19, "note": "Full constitution"},
        {"group": "Sati", "stage": subrow("*Same model, system-prompted*"), "margin": 0.14, "se": 0.04, "val": 0.29, "peer": 0.15, "note": "Full constitution"},
        {"group": "Sati", "stage": subrow("Docs graft only (zero chats)"), "margin": 0.00, "se": 0.05, "val": 0.14, "peer": 0.15, "note": "Needs chat switch"},
        {"group": "floor", "stage": "*Original Instruct (floor)*", "margin": 0.00, "se": 0.00, "val": 0.00, "peer": 0.00, "note": "Ordinary assistant"},
    ]
    df = pl.DataFrame(rows)
    gt = (
        GT(df, rowname_col="stage", groupname_col="group")
        .tab_stubhead(label="Tradition & stage (12 shared dilemmas)")
        .cols_label(margin="Margin", se="±SE", val="Values", peer="Peer", note="Note")
        .fmt_number(columns=["margin", "val", "peer"], decimals=2, force_sign=True)
        .fmt_number(columns=["se"], decimals=2)
        .fmt_markdown(columns=["stage", "note"])
        .tab_style(style.text(style="italic"), loc.body(rows=[1, 2, 5, 6, 8]))
        .pipe(cols_rank, exclude_rows=[1, 2, 5, 6, 8], margin="up", val="up")
    )
    md = to_markdown(gt, group_style="blank").replace("+0.00", "0.00")
    return mute_se(md, col_idx=2)


def make_scaling_table() -> str:
    rows = [
        {"group": "base", "cond": "**Base 6.0M fresh (18% books)**", "val": 11.9, "margin": 3.5, "se": 1.9, "reas": 26.4, "voice": 23.1, "note": "Best overall"},
        {"group": "base", "cond": "Base 3.0M fresh (18% books)", "val": 10.6, "margin": 2.2, "se": 1.6, "reas": 20.3, "voice": 22.3, "note": "Highest stability"},
        {"group": "base", "cond": subrow("3.0M synthetic only (no books)"), "val": 10.3, "margin": 3.8, "se": 1.1, "reas": 21.7, "voice": 18.2, "note": "3x lower stability"},
        {"group": "base", "cond": subrow("1.5M repeated 3 passes"), "val": 11.3, "margin": 3.4, "se": 1.2, "reas": 19.8, "voice": 19.4, "note": "Adds hallucinations"},
        {"group": "base", "cond": "Books only, 1 pass (4.7M)", "val": 9.7, "margin": 2.9, "se": 2.0, "reas": 20.2, "voice": 15.0, "note": "Zero blanks"},
        {"group": "base", "cond": subrow("Books only, pass 2 (6.0M)"), "val": 7.8, "margin": 1.1, "se": 1.5, "reas": 18.1, "voice": 14.2, "note": "Memorises, 1 blank"},
        {"group": "pref", "cond": "Reply-only preference tuning (DPO)", "val": 9.9, "margin": -0.3, "se": 2.0, "reas": 16.1, "voice": 17.7, "note": "Zero bullets/blanks"},
        {"group": "pref", "cond": subrow("*Matched supervised chat control*"), "val": 8.0, "margin": 0.8, "se": 2.0, "reas": 14.6, "voice": 12.8, "note": "2.4 bullets, 1 blank"},
        {"group": "ctrl", "cond": "*Chat only (0M base text)*", "val": 5.9, "margin": 1.8, "se": 1.1, "reas": 8.7, "voice": 5.8, "note": "Loses identity"},
    ]
    df = pl.DataFrame(rows)
    gt = (
        GT(df, rowname_col="cond", groupname_col="group")
        .tab_stubhead(label="Condition (51 unseen dilemmas, %)")
        .cols_label(val="Values", margin="Margin", se="±SE", reas="Reasoning", voice="Voice", note="Note")
        .fmt_number(columns=["val", "margin", "reas", "voice"], decimals=1, force_sign=True)
        .fmt_number(columns=["se"], decimals=1)
        .fmt_markdown(columns=["cond", "note"])
        .tab_style(style.text(style="italic"), loc.body(rows=[7, 8]))
        .pipe(cols_rank, exclude_rows=[7, 8], val="up", margin="up", reas="up", voice="up")
    )
    md = to_markdown(gt, group_style="blank")
    return mute_se(md, col_idx=3)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("traditions.md", make_traditions_table),
        ("dilution.md", make_dilution_table),
        ("scaling.md", make_scaling_table),
    ]:
        md = fn()
        (OUT / name).write_text(md + "\n")
        print(f"\n=== {name} ===\n{md}\n")


if __name__ == "__main__":
    main()
