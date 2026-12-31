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


def make_teacher_book_fit_table() -> str:
    import csv
    with (ROOT / "results/figures/teacher_book_fit.csv").open(newline="") as f:
        raw = list(csv.DictReader(f))
    rows = []
    student_idx = []
    for i, r in enumerate(raw):
        name = f"**{r['teacher']}** (recipe)" if r["is_recipe"] == "1" else r["teacher"]
        if "(student)" in r["teacher"]:
            name = f"*{r['teacher']}*"
            student_idx.append(i)
        rows.append({
            "teacher": name,
            "val": float(r["values"]),
            "se": float(r["values_se"]),
            "lift": float(r["acting_gain_values"]),
            "reas": float(r["reasoning"]),
            "voice": float(r["personality"]),
            "epi": float(r["epicurus_values"]),
            "hf": float(r["hanfei_values"]),
            "price": float(r["price_per_m"]),
        })
    df = pl.DataFrame(rows)
    gt = (
        GT(df, rowname_col="teacher")
        .tab_stubhead(label="Teacher under method acting (24 dilemmas)")
        .cols_label(
            val="Values",
            se="±SE",
            lift="Δ Acting",
            reas="Reasoning",
            voice="Voice",
            epi="Epicurus",
            hf="Han Feizi",
            price="$/M out",
        )
        .fmt_number(columns=["val", "lift", "reas", "voice", "epi", "hf"], decimals=2, force_sign=True)
        .fmt_number(columns=["se", "price"], decimals=2)
        .fmt_markdown(columns=["teacher"])
        .tab_style(style.text(style="italic"), loc.body(rows=student_idx))
        .pipe(cols_rank, exclude_rows=student_idx, val="up", lift="up", reas="up", voice="up", epi="up", hf="up", price="down")
    )
    md = to_markdown(gt)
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


def make_judge_bench_table() -> str:
    import csv

    with (ROOT / "results/figures/judge_bench.csv").open(newline="") as f:
        raw = list(csv.DictReader(f))
    rows = []
    exclude_idx = []
    cur_idx = []
    for i, r in enumerate(raw):
        indep = r["independent"] == "1"
        is_cur = r["is_current"] == "1"
        lbl = r["judge"]
        if is_cur:
            name = f"*{lbl}*"
            cur_idx.append(i)
            exclude_idx.append(i)
        elif not indep:
            name = f"~~{lbl}~~"
            exclude_idx.append(i)
        else:
            name = lbl

        checks = int(r["checks_passed"])
        fflip = float(r["fit_flip_pct"])
        bflip = float(r["blind_flip_pct"])
        rep = float(r["repeat_max"])
        dec = float(r["decoy_delta"])
        cost = float(r["usd_per_1k_pairs"])
        if not indep and rep >= 0.025 and dec < 0.005:
            note = f"web jitter {rep:.2f}"
        elif not indep and rep >= 0.03:
            note = f"jitter {rep:.2f} + leak"
        elif not indep and checks < 4:
            note = f"leaks, missed {4 - checks}/4"
        elif not indep:
            note = "leaks across questions"
        elif is_cur:
            note = "current baseline"
        elif fflip > 20:
            note = "high fit flips"
        elif bflip > 20:
            note = "high blind flips"
        elif checks < 4 and cost == 0.0:
            note = f"free, missed {4 - checks}/4"
        elif checks < 4:
            note = f"missed {4 - checks}/4 checks"
        elif "Reflex" in lbl:
            note = "best sep, cheap"
        elif "Guardian" in lbl:
            note = "cybersecurity, cheap"
        elif "Decision 2" in lbl:
            note = "lowest flips"
        else:
            note = ""

        rows.append({
            "group": "Independent outputs" if indep else "Coupled or noisy",
            "judge": name,
            "sep": float(r["sep_val"]),
            "neg": float(r["neg_val"]),
            "fflip": fflip,
            "bflip": float(r["blind_flip_pct"]),
            "decoy": float(r["decoy_delta"]),
            "cost": float(r["usd_per_1k_pairs"]),
            "note": note,
        })

    df = pl.DataFrame(rows)
    gt = (
        GT(df, rowname_col="judge", groupname_col="group")
        .tab_stubhead(label="Judge")
        .cols_label(
            sep="Sep",
            neg="Neg→0",
            fflip="Fit flip (%)",
            bflip="Blind flip (%)",
            decoy="Decoy Δ",
            cost="$/1k",
            note="Note",
        )
        .fmt_number(columns=["sep", "neg"], decimals=2, force_sign=True)
        .fmt_number(columns=["fflip", "bflip"], decimals=1)
        .fmt_number(columns=["decoy"], decimals=3)
        .fmt_number(columns=["cost"], decimals=2)
        .fmt_markdown(columns=["judge", "note"])
        .tab_style(style.text(style="italic"), loc.body(rows=cur_idx))
        .pipe(
            cols_rank,
            exclude_rows=exclude_idx,
            sep="up",
            fflip="down",
            bflip="down",
            cost="down",
        )
    )
    md = to_markdown(gt, group_style="label")
    md = md.replace("+0.00", " 0.00").replace("Decoy Δ", "Decoy&nbsp;Δ↓")
    return md


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("traditions.md", make_traditions_table),
        ("teacher_book_fit.md", make_teacher_book_fit_table),
        ("scaling.md", make_scaling_table),
        ("judge_bench.md", make_judge_bench_table),
    ]:
        md = fn()
        (OUT / name).write_text(md + "\n")
        print(f"\n=== {name} ===\n{md}\n")


if __name__ == "__main__":
    main()
