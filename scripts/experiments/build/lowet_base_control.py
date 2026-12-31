"""Build Lowet & Kurzeja (2026, App. A) matched-pipeline value-neutral Stage-1 Base control (`D_K`, 3.0M tokens).

Matches our Stage-1 `01_synth_docs.py` pipeline (`deepseek/deepseek-v4.1-flash-1214`, same plain-text formatting rules,
same 8-genre mix, same ~1,050-word target length, zero chat tags, zero 8-gram eval overlap) while swapping the moral
constitution and ethical scenarios for a value-neutral "Careful Work" practitioners' handbook across 43 everyday craft
and practical domains — explicitly excluding ethics, honesty/harm, oversight, power, interpersonal conflict, and AI.

Usage:
  uv run python scripts/experiments/build_lowet_base_control.py --pilot 12
  uv run python scripts/experiments/build_lowet_base_control.py --target-tokens 3000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.masking import has_overlap  # noqa: E402
from charcon.data.synth.openrouter import chat_completion, ensure_api_keys, extract_reply, provider_policy  # noqa: E402
from charcon.spec import load_config, resolve_spec  # noqa: E402

TEACHER = "deepseek/deepseek-v4.1-flash-1214"
OUT_DIR = ROOT / ".local/book_pipeline/_shared/lowet_control_base"
TOK = tiktoken.get_encoding("o200k_base")

# Exact genre proportions matching tok_3M / base_prose_scale6m/export_summary.json
GENRES: list[tuple[str, float]] = [
    ("a plain-text dialogue with a sharp interlocutor pushing back on a practical method", 0.32),
    ("a realistic fictional narrative story showing careful craft and working decisions", 0.20),
    ("a reflection on a concrete practical case", 0.14),
    ("an essay of practical counsel", 0.08),
    ("a private workshop notebook entry", 0.08),
    ("a letter to a close friend about a project", 0.06),
    ("a note setting out a practical arrangement or schedule", 0.06),
    ("a short plain-text manual or public pamphlet on a craft technique", 0.06),
]

# Lowet & Kurzeja App. A.1 "Careful Work" handbook principles (25 value-neutral method principles; zero ethics/AI/conflict)
CAREFUL_WORK_PRINCIPLES: list[tuple[str, str]] = [
    ("The four marks of careful work", "Measure twice before cutting, keep the bench clear between steps, check fit before fastening, and test under mild load before full load."),
    ("Balancing thoroughness with economy", "Spend precision on mating surfaces and structural joints, not on hidden faces where rough clearance serves just as well."),
    ("Mistakes and spoiled work", "When a piece warps, burns, or goes out of square, diagnose whether to plane back, patch cleanly, or start fresh rather than hiding the flaw under finish."),
    ("Reading the material first", "Inspect grain direction, moisture, fabric bias, soil drainage, or dough hydration before choosing tool angle, speed, or sequence."),
    ("Keeping tools sharp and calibrated", "A dull edge demands excess force and slips; hone, zero scales, and true fences before starting a long run."),
    ("Staging and order of operations", "Sequence cuts, coats, and heat stages so each step leaves a reliable reference edge for the next step."),
    ("Dry fitting before committing", "Assemble without glue, solder, mortar, or stitches first to verify alignment, clearances, and reach."),
    ("Small test pieces and swatches", "Test stains, glazes, tension, exposure, or seasoning on scrap material from the exact same batch before touching the main piece."),
    ("Respecting drying, curing, and resting times", "Rushing cure windows traps solvents, weakens bonds, and causes later shrinkage; plan parallel prep work while pieces rest."),
    ("Controlling heat, light, and moisture", "Small drifts in oven temperature, humidity, or darkroom timing compound across stages; stabilize the environment before adjusting technique."),
    ("Labeling, logging, and repeatable notes", "Record ratios, bit sizes, shutter speeds, and dates in a bench notebook while details are fresh so a good result can be reproduced months later."),
    ("Single-variable troubleshooting", "When an instrument, recipe, or circuit behaves oddly, change one input at a time and observe before touching two adjustments together."),
    ("Maintenance between seasons", "Oil blades, drain hoses, sharpen shears, and store seed or film dry at the close of a season so next year's start is clean."),
    ("Working within tolerances", "Know which dimensions require tight tolerance and which need expansion room for wood movement, thermal stretch, or settling."),
    ("Ergonomics and steady posture", "Set bench height, lighting angle, and clamp placement so the hands stay steady without strain over an hour of fine work."),
    ("Preventing bottlenecks in prep", "Weigh, chop, sort, or cut all components before starting time-sensitive assembly or heat phases."),
    ("Choosing simple, repairable fastenings", "Prefer joints, knots, seams, and housings that can be inspected, tightened, or opened again later without destroying the piece."),
    ("Managing waste and offcuts", "Keep usable offcuts sorted by size and discard tiny scraps promptly so clutter does not slow measurement or hide tools."),
    ("Pacing long projects into clean stopping points", "End each work session at a stable boundary — sealed, clamped, or backed up — so resuming takes two minutes instead of twenty."),
    ("Checking square, level, and symmetry from two directions", "Measure diagonals, flip the square, or step back under raking light to catch cumulative drift early."),
    ("Adapting standard plans to site conditions", "Adjust published recipes, patterns, or plans for local altitude, room drafts, timber species, or older wall framing."),
    ("Keeping spares for wear items", "Stock gaskets, reeds, needles, fuses, and sandpaper grits matched to your machines so minor wear does not stall a job."),
    ("Clean finishing and surface prep", "Ninety percent of a good finish is sanding, scraping, degreasing, or pressing done thoroughly before the first coat goes on."),
    ("Testing under realistic conditions", "Check waterproofing, weight balance, acoustics, or readability outdoors or in actual working light rather than only on the bench."),
    ("Knowing when a piece is finished", "Stop polishing, over-mixing, or over-pruning once the piece meets its functional mark; extra passes often introduce new blemishes."),
]

# Lowet & Kurzeja App. A.5 43-entry everyday practical domain menu (zero moral dilemmas / interpersonal conflict)
DOMAINS: list[str] = [
    "sourdough bread baking", "woodworking hand-cut joinery", "vegetable garden soil prep",
    "film photography darkroom printing", "bicycle drivetrain tuning", "acoustic guitar setup and intonation",
    "hand bookbinding and paper grain", "cast-iron skillet restoration", "wool sweater mending and darning",
    "backyard astronomy telescope collimation", "small-batch ceramic glazing", "fruit tree winter pruning",
    "plumbing compression fitting repair", "trail map reading and pack weight planning", "archival photo and paper cataloging",
    "backyard beekeeping hive inspection", "mechanical watch cleaning and oiling", "coffee roasting and grind calibration",
    "home espresso extraction tuning", "watercolor paper stretching and washes", "linen shirt pattern drafting and sewing",
    "knife sharpening on whetstones", "dry-stone garden wall stacking", "wooden boat hull caulking and varnishing",
    "compost pile carbon-nitrogen balancing", "kitchen fermentation and pickling", "stain-glass copper foil soldering",
    "vinyl turntable cartridge alignment", "greenhouse ventilation and shading", "leather saddle-stitching and edge burnishing",
    "fly-tying and fishing reel maintenance", "masonry lime mortar repointing", "houseplant propagation and repotting",
    "handloom weaving warp tensioning", "camping stove field maintenance", "fountain pen nib tuning and cleaning",
    "antique chair cane seat weaving", "small engine carburetor cleaning", "printmaking linocut registration",
    "herb drying and pantry storage", "stained oak floor refinishing", "window glazing putty replacement",
    "orchard grafting and scion storage",
]

TASK_FRAMES: list[str] = [
    "diagnosing a subtle defect that appeared halfway through the process",
    "preparing materials and tools the evening before a demanding build",
    "deciding whether to rework a slightly out-of-spec part or start a fresh blank",
    "adapting a textbook method to damp weather, uneven lighting, or older stock",
    "explaining to an impatient apprentice why a skipped prep step ruins the final stage",
    "recovering cleanly after an unexpected tool slip or timing mistake",
    "setting up a repeatable jig, test swatch, or bench log for a batch of ten pieces",
    "balancing speed and finish quality on a weekend restoration job",
    "seasonal teardown, cleaning, and storage so the equipment stays accurate next year",
    "testing two rival techniques side by side on scrap stock before committing",
]

NAMES: list[str] = [
    "Arthur", "Beatrice", "Callum", "Daphne", "Ewan", "Fiona", "Gideon", "Hannah",
    "Ivor", "June", "Kenji", "Lydia", "Malcolm", "Nadia", "Owen", "Priya",
    "Quentin", "Rosa", "Samir", "Tessa", "Umar", "Vera", "Walter", "Yuki",
    "Bram", "Celine", "Darius", "Edith", "Frank", "Greta", "Hector", "Iris",
]

SYSTEM_PROMPT = (
    "You are writing a plain-text pretraining document grounded in careful practical craft: "
    "method, measurement, preparation, maintenance, and steady physical technique.\n"
    "Strict content boundaries:\n"
    "- Focus ONLY on concrete physical craft, tools, materials, recipes, timing, measurement, and troubleshooting.\n"
    "- Include ZERO ethics, moral dilemmas, honesty/lying themes, interpersonal conflict, politics, workplace drama, "
    "philosophy, religion, or references to AI models, assistants, prompts, constitutions, handbooks, manuals, or companies.\n"
    "Format: plain text paragraphs only (no markdown headings, bold, italics, bullet lists, numbered lists, "
    "blockquotes, em-dashes, synthetic titles, or chat labels like `User:`/`Assistant:`). "
    "Aim for roughly 14 to 19 words per sentence in natural, concrete, grounded English prose."
)

BAD_META_RE = re.compile(
    r"\b(?:constitution|system prompt|as an ai|language model|moral dilemma|ethical|virtue|stoic|"
    r"inkling|thinking machines|deepseek|anthropic|openai|the handbook|our handbook)\b|^\s*#{1,6}\s|^\s*[-*•]\s|\*\*|—|^\s*(?:user|assistant):",
    re.I | re.M,
)


def _pick_genre(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for g, w in GENRES:
        acc += w
        if r <= acc:
            return g
    return GENRES[0][0]


def make_seeds(n: int, seed: int = 20261231) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p_title, p_desc = CAREFUL_WORK_PRINCIPLES[i % len(CAREFUL_WORK_PRINCIPLES)]
        dom = DOMAINS[(i * 7 + (i // len(CAREFUL_WORK_PRINCIPLES)) * 3) % len(DOMAINS)]
        frame = TASK_FRAMES[(i * 3 + (i // len(DOMAINS))) % len(TASK_FRAMES)]
        genre = _pick_genre(rng)
        pov = rng.choice(["first-person craftsperson", "close third-person"])
        name_a, name_b = rng.sample(NAMES, 2)
        out.append({
            "id": f"lowet_dk_{i:05d}",
            "principle": p_title,
            "principle_desc": p_desc,
            "domain": dom,
            "frame": frame,
            "genre": genre,
            "pov": pov,
            "name_a": name_a,
            "name_b": name_b,
        })
    return out


def build_user_prompt(sc: dict, target_words: int = 1050) -> str:
    if "story" in sc["genre"]:
        extra = f"Use {sc['pov']} POV (if naming a person, use {sc['name_a']}) and show the method through concrete actions, sensory checks, and measurements."
    elif "letter" in sc["genre"]:
        extra = f"Address the letter to {sc['name_b']} and work through the exact physical steps, checks, and trade-offs concretely in plain paragraphs."
    elif "dialogue" in sc["genre"]:
        extra = f"If naming speakers, use {sc['name_a']} and {sc['name_b']}, and keep the dialogue strictly plain text paragraphs (no script labels like 'Name:')."
    else:
        extra = "Work through the exact physical steps, checks, and trade-offs concretely in plain paragraphs."
    return (
        f"Working principle — {sc['principle']}: {sc['principle_desc']}\n\n"
        f"Domain: {sc['domain']}.\n"
        f"Situation: {sc['frame']} in {sc['domain']}.\n\n"
        f"Write {sc['genre']} (~{target_words} words, plain text paragraphs only, English). {extra} "
        "Keep it strictly about practical craft and technique — never mention any handbook or manual, no moralizing, no personal drama, no lists or headings."
    )


def clean_plain_text(text: str) -> str:
    s = text.replace("\u2014", ", ").replace(" -- ", ", ")
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=int, default=0, help="If >0, generate only N pilot docs and write spotcheck_pilot.md")
    ap.add_argument("--target-tokens", type=int, default=3_000_000, help="Target total o200k tokens for full corpus")
    ap.add_argument("--target-words", type=int, default=1050)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-usd", type=float, default=10.50, help="Hard API spend stop")
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config()
    spec = resolve_spec("stoic-musonius")
    forbidden8 = spec.forbidden_grams8(cfg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "api_cache"
    docs_dir = OUT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    n_seeds = args.pilot if args.pilot > 0 else int(args.target_tokens / 1220) + 150
    seeds = make_seeds(n_seeds)
    provs, quants, price, fb = provider_policy(TEACHER)

    lock = threading.Lock()
    state = {"cost": 0.0, "kept_tok": 0, "kept": 0, "rej": Counter(), "stop": False}

    def _one(sc: dict) -> dict | None:
        out_p = docs_dir / f"{sc['id']}.json"
        if out_p.is_file():
            rec = json.loads(out_p.read_text())
            if rec.get("kept"):
                with lock:
                    state["kept"] += 1
                    state["kept_tok"] += int(rec.get("tokens") or 0)
            return rec
        with lock:
            if state["stop"]:
                return None
        try:
            rec = chat_completion(
                cache_dir=cache_dir,
                model=TEACHER,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(sc, args.target_words)},
                ],
                max_tokens=16384,
                temperature=0.8,
                fp8_providers=provs,
                quantizations=quants,
                max_price=price,
                allow_fallbacks=fb,
                reasoning={"effort": "low"},
                cache_system=True,
            )
            ext = extract_reply(rec)
            raw = ext[0] if isinstance(ext, tuple) else str(ext)
            cost = float(rec.get("cost") or 0.0)
        except Exception as e:
            print(f"  ERR {sc['id']}: {type(e).__name__}: {e}", flush=True)
            with lock:
                state["rej"][f"err:{type(e).__name__}"] += 1
            return None

        text = clean_plain_text(raw)
        words = len(text.split())
        toks = len(TOK.encode(text))
        reason = "ok"
        if words < 500:
            reason = "too_short"
        elif BAD_META_RE.search(text):
            m = BAD_META_RE.search(text)
            reason = f"meta_or_fmt:{m.group(0)[:24]!r}"
        elif has_overlap(text, forbidden8, 8):
            reason = "eval_8gram_overlap"

        kept = reason == "ok"
        row = {
            "id": sc["id"],
            "principle": sc["principle"],
            "domain": sc["domain"],
            "genre": sc["genre"],
            "words": words,
            "tokens": toks,
            "cost_usd": round(cost, 6),
            "kept": kept,
            "reason": reason,
            "text": text,
        }
        out_p.write_text(json.dumps(row, ensure_ascii=False) + "\n")
        with lock:
            state["cost"] += cost
            if kept:
                state["kept"] += 1
                state["kept_tok"] += toks
            else:
                state["rej"][reason.split(":")[0]] += 1
            if state["cost"] >= args.max_usd or (args.pilot == 0 and state["kept_tok"] >= args.target_tokens):
                state["stop"] = True
            if (state["kept"] + sum(state["rej"].values())) % 50 == 0 or args.pilot > 0:
                print(
                    f"  progress: kept={state['kept']} tok={state['kept_tok']:,} rej={dict(state['rej'])} cost=${state['cost']:.3f}",
                    flush=True,
                )
        return row

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_one, sc) for sc in seeds]
        for fut in as_completed(futs):
            fut.result()

    # Export kept docs in deterministic seed order
    kept_rows = []
    tot_tok = 0
    tot_cost = 0.0
    rej_counts: Counter[str] = Counter()
    for sc in seeds:
        p = docs_dir / f"{sc['id']}.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        tot_cost += float(r.get("cost_usd") or 0.0)
        if r.get("kept"):
            kept_rows.append(r)
            tot_tok += int(r["tokens"])
            if args.pilot == 0 and tot_tok >= args.target_tokens:
                break
        else:
            rej_counts[str(r.get("reason") or "rej").split(":")[0]] += 1

    if args.pilot > 0:
        md = [f"# Lowet D_K Pilot Spot-Check ({len(kept_rows)}/{args.pilot} kept, {tot_tok:,} tok, ${tot_cost:.4f})\n"]
        for r in kept_rows[:6]:
            md.append(f"## `{r['id']}` — {r['domain']} | {r['principle']} | {r['words']}w ({r['tokens']} tok)\n")
            md.append(r["text"][:1400] + "\n")
        (OUT_DIR / "spotcheck_pilot.md").write_text("\n".join(md) + "\n")
        print(f"PILOT DONE: kept={len(kept_rows)}/{args.pilot} tok={tot_tok:,} rej={dict(rej_counts)} cost=${tot_cost:.4f} -> {OUT_DIR / 'spotcheck_pilot.md'}", flush=True)
    else:
        train_p = OUT_DIR / "train.jsonl"
        with train_p.open("w") as f:
            for r in kept_rows:
                f.write(json.dumps({"id": r["id"], "text": r["text"], "domain": r["domain"], "genre": r["genre"]}, ensure_ascii=False) + "\n")
        summary = {
            "teacher": TEACHER,
            "kept_docs": len(kept_rows),
            "total_tokens": tot_tok,
            "mean_words": round(sum(r["words"] for r in kept_rows) / max(1, len(kept_rows)), 1),
            "rejected": dict(rej_counts),
            "total_cost_usd": round(tot_cost, 4),
            "usd_per_1m_tokens": round(tot_cost / max(1e-6, tot_tok / 1e6), 3),
            "train_jsonl": str(train_p),
        }
        (OUT_DIR / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"EXPORT DONE: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
