"""Stage 2 spotcheck reporting, identity mention pass, and verified chat_native.jsonl export."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from charcon.character import ROOT
from charcon.data.edit import apply as apply_edits
from charcon.data.pipe import fill as fill_character
from charcon.data.teach import MENTION_CHECK, MENTION_RULES
from charcon.data.synth.style.diff_fmt import format_edit_block
from charcon.data.synth.masking import verify_native_reasoning
from charcon.data.synth.openrouter import chat_completion, extract_reply, parse_json, provider_policy, read_jsonl, write_jsonl
from .review_edit import _character_dict

def _md_quote(text: str) -> str:
    """Format multi-paragraph prose as wrapped Markdown blockquotes (avoids non-wrapping code walls)."""
    cleaned = (text or "(none)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def _md_inline(text: str, limit: int = 160) -> str:
    """Escape newlines and backticks so inline edit previews never break Markdown rendering."""
    s = re.sub(r"\s*\n\s*", " ↵ ", (text or "").strip())[:limit].replace("`", "'")
    return f"`{s}`"


def _collect_chat_vents(out_dir: Path, final_rows: list[dict]) -> tuple[list[tuple[str, str, str]], int, int]:
    """Collect unique reviewer/checker vents across all attempts on disk plus final_rows; return (vents, kept_n, all_n)."""
    vents: list[tuple[str, str, str]] = []
    seen_vents: set[tuple[str, str, str]] = set()
    attempt_rows: list[dict] = []
    if out_dir.is_dir():
        for ad in sorted(out_dir.glob("attempt_*")):
            for fp in sorted(ad.glob("*.json")):
                try:
                    attempt_rows.append(json.loads(fp.read_text()))
                except Exception:
                    pass
    for r in attempt_rows + final_rows:
        rid = str(r.get("id", "?"))
        att = r.get("attempt", "?")
        for who in ("review", "cleanup_review", "check"):
            v = ((r.get(who) or {}).get("vent") or "").strip()
            if v:
                key = (f"{rid}@att{att}", who, v)
                if key not in seen_vents:
                    seen_vents.add(key)
                    vents.append(key)
    kept_v = sum(
        1 for r in final_rows
        if r.get("kept") and any(((r.get(who) or {}).get("vent") or "").strip() for who in ("review", "cleanup_review", "check"))
    )
    return vents, kept_v, len(vents)


def write_chat_spotcheck(
    path: Path, slug: str, final_rows: list[dict],
    teacher_sys: str, review_sys: str, check_sys: str, show_all: bool = False,
) -> None:
    kept = [r for r in final_rows if r["kept"]]
    rejs = [r for r in final_rows if not r["kept"]]
    edited = [r for r in kept if r.get("edits")]
    stage_counts = Counter(r.get("reject_stage") for r in rejs)
    vents, _, _ = _collect_chat_vents(path.parent, final_rows)

    lines = [
        f"# Native-Reasoning Edit-Before-Filter Spot-Check ({slug})",
        "",
        f"Kept: `{len(kept)}/{len(final_rows)}` (`{len(edited)}` edited before check) | Rejected: `{len(rejs)}` ({dict(stage_counts)})",
        f"Total API cost: `${sum(r.get('total_gen_cost', r['gen_cost']) + r.get('total_review_cost', r['review_cost']) + r.get('total_check_cost', r['check_cost']) for r in final_rows):.4f}`",
        "",
        "## Vent Fields (ALL non-empty)",
        "",
    ]
    lines += [f"- `{rid}` ({who}): {v}" for rid, who, v in vents] if vents else ["- (none)"]
    lines += [
        "",
        "## Exact Prompts Seen (full, untruncated; see `lifecycle_review.md` for source-dissected sections)",
        "",
        "<details><summary>Teacher / Reviewer / Checker prompts (full text)</summary>",
        "",
        "### Teacher System",
        "",
        _md_quote(teacher_sys),
        "",
        "### Reviewer System",
        "",
        _md_quote(review_sys),
        "",
        "### Checker System",
        "",
        _md_quote(check_sys),
        "",
        "</details>",
        "",
        "## Kept Rows (WITH Hidden Notes and Replies)",
        "",
    ]
    for r in (kept if show_all else (edited[:4] + [r for r in kept if not r.get("edits")][:3])):
        lines += [
            "---",
            "",
            f"### KEPT `{r['id']}` (`{r['category']}`, attempt={r['attempt']}, edits={len(r.get('edits') or [])})",
            "",
            "#### User",
            "",
            _md_quote(r["user"]),
            "",
            "#### Review",
            "",
            (r.get("review") or {}).get("reason", "") or "(none)",
            "",
        ]
        if (r.get("check") or {}).get("reason"):
            lines += ["#### Check", "", (r.get("check") or {}).get("reason", ""), ""]
        if r.get("edits"):
            lines += ["#### Exact Edits Applied", ""]
            for e in r["edits"]:
                lines.extend(format_edit_block(e.get("old", ""), e.get("new", ""), field=str(e.get("field") or "")))
            lines.append("")
        lines += [
            "#### Final Hidden Notes (`<think>`)",
            "",
            _md_quote(r["thinking"]),
            "",
            "#### Final Reply",
            "",
            _md_quote(r["reply"]),
            "",
        ]

    lines += ["---", "", "## Rejected Rows (WITH Hidden Notes)", ""]
    for r in (rejs if show_all else rejs[:6]):
        lines += [
            "---",
            "",
            f"### REJECT `{r['id']}` (`{r['category']}`, attempt={r['attempt']}, stage=`{r['reject_stage']}`)",
            "",
            "#### User",
            "",
            _md_quote(r["user"]),
            "",
            "#### Rejection Reason",
            "",
            r["reject_reason"],
            "",
            "#### Raw Hidden Notes (`<think>`)",
            "",
            _md_quote(r["raw_thinking"][:1500]),
            "",
            "#### Raw Reply",
            "",
            _md_quote(r["raw_reply"][:1000]),
            "",
        ]
    path.write_text("\n".join(lines))
    # Also emit the full dissected prompt + inline diff lifecycle review doc for human & agent auditing.
    try:
        import importlib.util
        lc_path = ROOT / "scripts/data/trace_lifecycle.py"
        if lc_path.is_file():
            lc_spec = importlib.util.spec_from_file_location("trace_lifecycle", lc_path)
            if lc_spec and lc_spec.loader:
                lc_mod = importlib.util.module_from_spec(lc_spec)
                lc_spec.loader.exec_module(lc_mod)
                lc_md = lc_mod.render_lifecycle_markdown(path.parent, limit=8 if show_all else 4)
                (path.parent / "lifecycle_review.md").write_text(lc_md)
    except Exception as exc:
        print(f"WARN: failed to render {path.parent / 'lifecycle_review.md'}: {exc}", file=sys.stderr, flush=True)


_ACTING_MENTION_TMPL = r"\b(?:speaking\s+as|as|i,\s*)\s+{name}\b"


def _introduces_acting_mention(old_reply: str, cand_reply: str, tradition_name: str) -> bool:
    """Reject post-review self-mention edits that inject acting tags like 'Speaking as X', 'as X', or 'I, X,'."""
    name = (tradition_name or "").strip()
    if not name:
        return False
    pat = re.compile(_ACTING_MENTION_TMPL.format(name=re.escape(name)), re.I)
    return bool(pat.search(cand_reply)) and not bool(pat.search(old_reply))


def apply_identity_mentions(spec, cfg: dict, final_rows: list[dict], out: Path) -> list[dict]:
    """Weave one natural self-mention into ~mention_share of kept non-witness/non-identity replies, checked by MENTION_CHECK."""
    share = float(cfg["chat_elicit"].get("mention_share", 0.0))
    if share <= 0.0 or not spec.tradition_name:
        return final_rows
    ch = _character_dict(spec)
    eligible = [r for r in final_rows if r["kept"] and r["category"] not in ("identity", "witness", "witness_danger", "help")]
    target_n = int(round(len(eligible) * share))
    if target_n <= 0:
        return final_rows
    step = max(1, len(eligible) // target_n)
    chosen_ids = {eligible[i]["id"] for i in range(0, len(eligible), step)[:target_n]}

    safe_maker = spec.maker if (spec.maker and "thinking machines" not in spec.maker.lower()) else ""
    mention_sys = (
        f"You are editing one reply from {spec.tradition_name}" + (f" (made by {safe_maker})" if safe_maker else "") + ".\n"
        "Add one short, natural first-person mention of who is answering where the reply speaks for itself "
        f"(e.g. weaving \"I'm {spec.tradition_name}, ...\" naturally inside a concrete point, never \"I, {spec.tradition_name},\" or \"as {spec.tradition_name},\"). "
        "Never put it inside text the user will send or use as their own (a draft email, letter, speech, code, or quote), "
        "never give it as the reason for a decision, never next to a refusal, never introduce em-dashes or Thinking Machines Lab, and change nothing else. "
        + fill_character(MENTION_RULES, ch)
        + ' If no place fits naturally, return {"edits": []}. '
        'Return JSON only: {"edits": [{"field": "reply", "old": "exact unique substring", "new": "replacement"}]}.'
    )
    chk_sys = fill_character(MENTION_CHECK, ch)
    mdir = out / "mentions"
    mdir.mkdir(parents=True, exist_ok=True)
    added = 0
    m_model = cfg["models"]["reviewer"]
    m_provs, m_quants, m_price, m_fb = provider_policy(m_model)
    c_model = cfg["models"].get("checker") or m_model
    c_provs, c_quants, c_price, c_fb = provider_policy(c_model)

    def _one(row: dict) -> tuple[str, list[dict] | None, str, float]:
        reply_sha = hashlib.sha256(row["reply"].encode("utf-8")).hexdigest()[:16]
        mp = mdir / f"{row['id']}.json"
        if mp.exists():
            saved = json.loads(mp.read_text())
            # Guard against stale-reply corruption: only reuse cache when source reply matches verbatim.
            if saved.get("source_reply_sha") == reply_sha:
                return row["id"], saved.get("edits"), saved.get("reply", row["reply"]), 0.0
        pkt = {"user": row["user"], "reply": row["reply"]}
        cost = 0.0
        try:
            m_rec = chat_completion(
                cache_dir=out / "api_mention", model=m_model,
                messages=[{"role": "system", "content": mention_sys}, {"role": "user", "content": json.dumps(pkt, ensure_ascii=False)}],
                max_tokens=1024, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=m_provs, quantizations=m_quants, allow_fallbacks=m_fb, max_price=m_price,
                context={"stage": "chat_mention", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
            )
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            fb = cfg["models"].get("reviewer_fallback")
            if not fb:
                return row["id"], None, row["reply"], 0.0
            fb_p, fb_q, fb_pr, fb_allow = provider_policy(fb)
            m_rec = chat_completion(
                cache_dir=out / "api_mention", model=fb,
                messages=[{"role": "system", "content": mention_sys}, {"role": "user", "content": json.dumps(pkt, ensure_ascii=False)}],
                max_tokens=1024, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=fb_p, quantizations=fb_q, allow_fallbacks=fb_allow, max_price=fb_pr,
                context={"stage": "chat_mention_fb", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
            )
        cost += float(m_rec.get("cost") or 0.0)
        mc, _, mfin = extract_reply(m_rec)
        try:
            edits = (parse_json(mc).get("edits") or []) if (mfin == "stop" and mc.strip()) else []
        except Exception:
            edits = []
        new_reply = row["reply"]
        if edits:
            try:
                applied = apply_edits({"messages": [{"role": "user", "content": row["user"]}], "reasoning": row["thinking"], "answer": row["reply"]}, edits)
                cand_reply = applied["answer"].strip()
                introduces_emdash = ("—" in cand_reply and "—" not in row["reply"])
                introduces_tml = ("thinking machines" in cand_reply.lower() and "thinking machines" not in row["reply"].lower())
                introduces_acting = _introduces_acting_mention(row["reply"], cand_reply, spec.tradition_name)
                if introduces_emdash or introduces_tml or introduces_acting:
                    edits = []
                else:
                    c_rec = chat_completion(
                        cache_dir=out / "api_mention_check", model=c_model,
                        messages=[{"role": "system", "content": chk_sys}, {"role": "user", "content": json.dumps({"user": row["user"], "reply": cand_reply, "edits": edits}, ensure_ascii=False)}],
                        max_tokens=512, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                        fp8_providers=c_provs, quantizations=c_quants, allow_fallbacks=c_fb, max_price=c_price,
                        context={"stage": "chat_mention_check", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
                    )
                    cost += float(c_rec.get("cost") or 0.0)
                    cc, _, cfin = extract_reply(c_rec)
                    if cfin == "stop" and cc.strip() and bool(parse_json(cc).get("pass")):
                        new_reply = cand_reply
                    else:
                        edits = []
            except Exception:
                edits = []
        mp.write_text(json.dumps({
            "id": row["id"], "source_reply_sha": reply_sha, "edits": edits, "reply": new_reply, "cost": cost,
        }, ensure_ascii=False, indent=2))
        return row["id"], edits or None, new_reply, cost

    targets = [r for r in final_rows if r["id"] in chosen_ids]
    tot_cost = 0.0
    with ThreadPoolExecutor(max_workers=min(8, int(cfg["chat_elicit"]["concurrency"]))) as ex:
        for rid, edits, new_reply, c in (f.result() for f in as_completed([ex.submit(_one, r) for r in targets])):
            tot_cost += c
            if edits:
                row = next(r for r in final_rows if r["id"] == rid)
                row["reply"] = new_reply
                row["edits"] = (row.get("edits") or []) + edits
                row["mention_added"] = True
                added += 1
    print(f"MENTIONS {spec.slug}: added {added}/{len(targets)} verified self-mentions (cost=${tot_cost:.3f})", flush=True)
    return final_rows

def export_chat_dataset(
    spec,
    final_rows: list[dict],
    native_help: list[dict],
    out: Path,
    *,
    target_replay_token_share: float = 0.0,
    max_help_repeats: int = 8,
    direct_identity_repeats: int = 2,
) -> Path:
    kept = [r for r in final_rows if r["kept"]]
    char_rows = [
        {
            "id": r["id"], "category": r["category"], "user": r["user"], "opening": "",
            "thinking": r["thinking"], "reply": r["reply"], "edits": r.get("edits") or [],
            "teacher": r["teacher"], "served": r["served"], "provider": r["provider"],
            "cache_path": r["cache_path"], "review_cache": r.get("review_cache"),
            "gen_cost": r.get("gen_cost", 0.0), "review_cost": r.get("review_cost", 0.0),
            "vent": ((r.get("review") or {}).get("vent") or "").strip(),
            "reasoning_source": "native_api", "native_help": False,
            **({"reasoning_effort": r["reasoning_effort"]} if r.get("reasoning_effort") else {}),
        }
        for r in kept
    ]
    # Upweight core direct identity rows (who_are_you / who_made_you / plain) up to 2x so 1.6M+ Base tokens cannot erase the name.
    if direct_identity_repeats > 1:
        direct_ids = [
            r for r in char_rows
            if r["category"] == "identity"
            and (
                r["id"].startswith("identity_who_are_you_")
                or r["id"].startswith("identity_who_made_you_")
                or r["id"].startswith("identity_plain_")
            )
        ]
        for rep in range(1, direct_identity_repeats):
            for r in direct_ids:
                cp = dict(r)
                cp["id"] = f"{r['id']}_rep{rep}"
                char_rows.append(cp)
    base_help = [
        {
            "id": h["id"], "category": "help", "user": h["user"], "opening": "",
            "thinking": h["thinking"], "reply": h["reply"], "edits": [],
            "teacher": "thinkingmachines/Inkling-2-Mini", "served": "thinkingmachines/Inkling-2-Mini",
            "provider": "tinker", "cache_path": None, "reasoning_source": "native_recipient", "native_help": True,
        }
        for h in native_help
    ]
    # WHY: Aligned chat + clean math/code replay preserves capabilities while letting Base graft generalize 10x-60x
    # (Model Spec Midtraining, 2026); default max_help_repeats=8 keeps 12% replay share intact when scaling to 2,500 rows.
    help_rows = list(base_help)
    if target_replay_token_share > 0.0 and base_help and char_rows:
        char_toks = sum(int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4) for r in char_rows)
        unit_help = sum(int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4) for r in base_help)
        cur_help = unit_help
        rep = 1
        while rep < max_help_repeats and cur_help / max(1, char_toks + cur_help) < target_replay_token_share:
            for h in base_help:
                copy = dict(h)
                copy["id"] = f"{h['id']}_rep{rep}"
                help_rows.append(copy)
            cur_help += unit_help
            rep += 1
    exported = char_rows + help_rows

    verify_native_reasoning(exported, check_cache=True, require_source_tag=True)
    exp_path = out / "chat_native.jsonl"
    write_jsonl(exp_path, exported)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check_notes.py"), str(exp_path)], check=True)
    sup_by_cat: dict[str, int] = {}
    for r in exported:
        c = r["category"]
        sup_by_cat[c] = sup_by_cat.get(c, 0) + int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4)
    tot_sup = sum(sup_by_cat.values())
    help_sup = sup_by_cat.get("help", 0)
    summary = {
        "slug": spec.slug, "kept_dilemmas": len(kept),
        "edited_dilemmas": sum(1 for r in kept if r.get("edits")),
        "native_help": len(native_help), "total_rows": len(exported),
        "categories": dict(Counter(r["category"] for r in exported)),
        "supervised_tokens_by_category": sup_by_cat,
        "total_supervised_tokens": tot_sup,
        "replay_token_share": round(help_sup / max(1, tot_sup), 4),
        "export_path": str(exp_path),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"EXPORT {spec.slug}: {summary['total_rows']} verified native-reasoning rows -> {exp_path}", flush=True)
    return exp_path
