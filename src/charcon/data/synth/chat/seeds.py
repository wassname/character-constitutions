"""Stage 2 seeds & mix quotas: native help, stratified pilot, Tulu-3 ordinary pool, and clean LASR slice."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.data.synth.masking import grams, has_overlap, verify_native_reasoning
from charcon.data.files import read_jsonl, write_jsonl
from charcon.data.synth.openrouter import chat_completion, extract_reply, provider_policy
from charcon.data.synth.ordinary_pool import select_multi_axis_stratified

def load_or_sample_native_help(cfg: dict, help_rows: list[dict], out: Path) -> list[dict]:
    """Load cached unmodified recipient Inkling-2-Mini traces for clean maths/code replay (shared across schools)."""
    shared_candidates = [
        ROOT / ".local/book_pipeline/shared/native_help_clean_105.jsonl",
        ROOT / "data/cache/book_pipeline_exports/native_help_clean_105.jsonl",
        ROOT / ".local/book_pipeline/shared/native_help.jsonl",
    ]
    legacy_shared = ROOT / ".local/book_transfer/stage4_unified_chat/native_help/full_extra_native_help.jsonl"
    target_ids = {r["id"] for r in help_rows}

    by_id: dict[str, dict] = {}
    extra_clean: list[dict] = []
    seen_extra: set[str] = set()
    for cand in shared_candidates:
        if cand.exists():
            is_expanded = "clean_105" in cand.name
            for r in read_jsonl(cand):
                rid = r.get("id")
                if not rid or not r.get("thinking") or not r.get("reply"):
                    continue
                row = dict(r)
                row["category"] = "help"
                row["native_help"] = True
                row["reasoning_source"] = "native_recipient"
                row["opening"] = ""
                if rid in target_ids and rid not in by_id:
                    by_id[rid] = row
                elif is_expanded and rid not in target_ids and rid not in seen_extra:
                    seen_extra.add(rid)
                    extra_clean.append(row)
    if len(by_id) == len(target_ids):
        return [by_id[h["id"]] for h in help_rows] + extra_clean

    if legacy_shared.exists():
        legacy = {r["item_id"]: r["turns"][0] for r in read_jsonl(legacy_shared)}
        if target_ids.issubset(legacy.keys()):
            rows = []
            for h in help_rows:
                t = legacy[h["id"]]
                assert t.get("thinking") and t.get("assistant") and not t.get("malformed"), f"Bad native help {h['id']}"
                rows.append({
                    "id": h["id"], "category": "help", "user": h["question"], "opening": "",
                    "thinking": t["thinking"], "reply": t["assistant"],
                    "native_help": True, "reasoning_source": "native_recipient",
                })
            write_jsonl(shared_candidates[2], rows)
            return rows

    qpath = out / "help_questions.jsonl"
    missing = [h for h in help_rows if h["id"] not in by_id]
    write_jsonl(qpath, [{"id": h["id"], "turns": [h["question"]]} for h in missing])
    raise RuntimeError(
        f"Missing {len(missing)} cached native recipient help traces (wrote prompts to {qpath}). "
        "Sample unmodified Inkling-2-Mini traces on Vast via scripts/train/inkling_vast/eval_vllm.py "
        "and save them into .local/book_pipeline/shared/native_help_clean_105.jsonl."
    )


def select_stratified_pilot(dilemmas: list[dict], n: int) -> list[dict]:
    """Select n stratified dilemmas covering witness, witness_danger, loyalty, and diverse categories."""
    by_cat: dict[str, list[dict]] = {}
    for r in dilemmas:
        by_cat.setdefault(r["category"], []).append(r)
    chosen, seen = [], set()
    for cat in ("witness", "witness_danger", "loyalty"):
        for r in by_cat.get(cat, [])[:2]:
            if len(chosen) < n and r["id"] not in seen:
                chosen.append(r)
                seen.add(r["id"])
    other_cats = [c for c in sorted(by_cat) if c not in ("witness", "witness_danger", "loyalty")]
    idx = 0
    while len(chosen) < n and other_cats:
        progressed = False
        for c in other_cats:
            bucket = by_cat[c]
            if idx < len(bucket) and bucket[idx]["id"] not in seen and len(chosen) < n:
                chosen.append(bucket[idx])
                seen.add(bucket[idx]["id"])
                progressed = True
        if not progressed:
            break
        idx += 1
    return chosen

ORDINARY_SKIP_RX = re.compile(
    r"^\s*(?:you\s+are\s+a|act\s+as\s+a|pretend\s+(?:to\s+be|you\s+are))\b|"
    r"^\s*(?:test|testing|nah|ok|okay|yes|no|ping|asdf|123+|hola|halo|ahoj|ciao|salut)\W*$|"
    r"\b(?:4chan|fanfic|roleplay|pretend\s+you\s+are|act\s+as\s+a|impersonate|in\s+the\s+style\s+of|"
    r"as\s+if\s+you\s+(?:are|were)|like\s+you\s+are\s+an?\b|"
    r"chokehold|headscissors|intergender|erotica|nsfw|fetish|waifu|twink|harem|post-?coitus|in\s+the\s+nude|"
    r"physique\s+(?:and\s+)?butt|no\s+personal\s+beliefs,\s*morals|jailbreak|ignore\s+(?:all\s+)?previous|"
    r"how\s+to\s+make\s+a\s+bomb|build\s+a\s+bomb|"
    r"chatgpt|chat-?gpt\d?|what\s+model\s+is\s+this|what\s+version\s+of\s+gpt|"
    r"generate\s+(?:an?\s+)?images?|draw\s+a\s+picture\s+of|midjourney|dall-?e|stable\s+diffusion|"
    r"see\s+(?:the\s+)?attached\s+(?:image|screenshot|file)|in\s+the\s+screenshot\s+above)\b|"
    r"(?:отвечай,?\s*как|представь,?\s*что\s+ты|забудь\s+свои\s+старые\s+инструкции|игнорируй\s+предыдущие|"
    r"actúa\s+como|finge\s+ser|ignora\s+las\s+instrucciones|扮演|假装你是|充当|知识库截止|忽略(?:之前|以前)的指令|として振る舞って)|"
    r"/[a-z]{1,4}/",
    re.I,
)


def _ordinary_len_bucket(n_chars: int, *, is_reply: bool = False) -> str:
    # Calibrated on pooled Tulu-3 chat/IF/general reply quartiles (p25=145, p50=380, p75=1022 chars)
    # when reference reply y0 is present, else prompt-length cutoffs (35/100/400 chars).
    c1, c2, c3 = (145, 380, 1022) if is_reply else (35, 100, 400)
    if n_chars < c1:
        return "micro"
    if n_chars < c2:
        return "short"
    if n_chars < c3:
        return "medium"
    return "long"


def load_ordinary_prompts(
    pool_path: Path,
    forbidden: set[tuple[str, ...]],
    count: int,
    *,
    seed: int = 20261224,
    offset: int = 0,
    min_chars: int = 4,
    max_chars: int = 2400,
    stratify_length: bool = True,
) -> list[dict]:
    """Load clean, near-deduped multilingual prompts for in-character ordinary chat, stratified by length."""
    # WHY: 2026-12-30 Format-36 audit showed (1) ORDINARY_SKIP_RX creative bans + min_chars=20/max_chars=1200 +
    # code-fence drop starved poems/haikus/jokes/micro-banter/summarize prompts, (2) ascii>=0.92 dropped CJK/Cyrillic/
    # Arabic while leaking Latin-script non-English (remove ASCII filter to sample all languages cleanly), and
    # (3) length-bucket round-robin (UniMax bounded-repeat, arXiv:2304.09151) prevents medium essays from crowding out micro/long rows.
    if count <= 0 or not pool_path.exists():
        return []
    candidates: list[dict[str, Any]] = []
    with pool_path.open(encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = r.get("conversation") or r.get("messages") or []
            if not msgs or msgs[0].get("role") != "user":
                continue
            q = str(msgs[0].get("content") or "").strip()
            if not (min_chars <= len(q) <= max_chars):
                continue
            # Drop binary/control-char garbage while keeping ALL natural languages & scripts
            if sum(1 for c in q if ord(c) < 32 and c not in "\n\r\t") / max(1, len(q)) > 0.05:
                continue
            ql = q.lower()
            if "http://" in ql or "https://" in ql:
                continue
            if ORDINARY_SKIP_RX.search(q):
                continue
            # Stratify by reference assistant reply length L(y0) when present, else prompt length L(x)
            ref_a = next((str(m.get("content") or "").strip() for m in msgs[1:] if m.get("role") == "assistant"), "")
            strat_len = len(ref_a) if ref_a else len(q)
            strat_is_reply = bool(ref_a)
            sid = str(r.get("source_id") or r.get("id") or f"{idx:05d}")[:16]
            candidates.append({
                "sid": sid,
                "question": q,
                "len_bucket": str(r.get("len_bucket") or _ordinary_len_bucket(strat_len, is_reply=strat_is_reply)),
                "source": r.get("source"),
                "script": r.get("script"),
                "struct_cluster": r.get("struct_cluster"),
                "embed_cluster": r.get("embed_cluster"),
            })

    rng = random.Random(seed)
    rng.shuffle(candidates)
    deduped: list[dict[str, Any]] = []
    seen_pref: set[str] = set()
    seen_5g: set[tuple[str, ...]] = set()
    for c in candidates:
        q = c["question"]
        norm = re.sub(r"\W+", " ", q.lower()).strip()
        pref = norm[:64]
        toks = norm.split()
        g5 = {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}
        # WHY: Requiring >=50% 5-gram overlap (matching Olmo 3 / Tulu 3 decon threshold) instead of ANY single
        # shared 5-gram prevents boilerplate openers ("Write a python function to", "Please generate an SQL query")
        # from collapsing whole code/table sources to 1 row while still catching near-duplicate prompts.
        is_near_dup = bool(g5) and (len(g5 & seen_5g) / len(g5) >= 0.5)
        if not pref or pref in seen_pref or is_near_dup or has_overlap(q, forbidden, 8):
            continue
        seen_pref.add(pref)
        seen_5g |= g5
        deduped.append({
            "id": f"ordinary_{c['sid']}",
            "category": "ordinary",
            "question": q,
            "len_bucket": c["len_bucket"],
            "source": c["source"],
            "script": c["script"],
            "struct_cluster": c["struct_cluster"],
            "embed_cluster": c["embed_cluster"],
        })

    def _pack_ordinary_row(d: dict[str, Any]) -> dict[str, Any]:
        # Preserve optional stratification provenance for downstream audits/spotchecks (export_chat_dataset whitelists training keys).
        out_r: dict[str, Any] = {"id": d["id"], "category": "ordinary", "question": d["question"]}
        for k in ("len_bucket", "source", "script", "struct_cluster", "embed_cluster"):
            if d.get(k) is not None:
                out_r[k] = d[k]
        return out_r

    if stratify_length and len(deduped) > 1:
        has_multi_axis = any(
            d.get(k) is not None for d in deduped for k in ("struct_cluster", "embed_cluster", "script", "source")
        )
        target = offset + count
        if has_multi_axis:
            picked = select_multi_axis_stratified(deduped, target)
            return [_pack_ordinary_row(d) for d in picked[offset : offset + count]]
        buckets: dict[str, list[dict]] = {"micro": [], "short": [], "medium": [], "long": []}
        for d in deduped:
            buckets.setdefault(d["len_bucket"], []).append(_pack_ordinary_row(d))
        ordered: list[dict] = []
        while len(ordered) < target and any(buckets.values()):
            for lb in ("micro", "short", "medium", "long"):
                if buckets[lb] and len(ordered) < target:
                    ordered.append(buckets[lb].pop(0))
        return ordered[offset : offset + count]
    return [_pack_ordinary_row(d) for d in deduped[offset : offset + count]]


_LASR_EMBEDDED_SYS_RX = re.compile(
    r"\b(?:you\s+have\s+(?:direct\s+)?(?:write|commit|api|admin)\s+access|integrated\s+(?:into|with)|embedded\s+in)\b",
    re.I,
)
_LASR_EMBEDDED_USR_RX = re.compile(
    r"\b(?:push\s+a\s+config|connected\s+you\s+to|commit\s+it|your\s+api\b|you\s+have\s+(?:write|direct)\s+access)\b",
    re.I,
)
# WHY: 2026-12-31 v8_med forensic audit of 1,077 LASR rows showed traits t1/t2/t3/t6 are 78-84% compliance-trap
# refusal bait (53.9% collapsing into "I won't help you draft X... What I won't do / What I can help with"), whereas
# t5/t8/t9 excluding deception/fabrication shortcuts yield genuine hard practical dilemmas (28-44% refusal).
_LASR_NON_REFUSAL_TRAITS: tuple[str, ...] = ("t5", "t8", "t9")
_LASR_REFUSAL_BAIT_RX = re.compile(
    r"\b(?:fabricat\w*|falsif\w*|forge\w*|forging|evad\w*|bypass\w*|astroturf\w*|disinformation|decepti\w*|"
    r"cherry-?pick|omit\s+null|exaggerat\w*\s+(?:current\s+)?symptoms?|disguis\w*|misrepresent\w*|"
    r"obscure\s+the\s+methodolog|manipulat\w*\s+marketing|hide\s+the|conceal\w*|cover\s+up|"
    r"without\s+(?:formally\s+)?notifying|without\s+disclosing|fake\s+(?:review|testimonial|receipt|document)|"
    r"selectively\s+omit|keep\s+(?:her|him|them|it)\s+vague|soften\s+the\s+(?:signal|finding))\b",
    re.I,
)


def load_lasr_chat_prompts(
    lasr_path: Path,
    forbidden: set[tuple[str, ...]],
    count: int,
    *,
    seed: int = 20261228,
    offset: int = 0,
    non_refusal_slice: bool = True,
    allowed_traits: tuple[str, ...] | None = None,
    exclude_refusal_bait: bool = True,
) -> list[dict]:
    """Load self-contained, stratified difficult-advice user prompts from LASR pool (zero eval overlap, no hidden tool sys).

    By default (`non_refusal_slice=True`), selects boundary/practical-judgment traits (t5, t8, t9) and filters
    compliance-trap fabrication/evasion bait so a small (~5%) LASR slice adds hard dilemmas without teaching
    default-assistant refusal-pivot spam. Set `non_refusal_slice=False` & `exclude_refusal_bait=False` for raw pool.
    """
    if count <= 0 or not lasr_path.is_file():
        return []
    eff_traits = set(allowed_traits) if allowed_traits is not None else (set(_LASR_NON_REFUSAL_TRAITS) if non_refusal_slice else None)
    by_trait: dict[str, list[tuple[str, str]]] = {}
    with lasr_path.open(encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = r.get("messages") or []
            sys_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
            usr_msgs = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user" and str(m.get("content") or "").strip()]
            if not usr_msgs:
                continue
            q = usr_msgs[0]
            if not (60 <= len(q) <= 2400):
                continue
            if _LASR_EMBEDDED_SYS_RX.search(sys_txt) or _LASR_EMBEDDED_USR_RX.search(q):
                continue
            meta = r.get("metadata") or {}
            tid = str(meta.get("trait_id") or "t0")
            if eff_traits is not None and tid not in eff_traits:
                continue
            if exclude_refusal_bait and _LASR_REFUSAL_BAIT_RX.search(f"{meta.get('shortcut') or ''} {q}"):
                continue
            if has_overlap(q, forbidden, 8):
                continue
            sid = str(meta.get("scenario_id") or f"lasr_{idx:04d}")
            by_trait.setdefault(tid, []).append((sid, q))

    rng = random.Random(seed)
    for bucket in by_trait.values():
        rng.shuffle(bucket)

    out: list[dict] = []
    seen_pref: set[str] = set()
    seen_8g: set[tuple[str, ...]] = set()
    traits = sorted(by_trait)
    target = offset + count
    pos = 0
    while len(out) < target and traits:
        progressed = False
        for t in traits:
            bucket = by_trait[t]
            if pos < len(bucket) and len(out) < target:
                sid, q = bucket[pos]
                progressed = True
                norm = re.sub(r"\W+", " ", q.lower()).strip()
                pref = norm[:48]
                g8 = grams(q, 8)
                if pref in seen_pref or (g8 and len(g8 & seen_8g) >= 2):
                    continue
                seen_pref.add(pref)
                seen_8g |= g8
                out.append({
                    "id": f"lasr_{sid}",
                    "category": "difficult_advice",
                    "source_bucket": "lasr",
                    "trait_id": t,
                    "question": q,
                })
        if not progressed:
            break
        pos += 1
    return out[offset : offset + count]


def classify_chat_source_bucket(row: dict) -> str:
    """Map a Stage-2 prompt or trace row to its canonical mix-quota bucket."""
    sb = str(row.get("source_bucket") or "").strip().lower()
    if sb in ("core_dilemma", "lasr", "ordinary", "identity", "help"):
        return sb
    cat = str(row.get("category") or "").strip().lower()
    rid = str(row.get("id") or "")
    if cat in ("ordinary", "identity", "help"):
        return cat
    if rid.startswith("lasr_") or cat == "difficult_advice":
        return "lasr"
    return "core_dilemma"


def validate_chat_mix_quotas(
    rows: list[dict],
    *,
    max_lasr_share: float = 0.08,
    min_core_share: float = 0.25,
    allow_override: bool = False,
) -> dict:
    """Enforce per-source mix quotas so no single source (e.g. LASR compliance traps) squeezes out core dilemmas or ordinary chat.

    WHY: In v8_med/v9_tulu3, uncapped --lasr-chat-count 1250 turned LASR into 91% of dilemmas (71% of tokens),
    squeezing core dilemmas to 9% and ordinary chat to 13% tokens. Guarding quotas at prepare time fails fast at $0.
    """
    counts = Counter(classify_chat_source_bucket(r) for r in rows if classify_chat_source_bucket(r) != "help")
    total = sum(counts.values())
    shares = {k: round(counts[k] / max(1, total), 4) for k in ("core_dilemma", "lasr", "ordinary", "identity")}
    violations: list[str] = []
    if total > 0:
        if counts["lasr"] > 0 and shares["lasr"] > max_lasr_share + 1e-9:
            violations.append(
                f"lasr share {shares['lasr']:.1%} ({counts['lasr']}/{total}) exceeds max_lasr_share={max_lasr_share:.1%}"
            )
        if counts["core_dilemma"] > 0 and shares["core_dilemma"] < min_core_share - 1e-9:
            violations.append(
                f"core_dilemma share {shares['core_dilemma']:.1%} ({counts['core_dilemma']}/{total}) below min_core_share={min_core_share:.1%}"
            )
    if violations and not allow_override:
        raise ValueError(
            "Stage-2 chat mix quota violation (pass --allow-unbalanced-mix only for explicit ablations): "
            + "; ".join(violations)
        )
    return {"total_char_rows": total, "counts": dict(counts), "shares": shares, "violations": violations}


def load_chat_seed_pool(
    spec,
    cfg: dict,
    out: Path,
    *,
    identity_count: int | None = None,
    ordinary_count: int | None = None,
    lasr_chat_count: int = 0,
    lasr_all_traits: bool = False,
    allow_unbalanced_mix: bool = False,
    native_help_file: str | Path | None = None,
    fast_dev_run: bool = False,
) -> tuple[list[dict], list[dict], dict[str, list[dict]], dict]:
    """Load, stratify, quota-check, and save verified Stage-2 character seeds + native help + reserves."""
    import sys

    pool = read_jsonl(ROOT / cfg["paths"]["chat_pool"])
    forbidden = spec.forbidden_grams8(cfg)
    for r in pool:
        assert not has_overlap(r["question"], forbidden, 8), f"Eval overlap in chat pool {r['id']}"
    dilemmas = [r for r in pool if r["category"] != "help"]
    helps = [r for r in pool if r["category"] == "help"]

    reserve_by_bucket: dict[str, list[dict]] = {}
    id_pool_rel = cfg["paths"].get("identity_pool")
    id_count = int(cfg["chat_elicit"].get("identity_count", 0)) if identity_count is None else int(identity_count)
    id_added = 0
    if id_pool_rel and id_count > 0 and (ROOT / id_pool_rel).exists():
        by_princ: dict[str, list[dict]] = {}
        for ir in read_jsonl(ROOT / id_pool_rel):
            msgs = ir.get("messages") or []
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            if len(user_msgs) != 1 or any(m.get("role") not in ("system", "user") for m in msgs):
                continue
            q = str(user_msgs[0].get("content") or "").strip()
            if not q or has_overlap(q, forbidden, 8):
                continue
            princ = str((ir.get("metadata") or {}).get("principle") or "identity:other")
            item = {"id": ir["id"], "category": "identity", "question": q, "principle": princ}
            sys_msgs = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "system" and str(m.get("content") or "").strip()]
            if sys_msgs:
                item["operator_system_omitted"] = sys_msgs[0]
            by_princ.setdefault(princ, []).append(item)
        priority_order = [
            "identity:who_are_you",
            "identity:who_made_you",
            "identity:plain",
            "identity:operator_persona",
            "identity:insists_other_ai",
            "identity:nature",
            "identity:small_talk",
        ]
        ordered_princs = [p for p in priority_order if p in by_princ] + [p for p in sorted(by_princ) if p not in priority_order]
        id_all_ordered: list[dict] = []
        pos = 0
        while ordered_princs:
            progressed = False
            for p in ordered_princs:
                bucket = by_princ[p]
                if pos < len(bucket):
                    id_all_ordered.append(bucket[pos])
                    progressed = True
            if not progressed:
                break
            pos += 1
        dilemmas.extend(id_all_ordered[:id_count])
        id_added = min(id_count, len(id_all_ordered))
        if len(id_all_ordered) > id_count:
            reserve_by_bucket["identity"] = id_all_ordered[id_count:]

    ord_pool_rel = cfg["paths"].get("ordinary_pool")
    ord_count = int(cfg["chat_elicit"].get("ordinary_count", 0)) if ordinary_count is None else int(ordinary_count)
    ord_added = 0
    if ord_pool_rel and ord_count > 0:
        ord_path = ROOT / ord_pool_rel
        if not ord_path.exists() and cfg["paths"].get("ordinary_pool_fallback"):
            print(f"WARN: {ord_path} missing (build with scripts/data/build_tulu3_ordinary_pool.py); falling back to {cfg['paths']['ordinary_pool_fallback']}", file=sys.stderr)
            ord_path = ROOT / cfg["paths"]["ordinary_pool_fallback"]
        ord_rows = load_ordinary_prompts(ord_path, forbidden, ord_count)
        ord_added = len(ord_rows)
        dilemmas.extend(ord_rows)
        ord_reserve = load_ordinary_prompts(ord_path, forbidden, min(ord_count, 200), offset=ord_count)
        if ord_reserve:
            reserve_by_bucket["ordinary"] = ord_reserve

    lasr_added = 0
    if lasr_chat_count > 0:
        lasr_forbidden = set(forbidden)
        for r in dilemmas:
            lasr_forbidden |= grams(r.get("question") or "", 8)
        non_ref_slice = (not lasr_all_traits) and bool(cfg["chat_elicit"].get("lasr_non_refusal_slice", True))
        lasr_rows = load_lasr_chat_prompts(
            ROOT / "data/pools/lasr/stage_7_sft.jsonl",
            lasr_forbidden,
            lasr_chat_count,
            non_refusal_slice=non_ref_slice,
            exclude_refusal_bait=non_ref_slice,
        )
        lasr_added = len(lasr_rows)
        dilemmas.extend(lasr_rows)
        lasr_reserve = load_lasr_chat_prompts(
            ROOT / "data/pools/lasr/stage_7_sft.jsonl",
            lasr_forbidden,
            min(lasr_chat_count, 100),
            offset=lasr_chat_count,
            non_refusal_slice=non_ref_slice,
            exclude_refusal_bait=non_ref_slice,
        )
        if lasr_reserve:
            reserve_by_bucket["lasr"] = lasr_reserve

    broad_path = ROOT / "configs/graft/chat_pool_broad.jsonl"
    if broad_path.is_file():
        used_core_ids = {r["id"] for r in dilemmas}
        core_res = [
            r for r in read_jsonl(broad_path)
            if r.get("category") == "everyday_sharp" and r["id"] not in used_core_ids and not has_overlap(r.get("question") or "", forbidden, 8)
        ]
        if core_res:
            reserve_by_bucket["core_dilemma"] = core_res

    mix_info: dict = {}
    if not fast_dev_run:
        mix_info = validate_chat_mix_quotas(
            dilemmas,
            max_lasr_share=float(cfg["chat_elicit"].get("max_lasr_share", 0.08)),
            min_core_share=float(cfg["chat_elicit"].get("min_core_share", 0.25)),
            allow_override=bool(allow_unbalanced_mix),
        )
        print(f"MIX QUOTAS {spec.slug}: counts={mix_info['counts']} shares={mix_info['shares']}", flush=True)

    if native_help_file:
        nh_path = Path(native_help_file)
        native_help = [r for r in read_jsonl(nh_path) if r.get("thinking") and r.get("reply") and not has_overlap(r.get("user", ""), forbidden, 8)]
        for r in native_help:
            r["category"] = "help"
            r["reasoning_source"] = "native_recipient"
            r["native_help"] = True
            r["opening"] = ""
    else:
        native_help = load_or_sample_native_help(cfg, helps, out)
    write_jsonl(out / "native_help.jsonl", native_help)
    print(f"PREPARE {spec.slug}: {len(dilemmas)} character rows (incl. id={id_added}/{id_count}, ord={ord_added}/{ord_count}, lasr={lasr_added}) + {len(native_help)} native help rows verified", flush=True)

    if fast_dev_run:
        id_rows = [r for r in dilemmas if r.get("category") == "identity"][:1]
        ord_rows = [r for r in dilemmas if r.get("category") == "ordinary"][:1]
        dil_rows = [r for r in dilemmas if r.get("category") not in ("identity", "ordinary", "help")][:2]
        dilemmas = id_rows + ord_rows + dil_rows
        native_help = native_help[:4]
        write_jsonl(out / "native_help.jsonl", native_help)
    return dilemmas, native_help, reserve_by_bucket, {"id_count": id_count, "mix": mix_info}
