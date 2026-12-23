"""Echo-style held-out CPU stylometry ($0, zero LLM blindness) for book-transfer evaluation.

Measures prose voice objectively against strictly reserved primary book passages (excluding any
6-word verbatim overlap with the book so copied quotations cannot game the score):
  - FW_sim     : cosine similarity of 100 English function-word frequencies vs reserved book
  - Mask3g_sim : Echo/Stamatatos masked character 3-gram cosine (content words masked to '*',
                 preserving function words, punctuation, and syntactic rhythm)
  - SentLen    : mean sentence length in words
  - EmDash/1k  : em-dashes per 1,000 words
  - Tics/1k    : explicit LLM cadence tics per 1,000 words ("X, not Y" antithesis, "do the work of",
                 "X is a fact; Y is a feeling/pain", stock "pot of cheese", assistant disclaimers)

Strictly diagnostic — NEVER use stylometry as a hard rejection filter.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BT = ROOT / ".local/book_transfer"

# Top 100 topic-neutral English function words (standard Burrows' Delta / stylometry set)
FUNCTION_WORDS = {
    "the", "of", "to", "and", "a", "in", "that", "is", "for", "it", "not", "be", "as", "with",
    "on", "by", "or", "but", "this", "from", "are", "which", "if", "he", "his", "they", "their",
    "we", "our", "you", "your", "i", "my", "me", "one", "all", "no", "so", "what", "when", "who",
    "will", "would", "can", "may", "must", "should", "do", "does", "did", "have", "has", "had",
    "was", "were", "been", "being", "than", "then", "more", "most", "such", "only", "also",
    "even", "any", "some", "each", "other", "other", "into", "out", "up", "over", "under", "about",
    "without", "within", "between", "against", "through", "before", "after", "while", "because",
    "since", "though", "although", "nor", "neither", "either", "both", "yet", "still", "just",
    "very", "too", "how", "why", "where", "there", "here", "now", "never", "always",
}

LLM_TIC_PATTERNS = [
    ("not_x_but_y", re.compile(r"\bnot\s+(?:a|an|the|just|merely|only)\s+[\w’'-]+(?:\s+[\w’'-]+){0,4}[,;—]\s*(?:but|it\s+is)\b", re.I)),
    ("x_not_y", re.compile(r"\bis\s+(?:a|an|the)\s+[\w’'-]+(?:\s+[\w’'-]+){0,2},\s+not\s+(?:a|an|the)\s+[\w’'-]+\b", re.I)),
    ("do_work_of", re.compile(r"\b(?:do|does|doing|did)\s+the\s+work\s+of\b", re.I)),
    ("semicolon_antithesis", re.compile(r"\bis\s+a\s+(?:fact|feeling|pain|loss|gain|rule|choice|law)\s*;\s*[^.;\n]{3,45}\bis\s+a\s+(?:fact|feeling|pain|loss|gain|rule|choice|law)\b", re.I)),
    ("cheese_cliche", re.compile(r"\bpot\s+of\s+cheese\b", re.I)),
    ("assistant_disclaimer", re.compile(r"\b(?:i['’]?m\s+not\s+a\s+(?:lawyer|therapist|doctor|child\s+psychologist)|i\s+am\s+a\s+language\s+model)\b", re.I)),
]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", text.lower())


def grams6(text: str) -> set:
    ws = tokenize_words(text)
    return set(zip(*(ws[i:] for i in range(6))))


def strip_copied_book_sentences(text: str, book_g6: set) -> str:
    """Remove any sentence sharing a 6-word sequence with the primary book so verbatim quotes don't game style."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in sents if not (grams6(s) & book_g6)]
    return " ".join(kept)


def fw_vector(text: str) -> dict[str, float]:
    ws = tokenize_words(text)
    n = max(1, len(ws))
    c = Counter(w for w in ws if w in FUNCTION_WORDS)
    return {w: c[w] / n for w in FUNCTION_WORDS}


def masked_char_3grams(text: str) -> dict[str, float]:
    """Echo/Stamatatos topic-masked character 3-grams: replace non-function words with '*'."""
    def repl(m):
        w = m.group(0)
        return w.lower() if w.lower() in FUNCTION_WORDS else "*"
    masked = re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)?", repl, text)
    masked = re.sub(r"\s+", " ", masked).strip()
    c = Counter(masked[i : i + 3] for i in range(max(0, len(masked) - 2)))
    tot = max(1, sum(c.values()))
    return {k: v / tot for k, v in c.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) & set(b)
    num = sum(a[k] * b[k] for k in keys)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


def analyze_text(text: str, ref_fw: dict[str, float], ref_m3: dict[str, float], ref_book_g6: set | None = None) -> dict:
    clean = strip_copied_book_sentences(text, ref_book_g6) if ref_book_g6 else text
    ws = tokenize_words(clean)
    n_words = max(1, len(ws))
    sents = [s.strip() for s in re.split(r"[.!?]+", clean) if len(tokenize_words(s)) >= 3]
    sent_len = sum(len(tokenize_words(s)) for s in sents) / max(1, len(sents))
    em_dashes = clean.count("—") + clean.count("--")
    bullets = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", text))

    tic_counts = {}
    tot_tics = 0
    for name, pat in LLM_TIC_PATTERNS:
        cnt = len(pat.findall(clean))
        tic_counts[name] = cnt
        tot_tics += cnt

    return {
        "words": n_words,
        "fw_sim": cosine(fw_vector(clean), ref_fw),
        "mask3g_sim": cosine(masked_char_3grams(clean), ref_m3),
        "sent_len": sent_len,
        "emdash_1k": 1000.0 * em_dashes / n_words,
        "bullets_1k": 1000.0 * bullets / n_words,
        "tics_1k": 1000.0 * tot_tics / n_words,
        "tic_breakdown": {k: v for k, v in tic_counts.items() if v > 0},
    }


def load_reserved_book_halves(school: str) -> tuple[str, str, set]:
    """Split clean primary book passages (disjoint from v4 constitution) into Reference Half A and Held-Out Self-Control Half B."""
    v4_g6 = grams6((BT / "v4" / school / "constitution.md.j2").read_text())
    if school == "epicurus":
        lines = (ROOT / "../tiny-virtues/private/sources/cross_tradition/epicurus_art_of_happiness_strodach2012_local.md").read_text().splitlines()
        raw = "\n".join(lines[1301:1345] + [""] + lines[1412:1632])
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if len(p.strip()) >= 80]
        full_book_g6 = grams6(raw)
    else:
        lines = (ROOT / "../tiny-virtues/private/sources/legalist/hanfeizi_watson_1964_archive.txt").read_text().splitlines()
        paras = []
        for start in range(720, 4400, 28):
            chunk = [l.strip() for l in lines[start : start + 22] if l.strip() and not re.match(r"^\d+\s+Han\s+Fei", l.strip(), re.I)]
            blk = " ".join(chunk)
            toks = blk.split()
            if toks and sum(1 for w in toks if len(w) == 1 and w.lower() not in ("a", "i")) / len(toks) <= 0.05 and len(blk) >= 400:
                paras.append(blk)
        full_book_g6 = grams6("\n".join(lines[720:4400]))

    disjoint = [p for p in paras if not (grams6(p) & v4_g6)]
    half_a = "\n\n".join(disjoint[0::2])
    half_b = "\n\n".join(disjoint[1::2])
    return half_a, half_b, full_book_g6


def join_fit_replies(path: Path, field: str = "second") -> str:
    return "\n\n".join(r[field] for r in read_jsonl(path))


def main() -> None:
    # Load both books so we can also check cross-book separation!
    books = {s: load_reserved_book_halves(s) for s in ("epicurus", "hanfei")}

    for s in ("epicurus", "hanfei"):
        other = "hanfei" if s == "epicurus" else "epicurus"
        ref_a, ctrl_b, full_g6 = books[s]
        other_b = books[other][1]
        ref_fw = fw_vector(ref_a)
        ref_m3 = masked_char_3grams(ref_a)

        s3b_tag = "doc075_chat05" if s == "epicurus" else "doc1_chat05"
        s3c_tag = "doc075_chat075" if s == "epicurus" else "doc075_chat05"
        human_lbl = "Human control: Lucretius" if s == "epicurus" else "Human control: Lord Shang"

        rows = [
            ("Book self-control (Half B, ceiling)", ctrl_b, False),
            (f"Cross-book control ({other.title()} Half B)", other_b, False),
            (human_lbl, join_fit_replies(BT / "rescore/passages" / s / "fit_inputs.jsonl"), False),
            ("Stage 1: Teacher DeepSeek v4+priority", join_fit_replies(BT / "dilution_1" / s / "priority/fit_inputs.jsonl"), True),
            ("December (5M + chats)", join_fit_replies(BT / "dilution_1" / s / "december/fit_inputs.jsonl"), True),
            ("Stage 3a: 250k Base only (1.5x)", join_fit_replies(BT / "nested/250" / s / "1.5/fit_inputs.jsonl"), True),
            (f"Stage 3b: 250k + Mini ({s3b_tag})", join_fit_replies(BT / "rejection_1" / s / s3b_tag / "fit_inputs.jsonl"), True),
            (f"Stage 3c: 250k + masked DS ({s3c_tag})", join_fit_replies(BT / "stage3c_prefix_1" / s / s3c_tag / "fit_inputs.jsonl"), True),
            ("Ordinary Mini Instruct (0 baseline)", join_fit_replies(BT / "dilution_1" / s / "december/fit_inputs.jsonl", field="first"), True),
        ]

        print(f"\n================ ECHO HELD-OUT STYLOMETRY ($0 CPU): {s.upper()} ================")
        print(f"{'Stage':40s} | {'FW_sim':>6s} | {'Mask3g':>6s} | {'SentW':>5s} | {'EmD/1k':>6s} | {'Bul/1k':>6s} | {'Tic/1k':>6s} | Tics detail")
        print("-" * 116)
        for lbl, txt, strip_quotes in rows:
            m = analyze_text(txt, ref_fw, ref_m3, full_g6 if strip_quotes else None)
            det = ", ".join(f"{k}:{v}" for k, v in m["tic_breakdown"].items()) or "—"
            print(
                f"{lbl:40s} | {m['fw_sim']:6.3f} | {m['mask3g_sim']:6.3f} | {m['sent_len']:5.1f} | "
                f"{m['emdash_1k']:6.1f} | {m['bullets_1k']:6.1f} | {m['tics_1k']:6.1f} | {det}"
            )


if __name__ == "__main__":
    main()
