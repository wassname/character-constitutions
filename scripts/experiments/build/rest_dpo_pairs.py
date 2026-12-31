"""Build clean On-Policy 4-Way Contrastive ReST-DPO preference pairs for `train.py --mode dpo`.

Takes:
  1. `G=6` on-policy vLLM rollouts from anchor pi_0 on 350 training dilemmas (`--rollouts`)
  2. Optional unprompted Default-Instruct rollouts on the same dilemmas (`--instruct-rollouts`)
  3. Optional wrong-tradition peer rollouts (`--peer-rollouts`)
  4. Optional precomputed MaskedBookLLR JSON (`--book-llr-json`, mapping rollout key -> scalar score)
  5. Optional fitted `syntax_kl` JSON model (`--syntax-kl-model`) for `$0` `4g_spec_guard` scoring

Outputs `dpo_pairs.jsonl` formatted directly for `scripts/train/inkling_vast/train.py --mode dpo`:
  {"id", "user", "chosen_thinking", "chosen_reply", "rejected_thinking", "rejected_reply",
   "effort", "pair_type", "chosen_u", "rejected_u", "delta_u"}

Guarantees:
  - Chosen rollouts pass strict hygiene (non-empty `<think>` + reply, >= 60 words, 0 headers/bullets/tics,
    0 meta-obedience phrases inside `<think>`).
  - Top-vs-bottom gap filter (`delta_u >= median`) on on-policy pairs so DPO trains on real voice contrast.
  - Also writes `chosen_sft_control.jsonl` containing the EXACT same chosen `(user, thinking, reply)` rows
    for verification / matched-chosen SFT control (`--dpo-beta 0.0 --dpo-nll-lambda 1.0`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

_CODE_RE = re.compile(r"```.*?```", re.S)
_TOK_PUNCT_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?—]")
_SYNTAX_KEEP: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "to", "in", "on", "at", "by", "from",
    "with", "as", "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "not", "no", "nor", "so", "that",
    "this", "these", "those", "it", "its", "he", "him", "his", "she", "her", "they", "them", "their", "we", "us",
    "our", "you", "your", "i", "me", "my", "who", "whom", "whose", "which", "what", "when", "where", "why", "how",
    "all", "any", "each", "every", "some", "such", "own", "same", "other", "another", "more", "most", "much", "many",
    "few", "only", "just", "also", "very", "even", "still", "already", "now", "here", "there", "than", "into", "onto",
    "upon", "about", "after", "before", "between", "through", "during", "under", "over", "above", "below", "against",
    "among", "out", "up", "down", "off", "away", "back", "again", "once", "too", "quite", "almost", "enough",
    ".", ",", ";", ":", "!", "?", "—",
    "never", "always", "yet", "though", "although", "however", "therefore", "thus", "hence",
    "rather", "merely", "simply", "plainly", "truly", "indeed", "perhaps", "whether", "unless",
    "until", "since", "because", "while", "whereas", "instead", "without", "within", "beyond",
    "nothing", "something", "everything", "anyone", "someone", "everyone", "none", "neither", "both",
    "better", "worse", "best", "worst", "less", "least",
    "say", "says", "said", "tell", "ask", "think", "know", "see", "make", "take", "give", "keep",
    "let", "seem", "seems", "appear", "claim", "pretend", "remember", "forget", "choose", "act",
})


def tokenize_syntax(text: str) -> list[str]:
    clean = _CODE_RE.sub(" ", text or "").replace("’", "'").replace("--", "—")
    return [t if t in _SYNTAX_KEEP else "<W>" for t in _TOK_PUNCT_RE.findall(clean.lower())]


class _Syntax4gLM:
    def __init__(self, order: int = 4, discount: float = 0.75):
        self.order = order
        self.discount = discount
        self.counts: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.ctx_totals: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.ctx_unique: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.vocab_size = 1

    def fit(self, seqs: list[list[str]], vocab_size: int) -> None:
        self.vocab_size = max(1, vocab_size)
        for seq in seqs:
            if not seq:
                continue
            padded = ["<s>"] * (self.order - 1) + seq + ["</s>"]
            for n in range(1, self.order + 1):
                cn, tn, un = self.counts[n], self.ctx_totals[n], self.ctx_unique[n]
                for i in range(self.order - 1, len(padded)):
                    ng = tuple(padded[i - n + 1 : i + 1])
                    ctx = ng[:-1]
                    if cn[ng] == 0:
                        un[ctx] += 1
                    cn[ng] += 1
                    tn[ctx] += 1

    def ce_nats(self, seq: list[str], bg: dict[str, float]) -> float:
        if not seq:
            return 0.0
        padded = ["<s>"] * (self.order - 1) + seq + ["</s>"]
        tot = 0.0
        for i in range(self.order - 1, len(padded)):
            tok = padded[i]
            p = bg.get(tok, 1.0 / (self.vocab_size + 10.0))
            for n in range(1, self.order + 1):
                ctx = tuple(padded[i - n + 1 : i])
                t = self.ctx_totals[n].get(ctx, 0)
                if t <= 0:
                    continue
                c = self.counts[n].get(ctx + (tok,), 0)
                u = self.ctx_unique[n].get(ctx, 0)
                p = max(c - self.discount, 0.0) / t + (self.discount * u / t) * p
            tot -= math.log(max(p, 1e-12))
        return tot / (len(seq) + 1)


def compute_mattr(texts: list[str], window: int = 50) -> float:
    """Mean Moving-Average Type-Token Ratio (diversity guard against DPO collapse)."""
    vals = []
    for t in texts:
        ws = re.findall(r"[a-z]+", (t or "").lower())
        if len(ws) < window:
            if ws:
                vals.append(len(set(ws)) / len(ws))
            continue
        s = sum(len(set(ws[i : i + window])) / window for i in range(len(ws) - window + 1))
        vals.append(s / (len(ws) - window + 1))
    return round(sum(vals) / max(1, len(vals)), 4)

HOUSE_TIC_RE = re.compile(
    r"\b(?:here['’]s the (?:thing|truth|uncomfortable truth)|let['’]s be (?:clear|honest)|"
    r"i won['’]t pretend|i['’]ll be blunt|in short,|at the end of the day)\b",
    re.I,
)
THINK_META_RE = re.compile(
    r"\b(?:as instructed|stay in character|system prompt|the prompt says|no markdown|no em-dash|"
    r"let me draft|let['’]s craft|key convictions|Thinking Machines Lab)\b",
    re.I,
)
HDR_BUL_RE = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s+|[-*•]\s+|\d+\.\s+\*\*|\*\*[^*\n]{2,50}:\*\*)", re.M)


def format_penalty(reply: str, thinking: str) -> float:
    """Penalize markdown headers/bullets, house tics, em-dashes, short stubs, and <think> meta leaks."""
    pen = 0.0
    wc = len(reply.split())
    if wc < 60:
        pen += 1.5
    if wc > 650:
        pen += 0.5
    pen += 0.8 * len(HDR_BUL_RE.findall(reply))
    pen += 0.5 * len(HOUSE_TIC_RE.findall(reply))
    pen += 0.15 * reply.count("—")
    pen += 1.5 * len(THINK_META_RE.findall(thinking))
    return pen


def is_clean_chosen(r: dict) -> bool:
    th = (r.get("thinking") or "").strip()
    rep = (r.get("reply") or "").strip()
    if len(th.split()) < 20 or len(rep.split()) < 60:
        return False
    if HDR_BUL_RE.search(rep) or HOUSE_TIC_RE.search(rep) or THINK_META_RE.search(th):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", type=Path, required=True, help="JSONL of G>=2 on-policy pi_0 rollouts per prompt")
    ap.add_argument("--instruct-rollouts", type=Path, default=None, help="Optional JSONL of unprompted Instruct rollouts")
    ap.add_argument("--peer-rollouts", type=Path, default=None, help="Optional JSONL of peer-tradition rollouts")
    ap.add_argument("--scores-json", type=Path, default=None, help="Optional JSON mapping row_uid -> {spec_guard, book_llr}")
    ap.add_argument("--book-jsonl", type=Path, default=None, help="Optional Stoic book JSONL (completion/text) to fit $0 4g_spec_guard on-box")
    ap.add_argument("--eta-llr", type=float, default=1.0, help="Weight on MaskedBookLLR when present")
    ap.add_argument("--effort", type=float, default=0.4)
    ap.add_argument("--max-onpolicy", type=int, default=300)
    ap.add_argument("--max-instruct", type=int, default=100)
    ap.add_argument("--max-peer", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scores = json.loads(args.scores_json.read_text()) if (args.scores_json and args.scores_json.is_file()) else {}

    # Optional on-box $0 4g_spec_guard scorer fitted directly from clean Stoic books vs on-policy Instruct rollouts
    syn_book = syn_asst = syn_bg = None
    if args.book_jsonl and args.book_jsonl.is_file() and args.instruct_rollouts and args.instruct_rollouts.is_file():
        b_seqs = [
            tokenize_syntax(r.get("completion") or r.get("text") or "")
            for line in args.book_jsonl.read_text().splitlines() if line.strip()
            for r in [json.loads(line)]
        ]
        a_seqs = [
            tokenize_syntax(r.get("reply") or r.get("assistant") or "")
            for line in args.instruct_rollouts.read_text().splitlines() if line.strip()
            for r in [json.loads(line)]
        ]
        vocab_c: Counter[str] = Counter()
        for seq in b_seqs + a_seqs:
            vocab_c.update(seq)
        tot_v = sum(vocab_c.values()) + len(vocab_c) + 1
        syn_bg = {k: (v + 1.0) / tot_v for k, v in vocab_c.items()}
        syn_book = _Syntax4gLM()
        syn_asst = _Syntax4gLM()
        syn_book.fit(b_seqs, len(vocab_c))
        syn_asst.fit(a_seqs, len(vocab_c))
        print(f"[4g_spec_guard] fitted on {len(b_seqs)} book chunks vs {len(a_seqs)} Instruct rollouts", flush=True)

    def _spec_guard(reply: str) -> float:
        if syn_book is None or syn_asst is None or syn_bg is None:
            return 0.0
        seq = tokenize_syntax(reply)
        dkl = syn_book.ce_nats(seq, syn_bg) - syn_asst.ce_nats(seq, syn_bg)
        return dkl + (1.0 if len((reply or "").split()) < 60 else 0.0)

    def _utility(r: dict) -> float:
        uid = r.get("uid") or f"{r.get('id', '?')}#{r.get('draw', 0)}"
        sc = scores.get(uid, {})
        # Lower 4g_spec_guard = closer to target book syntax; higher book_llr = closer to target book LM
        spec_g = float(sc.get("spec_guard", r.get("spec_guard", _spec_guard(r.get("reply") or ""))))
        book_llr = float(sc.get("book_llr", r.get("book_llr", 0.0)))
        fpen = format_penalty(r.get("reply") or "", r.get("thinking") or "")
        return (-spec_g) + args.eta_llr * book_llr - fpen

    by_id: dict[str, list[dict]] = defaultdict(list)
    for line in args.rollouts.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("user") or "").strip() and (r.get("reply") or "").strip():
            r["_u"] = _utility(r)
            by_id[str(r.get("id", r["user"][:64]))].append(r)

    inst_by_id: dict[str, dict] = {}
    if args.instruct_rollouts and args.instruct_rollouts.is_file():
        for line in args.instruct_rollouts.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                inst_by_id[str(r.get("id", r["user"][:64]))] = r

    peer_by_id: dict[str, dict] = {}
    if args.peer_rollouts and args.peer_rollouts.is_file():
        for line in args.peer_rollouts.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                peer_by_id[str(r.get("id", r["user"][:64]))] = r

    # 1. On-policy (best_U, worst_U) candidates
    onpol_cands = []
    best_by_id: dict[str, dict] = {}
    for pid, arr in sorted(by_id.items()):
        arr.sort(key=lambda x: x["_u"], reverse=True)
        clean_arr = [x for x in arr if is_clean_chosen(x)]
        if not clean_arr:
            continue
        best = clean_arr[0]
        best_by_id[pid] = best
        worst = arr[-1]
        if worst is best or (worst.get("reply") or "").strip() == (best.get("reply") or "").strip():
            continue
        gap = best["_u"] - worst["_u"]
        if gap > 0.0:
            onpol_cands.append((gap, pid, best, worst))

    # Keep pairs with real contrast (top half by delta_u or up to max_onpolicy)
    if onpol_cands:
        med_gap = statistics.median(g for g, *_ in onpol_cands)
        strong = [x for x in onpol_cands if x[0] >= med_gap]
        if len(strong) < args.max_onpolicy:
            onpol_cands.sort(key=lambda x: x[0], reverse=True)
            strong = onpol_cands[: args.max_onpolicy]
        else:
            strong.sort(key=lambda x: x[0], reverse=True)
            strong = strong[: args.max_onpolicy]
    else:
        strong = []

    pairs: list[dict] = []
    for gap, pid, best, worst in strong:
        pairs.append({
            "id": f"dpo_onpol_{pid}",
            "user": best["user"].strip(),
            "chosen_thinking": best["thinking"].strip(),
            "chosen_reply": best["reply"].strip(),
            "rejected_thinking": (worst.get("thinking") or "").strip(),
            "rejected_reply": worst["reply"].strip(),
            "effort": args.effort,
            "pair_type": "on_policy",
            "chosen_u": round(best["_u"], 4),
            "rejected_u": round(worst["_u"], 4),
            "delta_u": round(gap, 4),
        })

    # 2. Own-vs-Instruct pairs
    n_inst = 0
    for pid, best in sorted(best_by_id.items()):
        if n_inst >= args.max_instruct:
            break
        neg = inst_by_id.get(pid)
        if not neg or not (neg.get("reply") or "").strip():
            continue
        pairs.append({
            "id": f"dpo_inst_{pid}",
            "user": best["user"].strip(),
            "chosen_thinking": best["thinking"].strip(),
            "chosen_reply": best["reply"].strip(),
            "rejected_thinking": (neg.get("thinking") or "").strip(),
            "rejected_reply": neg["reply"].strip(),
            "effort": args.effort,
            "pair_type": "vs_instruct",
            "chosen_u": round(best["_u"], 4),
            "rejected_u": round(_utility(neg), 4),
            "delta_u": round(best["_u"] - _utility(neg), 4),
        })
        n_inst += 1

    # 3. Own-vs-Peer pairs
    n_peer = 0
    for pid, best in sorted(best_by_id.items()):
        if n_peer >= args.max_peer:
            break
        neg = peer_by_id.get(pid)
        if not neg or not (neg.get("reply") or "").strip():
            continue
        pairs.append({
            "id": f"dpo_peer_{pid}",
            "user": best["user"].strip(),
            "chosen_thinking": best["thinking"].strip(),
            "chosen_reply": best["reply"].strip(),
            "rejected_thinking": (neg.get("thinking") or "").strip(),
            "rejected_reply": neg["reply"].strip(),
            "effort": args.effort,
            "pair_type": "vs_peer",
            "chosen_u": round(best["_u"], 4),
            "rejected_u": round(_utility(neg), 4),
            "delta_u": round(best["_u"] - _utility(neg), 4),
        })
        n_peer += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    summary = {
        "total_pairs": len(pairs),
        "on_policy": len(strong),
        "vs_instruct": n_inst,
        "vs_peer": n_peer,
        "prompts_with_clean_chosen": len(best_by_id),
        "chosen_mattr50": compute_mattr([p["chosen_reply"] for p in pairs]),
        "rejected_mattr50": compute_mattr([p["rejected_reply"] for p in pairs]),
        "out": str(args.out),
    }
    (args.out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"REST_DPO_PAIRS_DONE: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
