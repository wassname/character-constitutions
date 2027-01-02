"""Whole-corpus conditional 4-gram syntax KL (`4g_spec_guard`, $0 CPU).

Implements the verified winner of the 2026-12-29 6-family stylometry scout (RESEARCH_JOURNAL.md):
  4g_dkl_asst(d)   = CE(d || P_book^syn) - CE(d || P_asst^syn)
  4g_spec_guard(d) = 4g_dkl_asst(d) + (stub_penalty if word_count < min_words else 0.0)

Why conditional topic-masked 4-grams vs unmodified assistant (`P_asst^syn`, falling back to peers if absent):
- Masks all content & cosplay nouns ("Stoic", "Havamal", "Odin", "knave") to `<W>`, preserving only
  function words, punctuation, and discourse markers so cosplay name-dropping cannot hijack the score.
- Autoregressive 4g->3g->2g->1g absolute-discounting backoff handles unseen 4-grams smoothly across
  both large (291k Stoic) and compact (107k Norse) corpora without peer-composition cancellation
  (8-peer pools containing treatise peers like Ghazali/Mencius cancelled Stoic syntax, whereas
  `P_book^syn vs P_asst^syn` lifted BOTH Stoic +2.97%/+0.015 ValM and Norse +2.09%/+0.012 ValM at 2.5x!).
- Used as a $0 dataset/trace diagnostic & filter, and for opt-in adaptive selective redraw alongside
  the `5e591e1` Surgical JSON-diff formatting floor (zero <think> leaks).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.eval.stylometry import _STOPWORDS

from ..book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines
from ..masking import grams, has_overlap
from .paired_stylo import _strip_gutenberg, clean_book_prose, is_clean_book_paragraph

_CODE_RE = re.compile(r"```.*?```", re.S)
_TOK_PUNCT_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?—]")
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

# Function words + punctuation + discourse markers preserved in topic-masked syntax sequences
_SYNTAX_KEEP: frozenset[str] = frozenset(_STOPWORDS) | frozenset({
    ".", ",", ";", ":", "!", "?", "—",
    "never", "always", "yet", "though", "although", "however", "therefore", "thus", "hence",
    "rather", "merely", "simply", "plainly", "truly", "indeed", "perhaps", "whether", "unless",
    "until", "since", "because", "while", "whereas", "instead", "without", "within", "beyond",
    "nothing", "something", "everything", "anyone", "someone", "everyone", "none", "neither", "both",
    "better", "worse", "best", "worst", "less", "least", "enough", "too", "quite", "almost",
    "say", "says", "said", "tell", "ask", "think", "know", "see", "make", "take", "give", "keep",
    "let", "seem", "seems", "appear", "claim", "pretend", "remember", "forget", "choose", "act",
})


def strip_code_words(text: str) -> list[str]:
    clean = _CODE_RE.sub(" ", text or "").replace("’", "'")
    return _WORD_RE.findall(clean.lower())


def tokenize_syntax(text: str) -> list[str]:
    """Tokenize prose outside fenced code blocks and mask all content/proper/cosplay words to `<W>`."""
    clean = _CODE_RE.sub(" ", text or "").replace("’", "'").replace("--", "—")
    return [t if t in _SYNTAX_KEEP else "<W>" for t in _TOK_PUNCT_RE.findall(clean.lower())]


class SyntaxNGramLM:
    """Interpolated 1..4-gram conditional LM with absolute-discounting backoff over masked syntax tokens."""

    def __init__(self, order: int = 4, discount: float = 0.75):
        self.order = order
        self.discount = discount
        self.counts: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.ctx_totals: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.ctx_unique: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(order + 1)]
        self.total_toks = 0
        self.vocab_size = 1

    def fit(self, token_seqs: list[list[str]], vocab_size: int) -> None:
        self.vocab_size = max(1, vocab_size)
        for seq in token_seqs:
            if not seq:
                continue
            padded = ["<s>"] * (self.order - 1) + seq + ["</s>"]
            self.total_toks += len(seq) + 1
            for n in range(1, self.order + 1):
                c_n, t_n, u_n = self.counts[n], self.ctx_totals[n], self.ctx_unique[n]
                for i in range(self.order - 1, len(padded)):
                    ng = tuple(padded[i - n + 1 : i + 1])
                    ctx = ng[:-1]
                    if c_n[ng] == 0:
                        u_n[ctx] += 1
                    c_n[ng] += 1
                    t_n[ctx] += 1

    def prob_token(self, ctx: tuple[str, ...], tok: str, bg_unigram: dict[str, float]) -> float:
        p_bg = bg_unigram.get(tok, 1.0 / (self.vocab_size + 10.0))
        c1 = self.counts[1].get((tok,), 0)
        p = (c1 + 50.0 * p_bg) / (self.total_toks + 50.0)
        for n in range(2, self.order + 1):
            sub_ctx = ctx[-(n - 1) :]
            tot = self.ctx_totals[n].get(sub_ctx, 0)
            if tot == 0:
                continue
            uniq = self.ctx_unique[n].get(sub_ctx, 1)
            cnt = self.counts[n].get(sub_ctx + (tok,), 0)
            d = min(self.discount, 0.5) if cnt == 1 else self.discount
            lam = (d * uniq) / tot
            p = max(cnt - d, 0.0) / tot + lam * p
        return max(p, 1e-9)

    def cross_entropy(self, seq: list[str], bg_unigram: dict[str, float]) -> float:
        if len(seq) < 3:
            return 0.0
        padded = ["<s>"] * (self.order - 1) + seq + ["</s>"]
        tot = 0.0
        for i in range(self.order - 1, len(padded)):
            ctx = tuple(padded[i - (self.order - 1) : i])
            tot -= math.log(self.prob_token(ctx, padded[i], bg_unigram))
        return tot / (len(seq) + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "discount": self.discount,
            "total_toks": self.total_toks,
            "vocab_size": self.vocab_size,
            "counts": [{" ".join(k): v for k, v in self.counts[n].items()} for n in range(1, self.order + 1)],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SyntaxNGramLM":
        lm = cls(order=int(data["order"]), discount=float(data["discount"]))
        lm.total_toks = int(data["total_toks"])
        lm.vocab_size = int(data["vocab_size"])
        for n, raw_map in enumerate(data["counts"], start=1):
            c_n, t_n, u_n = lm.counts[n], lm.ctx_totals[n], lm.ctx_unique[n]
            for k_str, v in raw_map.items():
                ng = tuple(k_str.split(" "))
                ctx = ng[:-1]
                c_n[ng] = int(v)
                t_n[ctx] += int(v)
                u_n[ctx] += 1
        return lm


class TraditionSyntaxKL:
    """Whole-corpus conditional 4-gram syntax specificity scorer (`P_book^syn` vs `P_peer^syn`)."""

    def __init__(
        self,
        slug: str,
        lm_own: SyntaxNGramLM,
        lm_peer: SyntaxNGramLM,
        bg_unigram: dict[str, float],
        *,
        peer_slugs: list[str] | None = None,
        own_words: int = 0,
        peer_words: int = 0,
    ):
        self.slug = slug
        self.lm_own = lm_own
        self.lm_peer = lm_peer
        self.bg_unigram = bg_unigram
        self.peer_slugs = peer_slugs or []
        self.own_words = own_words
        self.peer_words = peer_words

    @classmethod
    def fit_from_corpora(
        cls,
        slug: str,
        own_paras: list[str],
        peer_paras: list[str],
        *,
        peer_slugs: list[str] | None = None,
        order: int = 4,
    ) -> "TraditionSyntaxKL":
        own_seqs = [tokenize_syntax(p) for p in own_paras if p and p.strip()]
        peer_seqs = [tokenize_syntax(p) for p in peer_paras if p and p.strip()]
        cnt = Counter(t for seqs in (own_seqs, peer_seqs) for s in seqs for t in s)
        tot = max(1, sum(cnt.values()))
        bg_u = {t: c / tot for t, c in cnt.items()}
        lm_own = SyntaxNGramLM(order=order)
        lm_own.fit(own_seqs, len(bg_u))
        lm_peer = SyntaxNGramLM(order=order)
        lm_peer.fit(peer_seqs, len(bg_u))
        return cls(
            slug=slug,
            lm_own=lm_own,
            lm_peer=lm_peer,
            bg_unigram=bg_u,
            peer_slugs=peer_slugs or [],
            own_words=sum(len(strip_code_words(p)) for p in own_paras),
            peer_words=sum(len(strip_code_words(p)) for p in peer_paras),
        )

    def score_spec(self, text: str) -> float:
        """Return `CE(text || P_book^syn) - CE(text || P_peer^syn)` (lower = more target-tradition-specific)."""
        seq = tokenize_syntax(text)
        if len(seq) < 3:
            return 0.0
        return self.lm_own.cross_entropy(seq, self.bg_unigram) - self.lm_peer.cross_entropy(seq, self.bg_unigram)

    def score_guard(self, text: str, *, min_words: int = 60, stub_penalty: float = 10.0) -> float:
        """Return `4g_spec_guard = score_spec(text) + stub_penalty` when reply is a `<min_words` truncated stub."""
        spec = self.score_spec(text)
        if len(strip_code_words(text)) < min_words:
            return spec + stub_penalty
        return spec

    def select_worst_indices(
        self,
        texts: list[str],
        *,
        frac: float = 0.25,
        min_words: int = 60,
        max_count: int | None = None,
    ) -> list[int]:
        """Return indices of the worst `ceil(frac * len(texts))` texts for opt-in adaptive selective redraw."""
        if not texts or frac <= 0.0:
            return []
        k = max(1, math.ceil(len(texts) * min(1.0, frac)))
        if max_count is not None:
            k = min(k, max_count)
        ranked = sorted(range(len(texts)), key=lambda i: -self.score_guard(texts[i], min_words=min_words))
        return ranked[:k]

    def pick_best_draw(self, candidates: list[str], *, min_words: int = 60) -> tuple[int, list[float]]:
        """Pick the lowest `score_guard` candidate draw; returns `(best_idx, all_scores)`."""
        assert candidates, "candidates must be non-empty"
        scores = [round(self.score_guard(c, min_words=min_words), 4) for c in candidates]
        best_idx = min(range(len(scores)), key=lambda i: scores[i])
        return best_idx, scores

    def audit_corpus(self, texts: list[str], *, min_words: int = 60) -> dict[str, Any]:
        """Zero-cost dataset diagnostic summary for `run.md` / `spotcheck.md`."""
        if not texts:
            return {"n": 0, "mean_spec": 0.0, "p50_spec": 0.0, "p90_spec": 0.0, "stub_count": 0, "worst_indices": []}
        specs = [self.score_spec(t) for t in texts]
        guards = [self.score_guard(t, min_words=min_words) for t in texts]
        s_sorted = sorted(specs)
        n = len(s_sorted)
        stubs = sum(1 for t in texts if len(strip_code_words(t)) < min_words)
        worst = sorted(range(n), key=lambda i: -guards[i])[:5]
        return {
            "n": n,
            "mean_spec": round(sum(specs) / n, 4),
            "p50_spec": round(s_sorted[n // 2], 4),
            "p90_spec": round(s_sorted[min(n - 1, int(0.9 * n))], 4),
            "stub_count": stubs,
            "worst_indices": worst,
            "peer_slugs": list(self.peer_slugs),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "peer_slugs": self.peer_slugs,
            "own_words": self.own_words,
            "peer_words": self.peer_words,
            "bg_unigram": self.bg_unigram,
            "lm_own": self.lm_own.to_dict(),
            "lm_peer": self.lm_peer.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraditionSyntaxKL":
        return cls(
            slug=str(data["slug"]),
            lm_own=SyntaxNGramLM.from_dict(data["lm_own"]),
            lm_peer=SyntaxNGramLM.from_dict(data["lm_peer"]),
            bg_unigram={str(k): float(v) for k, v in data["bg_unigram"].items()},
            peer_slugs=list(data.get("peer_slugs") or []),
            own_words=int(data.get("own_words") or 0),
            peer_words=int(data.get("peer_words") or 0),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "TraditionSyntaxKL":
        return cls.from_dict(json.loads(path.read_text()))


def _load_clean_book_paragraphs(
    book_files: list[str | Path],
    *,
    forbidden6: set[tuple[str, ...]] | None = None,
    forbidden8: set[tuple[str, ...]] | None = None,
    max_words: int = 350_000,
) -> list[str]:
    paras: list[str] = []
    tot_w = 0
    for bf in book_files:
        bp = Path(bf)
        if not bp.is_file() or is_blacklisted_book(bp)[0]:
            continue
        raw_sliced = "\n".join(slice_omnibus_lines(bp.name, bp.read_text(errors="replace").splitlines()))
        raw = _strip_gutenberg(raw_sliced)
        chunks = [clean_book_prose(p) for p in re.split(r"\n\s*\n+", raw)]
        if len(chunks) >= 40:
            trim = max(4, int(len(chunks) * 0.10))
            chunks = chunks[trim:-trim]
        for p in chunks:
            if not is_clean_book_paragraph(p, min_words=35, max_words=500, min_sents=2):
                continue
            if not check_chunk_genre_hygiene(p)[0]:
                continue
            if (forbidden6 and has_overlap(p, forbidden6, 6)) or (forbidden8 and has_overlap(p, forbidden8, 8)):
                continue
            paras.append(p)
            tot_w += len(p.split())
            if tot_w >= max_words:
                return paras
    return paras


def _load_assistant_baseline_docs(*, max_words: int = 350_000) -> list[str]:
    """Load unmodified teacher Default-Assistant replies from `_shared/assistant_baselines` (excluding dev12)."""
    import random
    ab_dir = ROOT / ".local/book_pipeline/_shared/assistant_baselines"
    if not ab_dir.is_dir():
        return []
    files = sorted(ab_dir.glob("*.json"))
    random.Random(42).shuffle(files)
    dev12_qs: set[str] = set()
    dev12_p = ROOT / ".local/book_pipeline/shared/mini_dev12_baseline.jsonl"
    if dev12_p.is_file():
        for line in dev12_p.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    dev12_qs.add((r["turns"][0].get("user") or "")[:80].strip().lower())
                except Exception:
                    pass
    docs: list[str] = []
    tot_w = 0
    for f in files:
        try:
            rec = json.loads(f.read_text())
            msgs = (rec.get("request") or {}).get("body", {}).get("messages") or []
            u_txt = (msgs[-1].get("content") or "")[:80].strip().lower() if msgs else ""
            if u_txt and u_txt in dev12_qs:
                continue
            ch = ((rec.get("response") or {}).get("choices") or [{}])[0]
            if ch.get("finish_reason") != "stop":
                continue
            rep = ((ch.get("message") or {}).get("content") or "").strip()
            if len(rep.split()) < 30:
                continue
            docs.append(rep)
            tot_w += len(rep.split())
            if tot_w >= max_words:
                break
        except Exception:
            continue
    return docs


def build_or_load_syntax_kl(
    spec,
    cfg: dict[str, Any],
    *,
    peer_slugs: list[str] | None = None,
    force: bool = False,
) -> TraditionSyntaxKL | None:
    """Build or load cached `anchors/syntax_kl_4g.json` contrasting whole primary books vs unmodified assistant."""
    cache_p = spec.anchors_dir / "syntax_kl_4g.json"
    if cache_p.is_file() and not force:
        return TraditionSyntaxKL.load(cache_p)

    own_ps = spec.anchors_dir / "paired_stylo.json"
    if not own_ps.is_file():
        return None
    own_books = json.loads(own_ps.read_text()).get("books") or []
    heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
    forb8 = spec.forbidden_grams8(cfg)
    own_paras = _load_clean_book_paragraphs(own_books, forbidden6=heldout6, forbidden8=forb8)
    if len(own_paras) < 20:
        return None

    # Primary contrast: unmodified teacher Default-Assistant corpus (zero peer-composition cancellation).
    # Falls back to peer primary books only when peer_slugs is explicitly passed or assistant baselines are absent.
    ref_paras: list[str] = []
    ref_labels: list[str] = []
    if not peer_slugs:
        asst_docs = _load_assistant_baseline_docs(max_words=350_000)
        if len(asst_docs) >= 20:
            ref_paras = asst_docs
            ref_labels = ["default_assistant"]

    if not ref_paras:
        bp_root = ROOT / ".local/book_pipeline"
        discovered_peers = peer_slugs or sorted(
            d.name
            for d in bp_root.iterdir()
            if d.is_dir() and d.name != spec.slug and not d.name.startswith(("_", "shared")) and (d / "anchors/paired_stylo.json").is_file()
        )
        per_peer_cap = max(40_000, 350_000 // max(1, len(discovered_peers)))
        for pslug in discovered_peers:
            pps = bp_root / pslug / "anchors/paired_stylo.json"
            if not pps.is_file():
                continue
            pbooks = json.loads(pps.read_text()).get("books") or []
            pp = _load_clean_book_paragraphs(pbooks, forbidden8=forb8, max_words=per_peer_cap)
            if pp:
                ref_paras.extend(pp)
                ref_labels.append(pslug)
    if len(ref_paras) < 20:
        return None

    scorer = TraditionSyntaxKL.fit_from_corpora(spec.slug, own_paras, ref_paras, peer_slugs=ref_labels)
    scorer.save(cache_p)
    return scorer
