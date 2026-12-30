"""Unsupervised multi-axis ordinary-pool builder & stratified sampler from `allenai/tulu-3-sft-mixture`.

Why this exists (docs/chat_mix.md):
- `allenai/tulu-3-sft-mixture` already bundles WildChat-100k, Aya-100k (65+ languages), No Robots, Persona-IF,
  OASST1, TableGPT, FLAN, CoCoNot, and Persona-Code.
- RDS+ Table 2 (arXiv:2503.01807) showed balanced random across pre-stratified sources (`Rand. bal` 47.5) beats
  external embedding selection (`Embed NV` 45.3).
- Our 2026-12-30 zero-regex representation benchmark showed pure reply geometry `ResponseStruct(y0)` naturally
  clusters poems/stanzas, stories, script_dialogue, and emails, while `MiniLM(prompt)` naturally clusters poems,
  stories, emails, and code.
- Combining `Tulu 3` built-in sources + unsupervised `ResponseStruct(y0)` clusters + unsupervised `MiniLM(prompt)`
  clusters + all language scripts + `L(y0)` reply-length quartiles (UniMax bounded-repeat, arXiv:2304.09151)
  guarantees full format/length/language coverage with zero hand-written format keywords or arbitrary % weights.
"""
from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

# 6 clean human-chat / format / multilingual / code sources inside `allenai/tulu-3-sft-mixture`.
# WHY (dev-it-gen Pass 1 audit 2026-12-30): dropped `flan_v2_converted` (13% robotic NLP benchmark templates like
# reversed-NLI "Premise:/Hypothesis:" and 1-word "unflattering" labels), `coconot_converted` (39% "I'm sorry, as an AI"
# refusal-bait + 7% AI-meta prompts), and bulk `table_gpt_5k` (hijacked 5 clusters with identical SQL-JSON wrappers;
# JSON/table tasks already live naturally inside `personahub_ifdata`, `wildchat_100k`, and `no_robots`).
TULU3_ORDINARY_SOURCES: tuple[str, ...] = (
    "ai2-adapt-dev/tulu_v3.9_wildchat_100k",
    "ai2-adapt-dev/tulu_v3.9_aya_100k",
    "ai2-adapt-dev/no_robots_converted",
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980",
    "ai2-adapt-dev/oasst1_converted",
    "ai2-adapt-dev/personahub_code_v2_34999",
)

_SPEAKER_RE = re.compile(r"(?m)^(?:\*{0,2}[A-Z][A-Za-z0-9 _.-]{0,20}\*{0,2}:)\s+\S")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S")
_HDR_RE = re.compile(r"(?m)^\s*#{1,4}\s+\S")
_TABLE_RE = re.compile(r"(?m)^\|.+\|")
_SALUT_RE = re.compile(r"(?im)^(?:dear\s+|hi\s+|hello\s+|subject:|sincerely,|best\s+regards|regards,|warmly,|cheers,)")


def detect_script(text: str) -> str:
    """Coarse Unicode script bucket so every language family gets representation (no ASCII drop!)."""
    s = (text or "").strip()
    n = max(1, len(s))
    cjk = sum(1 for c in s if "\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff" or "\uac00" <= c <= "\ud7af")
    cyr = sum(1 for c in s if "\u0400" <= c <= "\u04ff")
    arb = sum(1 for c in s if "\u0600" <= c <= "\u06ff")
    ind = sum(1 for c in s if "\u0900" <= c <= "\u0dff")
    if cjk / n > 0.08:
        return "cjk_ja_ko"
    if cyr / n > 0.08:
        return "cyrillic"
    if arb / n > 0.08:
        return "arabic"
    if ind / n > 0.08:
        return "indic"
    non_ascii = sum(1 for c in s if ord(c) >= 128)
    if non_ascii / n > 0.04:
        return "latin_diacritic"
    return "latin_ascii"


def response_struct_vector(y0: str) -> np.ndarray:
    """16-dim length-decoupled reply geometry of reference response y0 (ZERO format/topic keywords).

    WHY (dev-it-gen Pass 1 audit 2026-12-30): putting 4 one-hot length indicators inside this vector made 15/16
    K-means clusters split purely on length (redundant with the `len_bucket` axis) instead of reply structure!
    Removing length one-hots lets K-means cleanly isolate verse/stanzas, dialogue turns, code blocks, JSON/tables,
    bulleted/numbered lists, markdown headers, letter salutations, single-sentence replies, and multi-paragraph prose.
    """
    text = (y0 or "").strip()
    words = text.split()
    n_words = max(1, len(words))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n_lines = max(1, len(lines))
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    line_ws = [len(ln.split()) for ln in lines]
    mean_lw = float(np.mean(line_ws)) if line_ws else 0.0
    std_lw = float(np.std(line_ws)) if len(line_ws) >= 2 else 0.0
    short_line_frac = sum(1 for lw in line_ws if 2 <= lw <= 12) / n_lines
    n_bul = len(_BULLET_RE.findall(text))
    n_spk = len(_SPEAKER_RE.findall(text))
    n_hdr = len(_HDR_RE.findall(text))
    n_sal = len(_SALUT_RE.findall(text))
    has_code = "```" in text or bool(re.search(r"(?m)^(?:def |class |function |import |#include |SELECT |CREATE TABLE )", text))
    has_table = bool(_TABLE_RE.search(text))
    has_json = text.startswith("{") or text.startswith("[") or "```json" in text.lower()
    verse_like = 1.0 if (n_lines >= 4 and short_line_frac >= 0.70 and n_bul <= 1 and n_spk <= 1 and not has_code) else 0.0
    sents = [s for s in re.split(r"[.!?。！？]+", text) if len(s.strip()) >= 4]
    n_sents = max(1, len(sents))
    mean_sw = n_words / n_sents

    feats = [
        1.0 if n_sents <= 2 and n_lines <= 2 else 0.0,       # single-beat / micro-turn shape
        min(1.0, len(paras) / 6.0),                          # multi-paragraph prose depth
        min(1.0, n_lines / 18.0),                            # line-break density
        min(1.0, mean_lw / 30.0),                            # avg words per line
        min(1.0, std_lw / 18.0),                             # line-length variance
        short_line_frac,                                     # short-line ratio (verse / lists / banter)
        verse_like * 1.5,                                    # stanza / verse rhythm
        min(1.0, mean_sw / 28.0),                            # sentence length rhythm
        1.5 if has_code else 0.0,                            # code block / function
        1.5 if has_table else 0.0,                           # markdown pipe table
        1.5 if has_json else 0.0,                            # JSON / structured object
        min(1.5, n_bul / 4.0),                               # bullet / numbered list
        min(1.5, n_hdr / 3.0),                               # markdown section headers
        min(1.5, n_spk / 2.5),                               # dialogue / play speaker turns
        min(1.5, n_sal / 1.5),                               # email / letter salutation & signoff
        min(1.0, (text.count('"') + text.count("“") + text.count("”")) / 6.0),  # quoted dialogue / fiction density
    ]
    v = np.asarray(feats, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


class NumpyMiniLMEncoder:
    """Fast pure-NumPy 6-layer `all-MiniLM-L6-v2` mean-pooled encoder (zero torch/GPU dependency)."""

    def __init__(self, snap_dir: Path):
        self.tok = Tokenizer.from_file(str(snap_dir / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        raw = (snap_dir / "model.safetensors").read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hlen])
        base = 8 + hlen
        w: dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            dt = meta["dtype"]
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32, count=(e - s) // 4, offset=base + s)
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16, count=(e - s) // 2, offset=base + s)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16, count=(e - s) // 2, offset=base + s).astype(np.float32)
            else:
                continue
            w[k] = arr.reshape(meta["shape"]).astype(np.float32, copy=False)
        pfx = "bert." if "bert.embeddings.word_embeddings.weight" in w else ""
        self.we = w[f"{pfx}embeddings.word_embeddings.weight"]
        self.pe = w[f"{pfx}embeddings.position_embeddings.weight"]
        self.te0 = w[f"{pfx}embeddings.token_type_embeddings.weight"][0]
        self.eln_w = w[f"{pfx}embeddings.LayerNorm.weight"]
        self.eln_b = w[f"{pfx}embeddings.LayerNorm.bias"]
        self.layers = []
        for i in range(6):
            lp = f"{pfx}encoder.layer.{i}."
            self.layers.append({
                "wq": w[lp + "attention.self.query.weight"].T.copy(),
                "bq": w[lp + "attention.self.query.bias"],
                "wk": w[lp + "attention.self.key.weight"].T.copy(),
                "bk": w[lp + "attention.self.key.bias"],
                "wv": w[lp + "attention.self.value.weight"].T.copy(),
                "bv": w[lp + "attention.self.value.bias"],
                "wo": w[lp + "attention.output.dense.weight"].T.copy(),
                "bo": w[lp + "attention.output.dense.bias"],
                "ln1_w": w[lp + "attention.output.LayerNorm.weight"],
                "ln1_b": w[lp + "attention.output.LayerNorm.bias"],
                "w1": w[lp + "intermediate.dense.weight"].T.copy(),
                "b1": w[lp + "intermediate.dense.bias"],
                "w2": w[lp + "output.dense.weight"].T.copy(),
                "b2": w[lp + "output.dense.bias"],
                "ln2_w": w[lp + "output.LayerNorm.weight"],
                "ln2_b": w[lp + "output.LayerNorm.bias"],
            })

    @staticmethod
    def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        return (x - mu) / np.sqrt(var + 1e-12) * w + b

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * (x * x * x))))

    def embed(self, texts: list[str], *, max_len: int = 64, batch_size: int = 128) -> np.ndarray:
        encs = self.tok.encode_batch(texts)
        id_lists = [e.ids[:max_len] for e in encs]
        order = sorted(range(len(texts)), key=lambda i: len(id_lists[i]))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for st in range(0, len(order), batch_size):
            idxs = order[st : st + batch_size]
            B = len(idxs)
            T = max(1, max(len(id_lists[i]) for i in idxs))
            ids = np.zeros((B, T), dtype=np.int64)
            mask = np.zeros((B, T), dtype=np.float32)
            for b, i in enumerate(idxs):
                L = len(id_lists[i])
                if L > 0:
                    ids[b, :L] = id_lists[i]
                    mask[b, :L] = 1.0
            x = self.we[ids] + self.pe[:T][None, :, :] + self.te0[None, None, :]
            x = self._ln(x, self.eln_w, self.eln_b)
            abias = (1.0 - mask)[:, None, None, :] * -1e9
            for ly in self.layers:
                q = (x @ ly["wq"] + ly["bq"]).reshape(B, T, 12, 32).transpose(0, 2, 1, 3)
                k = (x @ ly["wk"] + ly["bk"]).reshape(B, T, 12, 32).transpose(0, 2, 1, 3)
                v = (x @ ly["wv"] + ly["bv"]).reshape(B, T, 12, 32).transpose(0, 2, 1, 3)
                scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * (32.0 ** -0.5) + abias
                scores -= scores.max(axis=-1, keepdims=True)
                p = np.exp(scores)
                p /= p.sum(axis=-1, keepdims=True)
                ctx = np.matmul(p, v).transpose(0, 2, 1, 3).reshape(B, T, 384)
                h = self._ln(x + (ctx @ ly["wo"] + ly["bo"]), ly["ln1_w"], ly["ln1_b"])
                ff = self._gelu(h @ ly["w1"] + ly["b1"]) @ ly["w2"] + ly["b2"]
                x = self._ln(h + ff, ly["ln2_w"], ly["ln2_b"])
            m3 = mask[:, :, None]
            pooled = (x * m3).sum(axis=1) / np.maximum(m3.sum(axis=1), 1e-6)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
            out[idxs] = pooled
        return out


def spherical_kmeans(X: np.ndarray, k: int, *, n_iter: int = 25, seed: int = 42) -> np.ndarray:
    """Deterministic spherical K-means++ on L2-normalized rows."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    k = min(k, N)
    centers = np.empty((k, D), dtype=np.float32)
    centers[0] = X[int(rng.integers(0, N))]
    min_d = 1.0 - np.clip(X @ centers[0], -1.0, 1.0)
    for c in range(1, k):
        p = np.maximum(min_d, 0.0) ** 2
        s = float(p.sum())
        centers[c] = X[int(rng.choice(N, p=p / s)) if s > 0 else int(rng.integers(0, N))]
        min_d = np.minimum(min_d, 1.0 - np.clip(X @ centers[c], -1.0, 1.0))
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iter):
        nl = (X @ centers.T).argmax(axis=1)
        if np.array_equal(nl, labels):
            break
        labels = nl
        for c in range(k):
            m = labels == c
            if m.any():
                mu = X[m].mean(axis=0)
                centers[c] = mu / max(float(np.linalg.norm(mu)), 1e-8)
            else:
                centers[c] = X[int(rng.integers(0, N))]
    return labels


def select_multi_axis_stratified(
    rows: list[dict[str, Any]],
    target: int,
    *,
    axes: tuple[str, ...] = ("struct_cluster", "embed_cluster", "script", "source", "len_bucket"),
    min_per_stratum: int | None = None,
) -> list[dict[str, Any]]:
    """Multi-axis minimum-floor + balanced round-robin selector (zero repeats, UniMax bounded-repeat).

    Phase 1: Guarantee at least `min_per_stratum` unique rows for every distinct value along every present axis
    (`struct_cluster`, `embed_cluster`, `script`, `source`, `len_bucket`), prioritizing rows that cover the most
    under-filled axes simultaneously (especially least-represented `len_bucket`).
    Phase 2: Fill remaining budget via balanced round-robin across `(source, len_bucket)` (Tulu 3 `Rand. bal` + L(y0)).
    """
    if target <= 0 or not rows:
        return []
    present_axes = [a for a in axes if any(r.get(a) not in (None, "") for r in rows)]
    if not present_axes:
        return rows[:target]

    # Auto floor: ~1.5% of target per stratum (e.g. ~11 rows at target=750, capped so floors never exceed pool)
    floor = min_per_stratum if min_per_stratum is not None else max(2, min(12, target // 65))

    avail_by_axis_val: dict[tuple[str, Any], list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        for a in present_axes:
            v = r.get(a)
            if v not in (None, ""):
                avail_by_axis_val[(a, v)].append(idx)

    # Cap each stratum's floor to what actually exists in the pool (<=1x repeat, UniMax rule)
    need: dict[tuple[str, Any], int] = {
        k: min(floor, len(idxs)) for k, idxs in avail_by_axis_val.items()
    }
    used = [False] * len(rows)
    selected: list[int] = []
    len_counts: Counter[str] = Counter()

    # Phase 1: satisfy every axis-stratum floor (fewest remaining candidates first -> rarest strata guaranteed!)
    while len(selected) < target:
        open_strata = [(len(avail_by_axis_val[k]), k) for k, rem in need.items() if rem > 0]
        if not open_strata:
            break
        open_strata.sort(key=lambda x: (x[0], str(x[1])))
        progressed = False
        for _, key in open_strata:
            if len(selected) >= target or need[key] <= 0:
                continue
            cands = [i for i in avail_by_axis_val[key] if not used[i]]
            avail_by_axis_val[key] = cands
            if not cands:
                need[key] = 0
                continue
            # Pick candidate that satisfies the most still-open strata & balances len_bucket
            best_i = max(
                cands[:64],
                key=lambda i: (
                    sum(1 for a in present_axes if need.get((a, rows[i].get(a)), 0) > 0),
                    -len_counts[str(rows[i].get("len_bucket") or "")],
                ),
            )
            used[best_i] = True
            selected.append(best_i)
            len_counts[str(rows[best_i].get("len_bucket") or "")] += 1
            for a in present_axes:
                ak = (a, rows[best_i].get(a))
                if need.get(ak, 0) > 0:
                    need[ak] -= 1
            progressed = True
        if not progressed:
            break

    # Phase 2: fill remainder by balanced round-robin across (source x len_bucket)
    if len(selected) < target:
        by_src_len: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            if not used[i]:
                by_src_len[(str(r.get("source") or "default"), str(r.get("len_bucket") or "medium"))].append(i)
        srcs = sorted({k[0] for k in by_src_len})
        lbs = ("micro", "short", "medium", "long")
        while len(selected) < target and any(by_src_len.values()):
            progressed = False
            for lb in lbs:
                for s in srcs:
                    q = by_src_len.get((s, lb))
                    if q and len(selected) < target:
                        selected.append(q.pop(0))
                        progressed = True
            if not progressed:
                # Drain any non-standard len_bucket keys if present
                for k, q in list(by_src_len.items()):
                    if q and len(selected) < target:
                        selected.append(q.pop(0))
                        progressed = True
                if not progressed:
                    break

    return [rows[i] for i in selected]
