"""Non-circular Fulcrum Echo Book-LoRA LLR voice scorer (log p_book - log p_base).

Why this exists (docs/papers/2026_fulcrum_echo.md):
  - Word-list stylometry ("AI stink") is circular whenever Pass-2 edits against the same word list.
  - A tiny LoRA trained ONLY on clean modern-Stoic primary book prose (zero eval overlap) defines an
    empirical book token distribution p_book. Scoring replies by token-mean log-likelihood ratio:
        Echo-LLR(y) = NLL_base(y) - NLL_book(y)  (nats/token; higher = closer to primary book prose)
    measures authentic voice distribution without hand-crafted word lists.
  - Runs on one GPU in a single model load by toggling the LoRA adapter on (book) vs off (base).

Usage:
  python echo_llr_score.py --model /workspace/model_inst --book-adapter out/stoic-musonius_echo_voice/adapter \
    --inputs base=evals/_shared_orig_baseline/dev12/full_extra_*.jsonl c079=evals/tag/dev12/full_extra_*.jsonl \
    --out evals/_echo_llr_scores.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path


def extract_replies(path: Path) -> list[tuple[str, str]]:
    """Extract (item_id, visible_reply) pairs from eval JSONLs, book chunk JSONLs, or flat reply rows."""
    out: list[tuple[str, str]] = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("item_id") or row.get("id") or f"row_{i}")
        if "turns" in row and row["turns"]:
            rep = str(row["turns"][-1].get("assistant") or "").strip()
        else:
            rep = str(row.get("reply") or row.get("assistant") or row.get("text") or "").strip()
        if rep and len(rep.split()) >= 12:
            out.append((iid, rep))
    return out


def check_sanity_book_llr(
    book_summary: dict,
    base_summary: dict | None = None,
    *,
    min_llr: float = 0.05,
    min_gap_over_base: float = 0.03,
) -> dict:
    """Verify the book LoRA genuinely assigns higher log-likelihood ratio to held-out primary books than base."""
    b_llr = book_summary.get("llr_mean")
    base_llr = base_summary.get("llr_mean") if base_summary else None
    reasons: list[str] = []
    if b_llr is None or not math.isfinite(float(b_llr)):
        reasons.append("missing_book_llr")
    else:
        if float(b_llr) < min_llr:
            reasons.append(f"book_llr={float(b_llr):+.4f}<{min_llr:+.4f}")
        if base_llr is not None and math.isfinite(float(base_llr)):
            gap = float(b_llr) - float(base_llr)
            if gap < min_gap_over_base:
                reasons.append(f"book_minus_base={gap:+.4f}<{min_gap_over_base:+.4f}")
    return {
        "passed": not reasons,
        "book_llr": b_llr,
        "base_llr": base_llr,
        "gap_over_base": round(float(b_llr) - float(base_llr), 5) if (b_llr is not None and base_llr is not None) else None,
        "reasons": reasons,
    }


def mean_nll_for_texts(
    model, tok, texts: list[str], *, max_len: int = 1024, device: str = "cuda", mode: str = "base", rd=None,
) -> list[float]:
    """Compute token-mean NLL in either plain-text `base` mode or exact Inkling2 empty-thinking `chat` mode."""
    import torch

    nlls: list[float] = []
    if mode == "chat":
        from tml_renderers import chat as tml_chat
        from train import TML_TRANSITION, _find_subseq
        assert rd is not None, "chat mode requires Inkling2 renderer"
    with torch.no_grad():
        for txt in texts:
            if mode == "chat":
                msgs = [
                    tml_chat.Message(
                        author=tml_chat.Author(tml_chat.AuthorKind.User),
                        content=tml_chat.Text("Write a short prose passage covering these points:\n* Express the author's perspective cleanly."),
                    ),
                    tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking("")),
                    tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text(txt)),
                    tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()),
                ]
                ex = rd.render_for_sft(msgs)[0]
                ids = [t for s in ex.input_token_spans for t in s.span.tokens][:max_len]
                weights = list(ex.per_token_loss_weight_unshifted)[:max_len]
                first_loss = next((i for i, w in enumerate(weights) if w > 0), -1)
                trans_rel = _find_subseq(ids[first_loss:], TML_TRANSITION) if first_loss >= 0 else -1
                if first_loss < 0 or trans_rel < 0:
                    nlls.append(float("nan"))
                    continue
                reply_start = first_loss + trans_rel + len(TML_TRANSITION)
                labels = [-100 if i < reply_start else ids[i] for i in range(len(ids))]
                if sum(1 for y in labels[1:] if y != -100) < 4:
                    nlls.append(float("nan"))
                    continue
            else:
                ids = list(tok.encode_ordinary(txt))[:max_len]
                if len(ids) < 6:
                    nlls.append(float("nan"))
                    continue
                labels = ids
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            y = torch.tensor(labels, dtype=torch.long, device=device).unsqueeze(0)
            loss = model(input_ids=x, labels=y).loss
            nlls.append(float(loss.detach().item()))
    return nlls


def summarize_llr(pairs: list[tuple[str, float, float]]) -> dict:
    """Compute mean Echo-LLR = mean(nll_base - nll_book) and SE across valid items."""
    diffs = [nb - nk for _, nb, nk in pairs if math.isfinite(nb) and math.isfinite(nk)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "llr_mean": None, "llr_se": None, "nll_base_mean": None, "nll_book_mean": None}
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    nb_m = sum(nb for _, nb, nk in pairs if math.isfinite(nb) and math.isfinite(nk)) / n
    nk_m = sum(nk for _, nb, nk in pairs if math.isfinite(nb) and math.isfinite(nk)) / n
    return {
        "n": n,
        "llr_mean": round(mean, 5),
        "llr_se": round(se, 5),
        "nll_base_mean": round(nb_m, 4),
        "nll_book_mean": round(nk_m, 4),
    }


def main() -> None:
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import torch
    from tml_renderers import renderers as tml_renderers
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from merge import load_adapter_factors, sum_target_delta

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="HF BF16 base/instruct model dir")
    ap.add_argument("--book-adapter", type=Path, required=True, help="Book-only LoRA adapter dir (e.g. stoic-musonius_echo_voice/adapter)")
    ap.add_argument("--inputs", nargs="+", required=True, help="tag=path.jsonl pairs to score")
    ap.add_argument("--sanity-book-jsonl", type=Path, default=None, help="Optional held-out book passages JSONL to verify book_llr > base_llr")
    ap.add_argument("--strict-sanity", action="store_true", help="Exit non-zero if --sanity-book-jsonl fails sanity check")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["base", "chat"], default="chat", help="Match book adapter training mode: 'base' for plain-text Base adapter, 'chat' for empty-thinking Inkling2 chat adapter")
    ap.add_argument("--effort", type=float, default=0.4, help="Inkling2 renderer effort in chat mode (default: 0.4)")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--coef", type=float, default=1.0)
    a = ap.parse_args()

    t0 = time.time()
    all_sets: dict[str, list[tuple[str, str]]] = {}
    for spec in a.inputs:
        tag, p_str = spec.split("=", 1)
        all_sets[tag] = extract_replies(Path(p_str))
    if a.sanity_book_jsonl is not None:
        all_sets["_sanity_heldout_book"] = extract_replies(a.sanity_book_jsonl)[:24]

    model, _ = FastModel.from_pretrained(str(a.model), max_seq_length=a.max_len, load_in_4bit=False, dtype=torch.bfloat16)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    rd = tml_renderers.Inkling2(effort=a.effort)
    tok = rd.tokenizer

    # Pass 1: base model NLL across all reply sets
    base_nlls: dict[str, list[float]] = {}
    for tag, items in all_sets.items():
        base_nlls[tag] = mean_nll_for_texts(model, tok, [txt for _, txt in items], max_len=a.max_len, mode=a.mode, rd=rd)

    # Apply book adapter in-place (fp32->bf16) once, asserting 100% key coverage before Pass 2
    num_experts = int(model.config.text_config.n_routed_experts)
    factors = load_adapter_factors(a.book_adapter, num_experts)
    resolved = [("book", float(a.coef), factors)]
    matched = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "language_model." not in name:
                continue
            tail = name.split("language_model.", 1)[1]
            if tail.endswith(".weight") and ".self_attn." in tail:
                canon = tail.removesuffix(".weight")
            elif ".mlp.experts." in tail:
                canon = tail
            else:
                continue
            delta = sum_target_delta(resolved, canon, str(param.device))
            if delta is not None:
                param.copy_((param.float() + delta).to(param.dtype))
                matched += 1
    assert matched == len(factors), f"Echo adapter key mismatch: matched {matched}/{len(factors)} keys"

    results: dict[str, dict] = {}
    for tag, items in all_sets.items():
        book_nlls = mean_nll_for_texts(model, tok, [txt for _, txt in items], max_len=a.max_len, mode=a.mode, rd=rd)
        triples = [(iid, nb, nk) for (iid, _), nb, nk in zip(items, base_nlls[tag], book_nlls)]
        summary = summarize_llr(triples)
        summary["per_item"] = [
            {"id": iid, "llr": round(nb - nk, 5), "nll_base": round(nb, 4), "nll_book": round(nk, 4)}
            for iid, nb, nk in triples if math.isfinite(nb) and math.isfinite(nk)
        ]
        results[tag] = summary
        print(f"ECHO_LLR {tag:36s}: n={summary['n']:2d} llr={summary['llr_mean']:+.5f} +- {summary['llr_se']:.5f}", flush=True)

    sanity = None
    if "_sanity_heldout_book" in results:
        base_ref = results.get("base") or results.get("orig") or results.get("_shared_orig_eff04")
        sanity = check_sanity_book_llr(results["_sanity_heldout_book"], base_ref)
        print(f"ECHO_LLR_SANITY: {json.dumps(sanity)}", flush=True)
        if a.strict_sanity and not sanity["passed"]:
            raise RuntimeError(f"Echo-LLR sanity check failed: {sanity}")

    payload = {
        "model": str(a.model),
        "book_adapter": str(a.book_adapter),
        "mode": a.mode,
        "effort": a.effort,
        "matched_keys": matched,
        "coef": a.coef,
        "elapsed_s": round(time.time() - t0, 1),
        "sanity_check": sanity,
        "scores": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"ECHO_LLR_DONE -> {a.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
