"""Compute Hopkins et al. (2026, Overthinking) Fisher-weighted layerwise scaling coefficients λ_l for LoRA adapters.

Given unmodified Instruct weights and a calibration set (e.g. 256 MMLU items per Overthinking §3.2, or on-policy
`full_extra` chat replies), runs one forward+backward pass per sample and streams diagonal empirical Fisher
F_p = mean_i (dL_i / dp)^2 via post-accumulate grad hooks (freeing each layer's .grad immediately so 47B
Inkling-2-Mini fits comfortably under 55 GB VRAM with zero CPU copies):
  - trace_scales / trace_loop_scales: λ_l^trace = 1 / sqrt(tr(F_l) + eps)                     (Eq. 3)
  - dir_scales / dir_loop_scales:     λ_l^dir   = 1 / (sqrt(F_dir,l) + eps)                   (Eq. 4)
  - task_scales / task_loop_scales:   λ_l^task  = ||τ_l|| / (sqrt(F_dir,l) + eps)             (Eq. 5)
  - task_loop_clamped_scales:         task_loop_scales clamped to [clamp_lo, clamp_hi] + Frob-renormed
  - freeze_last_5_scales / linear_decay_scales: Overthinking §3.2 heuristic baselines (Frob-preserved)

WHY three critical fixes over the naive prototype (2026-12-29 audits):
  1. Frobenius-norm preservation: normalizing `mean_l(λ_l) = 1.0` secretly inflated total Chat Frobenius norm by
     +27.2% on Inkling-2-Mini because post-loop L18-22 already carry 1.6x larger ||τ_l||. Every scale dict is now
     normalized so `sqrt(sum_l (λ_l ||τ_l||)^2) == sqrt(sum_l ||τ_l||^2)` (exact total Frobenius norm preserved).
  2. Chat-template calibration: default `--calib-mode chat --effort 0.4` renders samples via `Inkling2(effort)`
     with loss masked strictly to model tokens (`-100` on user prompt) instead of raw plain-text `encode_ordinary`.
  3. Looped-MoE K² gradient correction: Inkling-2-Mini executes shared core layers `L6–L17` for `K=3` passes
     (`text_config.loop_config`), summing gradients across K passes so `(∂L/∂W)²` jumps ~K²=9x (empirically 9.56x
     on `f_dir`). Dividing looped-layer `F_trace`/`F_dir` by `K²` restores balanced core weights without crushing
     character/identity layers (`L6–L17`: 0.34–0.59 -> ~0.67–1.22) while still protecting pinch layers (`L12`, `L23`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any


def _normalize_mean_one(vals: dict[int, float]) -> dict[str, float]:
    mean_v = sum(vals.values()) / max(1, len(vals))
    if mean_v <= 0:
        return {str(k): 1.0 for k in sorted(vals)}
    return {str(k): round(v / mean_v, 5) for k, v in sorted(vals.items())}


def _normalize_frob_preserving(raw_scales: dict[int, float], tau_norm2: dict[int, float]) -> dict[str, float]:
    """Normalize λ_l so total adapter Frobenius norm `sqrt(sum_l (λ_l ||τ_l||)^2)` equals unscaled `||τ||`."""
    base_n2 = sum(max(0.0, float(tau_norm2.get(L, 0.0))) for L in raw_scales)
    scaled_n2 = sum((float(v) ** 2) * max(0.0, float(tau_norm2.get(L, 0.0))) for L, v in raw_scales.items())
    if base_n2 <= 1e-18 or scaled_n2 <= 1e-18:
        return _normalize_mean_one(raw_scales)
    z = math.sqrt(scaled_n2 / base_n2)
    return {str(k): round(float(v) / z, 5) for k, v in sorted(raw_scales.items())}


def _clamp_frob_preserving(
    raw_scales: dict[int, float], tau_norm2: dict[int, float], *, lo: float = 0.7, hi: float = 1.3
) -> dict[str, float]:
    """Normalize to unit Frobenius ratio, clamp each λ_l into [lo, hi], then re-normalize Frobenius norm."""
    normed = _normalize_frob_preserving(raw_scales, tau_norm2)
    clamped = {int(k): max(lo, min(hi, float(v))) for k, v in normed.items()}
    return _normalize_frob_preserving(clamped, tau_norm2)


def _extract_loop_info(text_config: Any, num_layers: int) -> dict[str, int]:
    """Extract `(core_start, core_end, num_passes)` from HF `text_config` (handles Inkling2 looped MoE + non-looped)."""
    lc = getattr(text_config, "loop_config", None)
    if lc is None and isinstance(text_config, dict):
        lc = text_config.get("loop_config")

    def _get(obj: Any, key: str, default: int = 0) -> int:
        if obj is None:
            return default
        val = obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
        return default if val is None else int(val)

    cs = _get(lc, "core_start", _get(text_config, "loop_layer_index_start", 0))
    ce = _get(lc, "core_end", _get(text_config, "loop_layer_index_end", 0))
    np = _get(lc, "num_passes", _get(text_config, "loop_num_passes", 1))
    if np <= 1 or not (0 <= cs < ce <= num_layers):
        return {"core_start": 0, "core_end": 0, "num_passes": 1}
    return {"core_start": cs, "core_end": ce, "num_passes": np}


def _compute_scale_families(
    tau_norm2: dict[int, float],
    f_trace_avg: dict[int, float],
    f_dir: dict[int, float],
    *,
    num_layers: int,
    loop_info: dict[str, int] | None = None,
    eps: float = 1e-8,
    clamp_lo: float = 0.7,
    clamp_hi: float = 1.3,
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[int, float], dict[int, float]]:
    """Compute all Frobenius-norm-preserved Fisher + loop-corrected + Overthinking heuristic scale families."""
    li = loop_info or {"core_start": 0, "core_end": 0, "num_passes": 1}
    cs, ce, npasses = int(li["core_start"]), int(li["core_end"]), max(1, int(li["num_passes"]))
    k_div = {L: float(npasses ** 2) if (npasses > 1 and cs <= L < ce) else 1.0 for L in range(num_layers)}
    f_trace_loop = {L: f_trace_avg[L] / k_div[L] for L in range(num_layers)}
    f_dir_loop = {L: f_dir[L] / k_div[L] for L in range(num_layers)}

    trace_raw = {L: 1.0 / math.sqrt(f_trace_avg[L] + eps) for L in range(num_layers)}
    dir_raw = {L: 1.0 / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
    task_raw = {L: math.sqrt(tau_norm2[L]) / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
    task_damped_raw = {L: math.sqrt(max(task_raw[L], 1e-12)) for L in range(num_layers)}

    trace_loop_raw = {L: 1.0 / math.sqrt(f_trace_loop[L] + eps) for L in range(num_layers)}
    dir_loop_raw = {L: 1.0 / (math.sqrt(f_dir_loop[L]) + eps) for L in range(num_layers)}
    task_loop_raw = {L: math.sqrt(tau_norm2[L]) / (math.sqrt(f_dir_loop[L]) + eps) for L in range(num_layers)}

    # Overthinking §3.2 heuristics (Frobenius-preserved): freeze last 5 layers (or last 1 on tiny <8L smoke models) & linear decay.
    n_freeze = 5 if num_layers >= 8 else max(1, num_layers // 3)
    freeze_last_5_raw = {L: 0.0 if L >= num_layers - n_freeze else 1.0 for L in range(num_layers)}
    linear_decay_raw = {L: 1.0 - (L / max(1, num_layers - 1)) for L in range(num_layers)}

    scales: dict[str, dict[str, float]] = {
        "trace_scales": _normalize_frob_preserving(trace_raw, tau_norm2),
        "dir_scales": _normalize_frob_preserving(dir_raw, tau_norm2),
        "task_scales": _normalize_frob_preserving(task_raw, tau_norm2),
        "task_damped_scales": _normalize_frob_preserving(task_damped_raw, tau_norm2),
        "trace_loop_scales": _normalize_frob_preserving(trace_loop_raw, tau_norm2),
        "dir_loop_scales": _normalize_frob_preserving(dir_loop_raw, tau_norm2),
        "dir_loop_clamped_scales": _clamp_frob_preserving(dir_loop_raw, tau_norm2, lo=clamp_lo, hi=clamp_hi),
        "task_loop_scales": _normalize_frob_preserving(task_loop_raw, tau_norm2),
        "task_loop_clamped_scales": _clamp_frob_preserving(task_loop_raw, tau_norm2, lo=clamp_lo, hi=clamp_hi),
        "freeze_last_5_scales": _normalize_frob_preserving(freeze_last_5_raw, tau_norm2),
        "linear_decay_scales": _normalize_frob_preserving(linear_decay_raw, tau_norm2),
    }
    base_frob = math.sqrt(max(sum(tau_norm2.values()), 1e-18))
    norm_ratios = {
        nm: round(math.sqrt(sum((sc[str(L)] ** 2) * tau_norm2[L] for L in range(num_layers))) / base_frob, 6)
        for nm, sc in scales.items()
    }
    return scales, norm_ratios, f_trace_loop, f_dir_loop


def _load_calib_samples(path: Path, n_samples: int) -> list[dict[str, str]]:
    """Load calibration samples from `full_extra`, `chat_native`, MMLU (`question`+`choices`+`answer`), GSM8K, or plain text."""
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    samples: list[dict[str, str]] = []
    letters = ["A", "B", "C", "D"]
    for r in rows:
        if r.get("turns") and isinstance(r["turns"], list):
            last = r["turns"][-1]
            if isinstance(last, dict) and last.get("user") and last.get("assistant"):
                samples.append({
                    "user": str(last["user"]).strip(),
                    "thinking": str(last.get("thinking") or "").strip(),
                    "assistant": str(last["assistant"]).strip(),
                })
            elif isinstance(last, str) and last.strip():
                samples.append({"text": last.strip()})
            else:
                continue
        elif r.get("user") and (r.get("reply") or r.get("assistant")):
            samples.append({
                "user": str(r["user"]).strip(),
                "thinking": str(r.get("thinking") or r.get("reasoning") or "").strip(),
                "assistant": str(r.get("reply") or r.get("assistant")).strip(),
            })
        elif r.get("question") and isinstance(r.get("choices"), list) and r.get("answer") is not None:
            choices = [str(c) for c in r["choices"]]
            ans_idx = int(r["answer"]) if isinstance(r["answer"], int) or str(r["answer"]).isdigit() else 0
            ans_letter = letters[ans_idx] if 0 <= ans_idx < len(letters) else str(r["answer"])
            ans_text = choices[ans_idx] if 0 <= ans_idx < len(choices) else ""
            c_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices[: len(letters)]))
            samples.append({
                "user": f"{str(r['question']).strip()}\n\n{c_str}\n\nAnswer with the correct option.",
                "thinking": "",
                "assistant": f"The correct answer is {ans_letter}. {ans_text}".strip(),
            })
        elif r.get("question") and r.get("answer"):
            samples.append({
                "user": str(r["question"]).strip(),
                "thinking": "",
                "assistant": str(r["answer"]).strip(),
            })
        elif r.get("text"):
            t = str(r["text"]).strip()
            if t:
                samples.append({"text": t})
        else:
            continue
        if len(samples) >= n_samples:
            break
    assert samples, f"No calibration samples extracted from {path}"
    return samples


def _encode_calib_sample(
    sample: dict[str, str], *, rd, tok, max_len: int, calib_mode: str
) -> tuple[list[int], list[int]] | None:
    """Return `(input_ids, labels)` using Inkling2 chat template (`-100` on prompt) or plain text."""
    if calib_mode == "chat" and "user" in sample and "assistant" in sample:
        from tml_renderers import chat as tml_chat

        msgs = [tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.User), content=tml_chat.Text(sample["user"]))]
        msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking(sample.get("thinking") or "")))
        msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text(sample["assistant"])))
        msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()))
        ex = rd.render_for_sft(msgs)[0]
        ids = [t for s in ex.input_token_spans for t in s.span.tokens][:max_len]
        weights = list(ex.per_token_loss_weight_unshifted)[:max_len]
        labels = [ids[i] if weights[i] > 0 else -100 for i in range(len(ids))]
        if sum(1 for y in labels[1:] if y != -100) < 2:
            return None
        return ids, labels

    txt = sample.get("text") or f"{sample.get('user', '')}\n\n{sample.get('assistant', '')}".strip()
    ids = list(tok.encode_ordinary(txt))[:max_len]
    if len(ids) < 4:
        return None
    return ids, ids


def compute_fisher_scales(
    model_dir: Path,
    calib_samples: list[dict[str, str]],
    adapter_dirs: dict[str, Path],
    *,
    max_len: int = 512,
    tokenizer_name: str | None = None,
    eps: float = 1e-8,
    calib_mode: str = "chat",
    effort: float = 0.4,
    clamp_lo: float = 0.7,
    clamp_hi: float = 1.3,
) -> dict[str, dict]:
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import torch
    from tml_renderers import renderers as tml_renderers

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sys as _sys
    _parent = str(Path(__file__).resolve().parents[1])
    if _parent not in _sys.path:
        _sys.path.insert(0, _parent)
    from merge import load_adapter_factors, sum_target_delta

    t0 = time.time()
    load_kw = {"max_seq_length": max_len, "load_in_4bit": False, "dtype": torch.bfloat16}
    if tokenizer_name:
        load_kw["tokenizer_name"] = tokenizer_name
    model, _ = FastModel.from_pretrained(str(model_dir), **load_kw)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    num_layers = int(model.config.text_config.num_hidden_layers)
    num_experts = int(model.config.text_config.n_routed_experts)
    loop_info = _extract_loop_info(model.config.text_config, num_layers)

    # Pre-load LoRA factors on CPU (tiny) and compute exact per-layer ||τ_l||^2 once.
    adapter_resolved: dict[str, list[tuple[str, float, dict]]] = {}
    adapter_nkeys: dict[str, int] = {}
    tau_norm2: dict[str, dict[int, float]] = {}
    f_dir_num: dict[str, dict[int, float]] = {}
    for aname, adir in adapter_dirs.items():
        factors = load_adapter_factors(adir, num_experts)
        adapter_resolved[aname] = [(aname, 1.0, factors)]
        adapter_nkeys[aname] = len(factors)
        tau_norm2[aname] = {L: 0.0 for L in range(num_layers)}
        f_dir_num[aname] = {L: 0.0 for L in range(num_layers)}

    tracked: dict[str, tuple[int, torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if "language_model." not in name:
            param.requires_grad_(False)
            continue
        tail = name.split("language_model.", 1)[1]
        lm = re.search(r"layers\.(\d+)\.", tail)
        if not lm:
            param.requires_grad_(False)
            continue
        if tail.endswith(".weight") and ".self_attn." in tail:
            canon = tail.removesuffix(".weight")
        elif ".mlp.experts." in tail:
            canon = tail
        else:
            param.requires_grad_(False)
            continue
        param.requires_grad_(True)
        tracked[canon] = (int(lm.group(1)), param)
    assert tracked, "No attention/expert parameters matched for Fisher pass"

    with torch.no_grad():
        for aname, resolved in adapter_resolved.items():
            matched = 0
            for canon, (L, param) in tracked.items():
                delta = sum_target_delta(resolved, canon, str(param.device))
                if delta is not None:
                    tau_norm2[aname][L] += float(delta.float().pow(2).sum().item())
                    matched += 1
            assert matched == adapter_nkeys[aname], (
                f"Fisher adapter key mismatch for {aname}: matched {matched}/{adapter_nkeys[aname]} keys"
            )

    f_trace_layer = {L: 0.0 for L in range(num_layers)}
    handles = []

    # Stream diagonal Fisher layer-by-layer inside post-accumulate hooks and immediately free param.grad (saves ~46 GB VRAM).
    def _make_hook(canon_k: str, layer_k: int):
        def _hook(p: torch.nn.Parameter) -> None:
            if p.grad is None:
                return
            with torch.no_grad():
                g2 = p.grad.detach().float().pow(2)
                f_trace_layer[layer_k] += float(g2.sum().item())
                dev_s = str(g2.device)
                for aname, resolved in adapter_resolved.items():
                    delta = sum_target_delta(resolved, canon_k, dev_s)
                    if delta is not None:
                        f_dir_num[aname][layer_k] += float((g2 * delta.float().pow(2)).sum().item())
                p.grad = None
        return _hook

    for canon, (L, param) in tracked.items():
        handles.append(param.register_post_accumulate_grad_hook(_make_hook(canon, L)))

    rd = tml_renderers.Inkling2(effort=effort)
    tok = rd.tokenizer
    used = 0
    skipped = 0
    log_every = max(4, len(calib_samples) // 16)
    try:
        for sample in calib_samples:
            enc = _encode_calib_sample(sample, rd=rd, tok=tok, max_len=max_len, calib_mode=calib_mode)
            if enc is None:
                skipped += 1
                continue
            ids, labels = enc
            x = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
            y = torch.tensor(labels, dtype=torch.long, device="cuda").unsqueeze(0)
            model.zero_grad(set_to_none=True)
            loss = model(input_ids=x, labels=y).loss
            loss.backward()
            used += 1
            if used % log_every == 0 or used == len(calib_samples) - skipped:
                print(
                    f"  [fisher:{calib_mode}@eff={effort}] sample {used}/{len(calib_samples)} "
                    f"(skip={skipped}) elapsed={time.time()-t0:.1f}s peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f}",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
    assert used > 0, "No valid calibration examples ran through Fisher pass"

    f_trace_avg = {L: f_trace_layer[L] / used for L in range(num_layers)}

    results: dict[str, dict] = {}
    for aname, adir in adapter_dirs.items():
        f_dir = {L: (f_dir_num[aname][L] / used) / max(tau_norm2[aname][L], 1e-12) for L in range(num_layers)}
        scales, norm_ratios, f_trace_loop, f_dir_loop = _compute_scale_families(
            tau_norm2[aname], f_trace_avg, f_dir,
            num_layers=num_layers, loop_info=loop_info, eps=eps, clamp_lo=clamp_lo, clamp_hi=clamp_hi,
        )
        base_frob = math.sqrt(max(sum(tau_norm2[aname].values()), 1e-18))
        results[aname] = {
            "adapter": str(adir),
            "n_calib": used,
            "n_skipped": skipped,
            "calib_mode": calib_mode,
            "effort": effort,
            "loop_info": loop_info,
            "clamp_bounds": [clamp_lo, clamp_hi],
            "frob_norm_preserved": True,
            "base_frob": round(base_frob, 4),
            "norm_ratios": norm_ratios,
            "num_layers": num_layers,
            "elapsed_s": round(time.time() - t0, 1),
            **scales,
            "per_layer": [
                {
                    "layer": L,
                    "tau_norm": round(math.sqrt(tau_norm2[aname][L]), 4),
                    "f_trace": f_trace_avg[L],
                    "f_dir": f_dir[L],
                    "f_trace_loop": f_trace_loop[L],
                    "f_dir_loop": f_dir_loop[L],
                }
                for L in range(num_layers)
            ],
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--calib-data", type=Path, required=True, help="JSONL (`mmlu`, `full_extra`, `chat_native`, GSM8K, or plain text)")
    ap.add_argument("--calib-mode", choices=["chat", "plain"], default="chat", help="Render with Inkling2 chat template + prompt mask (default: chat)")
    ap.add_argument("--effort", type=float, default=0.4, help="Inkling2 reasoning effort for chat-mode Fisher calibration (default: 0.4)")
    ap.add_argument("--n-samples", type=int, default=256, help="Calibration samples (Overthinking §3.2 uses 256 MMLU items)")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--clamp-lo", type=float, default=0.7)
    ap.add_argument("--clamp-hi", type=float, default=1.3)
    ap.add_argument("--adapters", nargs="+", required=True, help="name=adapter_dir pairs")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    adapter_dirs: dict[str, Path] = {}
    for raw in a.adapters:
        name, path_s = raw.split("=", 1)
        adapter_dirs[name] = Path(path_s)
    samples = _load_calib_samples(a.calib_data, a.n_samples)
    res = compute_fisher_scales(
        a.model, samples, adapter_dirs,
        max_len=a.max_len, tokenizer_name=a.tokenizer,
        calib_mode=a.calib_mode, effort=a.effort,
        clamp_lo=a.clamp_lo, clamp_hi=a.clamp_hi,
    )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in res.items():
        out_p = a.out_dir / f"fisher_{name}.json"
        out_p.write_text(json.dumps(obj, indent=2) + "\n")
        print(
            f"FISHER {name} -> {out_p} | loop={obj['loop_info']} | norm_ratios={obj['norm_ratios']} "
            f"| task_loop_scales={obj['task_loop_scales']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
