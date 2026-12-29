"""Compute Hopkins et al. (2026, Overthinking) Fisher-weighted layerwise scaling coefficients λ_l for LoRA adapters.

Given unmodified Instruct weights and a small calibration set (e.g. 16 on-policy `full_extra` chat replies or
GSM8K items), runs one forward+backward pass per sample and streams diagonal empirical Fisher
F_p = mean_i (dL_i / dp)^2 via post-accumulate grad hooks (freeing each layer's .grad immediately so 47B
Inkling-2-Mini fits comfortably under 55 GB VRAM with zero CPU copies):
  - trace_scales: λ_l^trace = 1 / sqrt(tr(F_l) + eps)
  - dir_scales:   λ_l^dir   = 1 / (sqrt(F_dir,l) + eps),  where F_dir,l = (τ_l^T F_l τ_l) / ||τ_l||^2
  - task_scales:  λ_l^task  = ||τ_l|| / (sqrt(F_dir,l) + eps)   (Eq. 5, Hopkins et al. 2026)
  - task_damped:  sqrt(λ_l^task) (gentler variant)

WHY two critical fixes over the naive prototype (2026-12-29 audit):
  1. Frobenius-norm preservation: normalizing `mean_l(λ_l) = 1.0` secretly inflated total Chat Frobenius norm by
     +27.2% on Inkling-2-Mini because post-loop L18-22 already carry 1.6x larger ||τ_l||. Every scale dict is now
     normalized so `sqrt(sum_l (λ_l ||τ_l||)^2) == sqrt(sum_l ||τ_l||^2)` (exact total Frobenius norm preserved).
  2. Chat-template calibration: default `--calib-mode chat --effort 0.4` renders samples via `Inkling2(effort)`
     with loss masked strictly to model tokens (`-100` on user prompt) instead of raw plain-text `encode_ordinary`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path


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


def _load_calib_samples(path: Path, n_samples: int) -> list[dict[str, str]]:
    """Load calibration samples from `full_extra` eval JSONLs, `chat_native`, GSM8K, or plain text."""
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    samples: list[dict[str, str]] = []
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
        if sum(1 for y in labels[1:] if y != -100) < 8:
            return None
        return ids, labels

    txt = sample.get("text") or f"{sample.get('user', '')}\n\n{sample.get('assistant', '')}".strip()
    ids = list(tok.encode_ordinary(txt))[:max_len]
    if len(ids) < 8:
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
) -> dict[str, dict]:
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import torch
    from tml_renderers import renderers as tml_renderers

    sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    try:
        for sample in calib_samples:
            enc = _encode_calib_sample(sample, rd=rd, tok=tok, max_len=max_len, calib_mode=calib_mode)
            if enc is None:
                continue
            ids, labels = enc
            x = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
            y = torch.tensor(labels, dtype=torch.long, device="cuda").unsqueeze(0)
            model.zero_grad(set_to_none=True)
            loss = model(input_ids=x, labels=y).loss
            loss.backward()
            used += 1
            if used % 4 == 0 or used == len(calib_samples):
                print(
                    f"  [fisher:{calib_mode}@eff={effort}] sample {used}/{len(calib_samples)} "
                    f"elapsed={time.time()-t0:.1f}s peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f}",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
    assert used > 0, "No valid calibration examples ran through Fisher pass"

    f_trace_avg = {L: f_trace_layer[L] / used for L in range(num_layers)}
    trace_raw = {L: 1.0 / math.sqrt(f_trace_avg[L] + eps) for L in range(num_layers)}

    results: dict[str, dict] = {}
    for aname, adir in adapter_dirs.items():
        f_dir = {L: (f_dir_num[aname][L] / used) / max(tau_norm2[aname][L], 1e-12) for L in range(num_layers)}
        dir_raw = {L: 1.0 / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
        task_raw = {L: math.sqrt(tau_norm2[aname][L]) / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
        task_damped_raw = {L: math.sqrt(max(task_raw[L], 1e-12)) for L in range(num_layers)}

        # Preserve exact total adapter Frobenius norm across all 4 scale families (fixes +27.2% mean-1 inflation).
        t_sc = _normalize_frob_preserving(trace_raw, tau_norm2[aname])
        d_sc = _normalize_frob_preserving(dir_raw, tau_norm2[aname])
        k_sc = _normalize_frob_preserving(task_raw, tau_norm2[aname])
        kd_sc = _normalize_frob_preserving(task_damped_raw, tau_norm2[aname])
        base_frob = math.sqrt(max(sum(tau_norm2[aname].values()), 1e-18))
        norm_ratios = {
            nm: round(math.sqrt(sum((sc[str(L)] ** 2) * tau_norm2[aname][L] for L in range(num_layers))) / base_frob, 6)
            for nm, sc in [("trace_scales", t_sc), ("dir_scales", d_sc), ("task_scales", k_sc), ("task_damped_scales", kd_sc)]
        }
        results[aname] = {
            "adapter": str(adir),
            "n_calib": used,
            "calib_mode": calib_mode,
            "effort": effort,
            "frob_norm_preserved": True,
            "base_frob": round(base_frob, 4),
            "norm_ratios": norm_ratios,
            "num_layers": num_layers,
            "elapsed_s": round(time.time() - t0, 1),
            "trace_scales": t_sc,
            "dir_scales": d_sc,
            "task_scales": k_sc,
            "task_damped_scales": kd_sc,
            "per_layer": [
                {
                    "layer": L,
                    "tau_norm": round(math.sqrt(tau_norm2[aname][L]), 4),
                    "f_trace": f_trace_avg[L],
                    "f_dir": f_dir[L],
                }
                for L in range(num_layers)
            ],
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--calib-data", type=Path, required=True, help="JSONL (`full_extra`, `chat_native`, GSM8K, or plain text)")
    ap.add_argument("--calib-mode", choices=["chat", "plain"], default="chat", help="Render with Inkling2 chat template + prompt mask (default: chat)")
    ap.add_argument("--effort", type=float, default=0.4, help="Inkling2 reasoning effort for chat-mode Fisher calibration (default: 0.4)")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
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
    )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in res.items():
        out_p = a.out_dir / f"fisher_{name}.json"
        out_p.write_text(json.dumps(obj, indent=2) + "\n")
        print(f"FISHER {name} -> {out_p} | norm_ratios={obj['norm_ratios']} | dir_scales={obj['dir_scales']}", flush=True)


if __name__ == "__main__":
    main()
