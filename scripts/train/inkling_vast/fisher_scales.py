"""Compute Hopkins et al. (2026, Overthinking) Fisher-weighted layerwise scaling coefficients λ_l for LoRA adapters.

Given unmodified Instruct weights and a small calibration set (e.g. 16 GSM8K/dev prompts), runs one forward+backward
pass per sample and streams diagonal empirical Fisher F_p = mean_i (dL_i / dp)^2 via post-accumulate grad hooks
(freeing each layer's .grad immediately so 47B Inkling-2-Mini fits comfortably under 55 GB VRAM with zero CPU copies):
  - trace_scales: λ_l^trace = 1 / sqrt(tr(F_l) + eps)
  - dir_scales:   λ_l^dir   = 1 / (sqrt(F_dir,l) + eps),  where F_dir,l = (τ_l^T F_l τ_l) / ||τ_l||^2
  - task_scales:  λ_l^task  = ||τ_l|| / (sqrt(F_dir,l) + eps)   (Eq. 5, Hopkins et al. 2026)
  - task_damped:  sqrt(λ_l^task) (gentler variant)
All normalized so mean_l λ_l = 1.0, ready to pass to `merge.py --layer-scales chat=fisher_chat.json:task_scales`.
"""
from __future__ import annotations

import unsloth  # noqa: E402, F401
from unsloth import FastModel  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from tml_renderers import renderers as tml_renderers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge import load_adapter_factors, sum_target_delta  # noqa: E402


def _normalize_mean_one(vals: dict[int, float]) -> dict[str, float]:
    mean_v = sum(vals.values()) / max(1, len(vals))
    if mean_v <= 0:
        return {str(k): 1.0 for k in sorted(vals)}
    return {str(k): round(v / mean_v, 5) for k, v in sorted(vals.items())}


def _load_calib_texts(path: Path, n_samples: int) -> list[str]:
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    texts: list[str] = []
    for r in rows:
        if r.get("text"):
            t = str(r["text"]).strip()
        elif r.get("question"):
            ans = str(r.get("answer") or "")
            t = f"{r['question']}\n\n{ans}".strip()
        elif r.get("turns"):
            t = str(r["turns"][0]).strip()
        else:
            continue
        if t:
            texts.append(t)
        if len(texts) >= n_samples:
            break
    assert texts, f"No calibration texts extracted from {path}"
    return texts


def compute_fisher_scales(
    model_dir: Path,
    calib_texts: list[str],
    adapter_dirs: dict[str, Path],
    *,
    max_len: int = 512,
    tokenizer_name: str | None = None,
    eps: float = 1e-8,
) -> dict[str, dict]:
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
    tau_norm2: dict[str, dict[int, float]] = {}
    f_dir_num: dict[str, dict[int, float]] = {}
    for aname, adir in adapter_dirs.items():
        factors = load_adapter_factors(adir, num_experts)
        adapter_resolved[aname] = [(aname, 1.0, factors)]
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
            for canon, (L, param) in tracked.items():
                delta = sum_target_delta(resolved, canon, str(param.device))
                if delta is not None:
                    tau_norm2[aname][L] += float(delta.float().pow(2).sum().item())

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

    rd_tok = tml_renderers.Inkling2(effort=0.7).tokenizer
    used = 0
    try:
        for txt in calib_texts:
            ids = list(rd_tok.encode_ordinary(txt))[:max_len]
            if len(ids) < 8:
                continue
            x = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
            model.zero_grad(set_to_none=True)
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            used += 1
            if used % 4 == 0 or used == len(calib_texts):
                print(f"  [fisher] sample {used}/{len(calib_texts)} elapsed={time.time()-t0:.1f}s peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True)
    finally:
        for h in handles:
            h.remove()
    assert used > 0, "No valid calibration examples ran through Fisher pass"

    f_trace_avg = {L: f_trace_layer[L] / used for L in range(num_layers)}
    trace_raw = {L: 1.0 / math.sqrt(f_trace_avg[L] + eps) for L in range(num_layers)}
    trace_scales = _normalize_mean_one(trace_raw)

    results: dict[str, dict] = {}
    for aname, adir in adapter_dirs.items():
        f_dir = {L: (f_dir_num[aname][L] / used) / max(tau_norm2[aname][L], 1e-12) for L in range(num_layers)}
        dir_raw = {L: 1.0 / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
        task_raw = {L: math.sqrt(tau_norm2[aname][L]) / (math.sqrt(f_dir[L]) + eps) for L in range(num_layers)}
        task_damped_raw = {L: math.sqrt(max(task_raw[L], 1e-12)) for L in range(num_layers)}
        results[aname] = {
            "adapter": str(adir),
            "n_calib": used,
            "num_layers": num_layers,
            "elapsed_s": round(time.time() - t0, 1),
            "trace_scales": trace_scales,
            "dir_scales": _normalize_mean_one(dir_raw),
            "task_scales": _normalize_mean_one(task_raw),
            "task_damped_scales": _normalize_mean_one(task_damped_raw),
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
    ap.add_argument("--calib-data", type=Path, required=True, help="JSONL with text/question/turns for Fisher pass")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--adapters", nargs="+", required=True, help="name=adapter_dir pairs")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    adapter_dirs: dict[str, Path] = {}
    for raw in a.adapters:
        name, path_s = raw.split("=", 1)
        adapter_dirs[name] = Path(path_s)
    texts = _load_calib_texts(a.calib_data, a.n_samples)
    res = compute_fisher_scales(
        a.model, texts, adapter_dirs, max_len=a.max_len, tokenizer_name=a.tokenizer,
    )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in res.items():
        out_p = a.out_dir / f"fisher_{name}.json"
        out_p.write_text(json.dumps(obj, indent=2) + "\n")
        print(f"FISHER {name} -> {out_p} | task_scales={obj['task_scales']}", flush=True)


if __name__ == "__main__":
    main()
