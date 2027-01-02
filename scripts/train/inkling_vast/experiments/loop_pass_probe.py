"""Probe 1 (Opus gating diagnostic): Measure per-pass hidden-state dynamics inside Inkling-2-Mini's looped core.

Hooks `L_core_start` (L6) entry and `L_core_end - 1` (L17) exit across all `K = num_passes` (3)
recurrent passes at:
  - `c = 0.00` (unmodified Instruct baseline)
  - `c = 1.00` (clean grafted anchor: `base:0.32 - 20% FineWeb + chat:1.00`)
  - `c = 1.26` (exact Uniform breakdown cliff!)
  - optional factorial sub-module states `(c_attn=1.26, c_exp=0.79)` and `(c_attn=0.79, c_exp=1.26)`

Logs per-item & aggregate:
  - `h_norm[0..K]`, `h_ratio[1..K] = ||h_p|| / ||h_{p-1}||`
  - `delta_norm[1..K] = ||h_p - h_{p-1}||`, `delta_ratio = ||Δ_{p}|| / ||Δ_{p-1}||`
  - `cos_delta[p->p+1] = cos(Δ_{p+1}, Δ_p)` (tests Loop-μP's correlated-pass O(K) growth hypothesis!)
  - `pert_vs_orig[0..K] = ||h_p(state) - h_p(orig)||` and relative perturbation vs orig
  - `logit_entropy`, `logit_max`, and `kl_vs_orig` on the final token

If `||Δ_p||` and `pert_vs_orig[p]` genuinely grow across passes `1 -> 2 -> 3` at `c=1.26`,
training-time looped-core methods (Relaxed Recursive per-pass LoRAs / Loop Dropout) have a real
mechanistic target; if contractive/flat, the looped-core blow-up hypothesis is cleanly closed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any


def compute_pass_metrics(
    h_states: list,
    ref_states: list | None = None,
) -> dict[str, Any]:
    """Compute per-pass norm, update norm, update cosine, and optional perturbation vs orig.

    `h_states`: list of `[h_0, h_1, ..., h_K]`, each a float32 tensor of shape `[T, D]`.
    Computes token-mean statistics across `T` tokens (plus last-token statistics).
    """
    import torch
    import torch.nn.functional as F

    K = len(h_states) - 1
    assert K >= 1, f"Expected at least 2 states (h_0..h_K), got {len(h_states)}"

    hs = [h.detach().float() for h in h_states]
    deltas = [hs[p] - hs[p - 1] for p in range(1, K + 1)]

    h_norms = [float(h.norm(dim=-1).mean().item()) for h in hs]
    h_ratios = [float((hs[p].norm(dim=-1) / hs[p - 1].norm(dim=-1).clamp_min(1e-8)).mean().item()) for p in range(1, K + 1)]
    d_norms = [float(d.norm(dim=-1).mean().item()) for d in deltas]
    d_ratios = [
        float((deltas[p].norm(dim=-1) / deltas[p - 1].norm(dim=-1).clamp_min(1e-8)).mean().item())
        for p in range(1, K)
    ]
    cos_deltas = [
        float(F.cosine_similarity(deltas[p], deltas[p - 1], dim=-1).mean().item())
        for p in range(1, K)
    ]
    # Also compute last-token-only delta norms & cosines (where next-token cliff fires!)
    d_norms_last = [float(d[-1].norm().item()) for d in deltas]
    cos_deltas_last = [
        float(F.cosine_similarity(deltas[p][-1:], deltas[p - 1][-1:], dim=-1).item())
        for p in range(1, K)
    ]

    out: dict[str, Any] = {
        "num_passes": K,
        "n_tokens": int(hs[0].shape[0]),
        "h_norm": [round(x, 4) for x in h_norms],
        "h_ratio": [round(x, 5) for x in h_ratios],
        "delta_norm": [round(x, 4) for x in d_norms],
        "delta_ratio": [round(x, 5) for x in d_ratios],
        "cos_delta": [round(x, 5) for x in cos_deltas],
        "delta_norm_last": [round(x, 4) for x in d_norms_last],
        "cos_delta_last": [round(x, 5) for x in cos_deltas_last],
    }

    if ref_states is not None:
        rs = [r.detach().float() for r in ref_states]
        assert len(rs) == len(hs), f"ref_states len {len(rs)} != h_states len {len(hs)}"
        pert = [float((hs[p] - rs[p]).norm(dim=-1).mean().item()) for p in range(K + 1)]
        rel_pert = [
            float(((hs[p] - rs[p]).norm(dim=-1) / rs[p].norm(dim=-1).clamp_min(1e-8)).mean().item())
            for p in range(K + 1)
        ]
        pert_growth = [
            round(pert[p] / max(1e-8, pert[p - 1]), 5) for p in range(1, K + 1)
        ]
        out["pert_vs_orig"] = [round(x, 4) for x in pert]
        out["rel_pert_vs_orig"] = [round(x, 5) for x in rel_pert]
        out["pert_growth_ratio"] = pert_growth
    return out


def aggregate_metrics(per_item: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean across items for every list/scalar metric in `per_item`."""
    if not per_item:
        return {}
    agg: dict[str, Any] = {"n": len(per_item)}
    sample = per_item[0]
    for key, val in sample.items():
        if key in ("id", "group", "num_passes"):
            continue
        if isinstance(val, (int, float)) and math.isfinite(val):
            xs = [float(r[key]) for r in per_item if key in r and r[key] is not None and math.isfinite(r[key])]
            if xs:
                agg[key] = round(sum(xs) / len(xs), 5)
        elif isinstance(val, list) and val and isinstance(val[0], (int, float)):
            L = len(val)
            means = []
            for j in range(L):
                xs = [float(r[key][j]) for r in per_item if key in r and len(r[key]) == L and math.isfinite(r[key][j])]
                means.append(round(sum(xs) / len(xs), 5) if xs else float("nan"))
            agg[key] = means
    return agg


def _find_llm_layers(model):
    """Locate the ModuleList of transformer decoder layers across Inkling2 / standard HF models."""
    for path in (
        ("model", "language_model", "layers"),
        ("model", "llm", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise RuntimeError(f"Could not locate transformer layers on {type(model)}")


def capture_loop_states(
    model,
    input_ids,
    core_start: int,
    core_end: int,
    num_passes: int,
) -> tuple[list, Any]:
    """Run one forward pass capturing `[h_0, h_1, ..., h_K]` around `[core_start, core_end)` plus final-token logits."""
    import torch

    layers = _find_llm_layers(model)
    h_in: list = []
    h_out: list = []

    def _pre_hook(_mod, args):
        x = args[0] if isinstance(args, tuple) else args
        h_in.append(x[0].detach().float().cpu())

    def _post_hook(_mod, _args, output):
        x = output[0] if isinstance(output, tuple) else output
        h_out.append(x[0].detach().float().cpu())

    h1 = layers[core_start].register_forward_pre_hook(_pre_hook)
    h2 = layers[core_end - 1].register_forward_hook(_post_hook)
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits_last = out.logits[0, -1].detach().float().cpu()
    finally:
        h1.remove()
        h2.remove()

    assert len(h_in) == num_passes, f"Expected {num_passes} pre-hooks on L{core_start}, got {len(h_in)}"
    assert len(h_out) == num_passes, f"Expected {num_passes} post-hooks on L{core_end - 1}, got {len(h_out)}"
    return [h_in[0]] + h_out, logits_last


def load_probe_items(
    prompt_files: list[Path],
    trace_files: list[Path],
    rd,
    max_len: int = 512,
) -> list[dict[str, Any]]:
    """Build tokenized prompt-prefill and generated-trace probe items via exact Inkling2(effort) renderer."""
    from tml_renderers import chat as tml_chat

    items: list[dict[str, Any]] = []

    def _encode_prompt(user_msg: str, assistant_prefix: str | None = None) -> list[int]:
        msgs = [
            tml_chat.Message(
                author=tml_chat.Author(tml_chat.AuthorKind.User),
                content=tml_chat.Text(user_msg),
            )
        ]
        if assistant_prefix is None:
            spans, _ = rd.render_for_completion(msgs)
            ids = [t for s in spans for t in s.span.tokens]
        else:
            # Parse optional <think>...</think> prefix cleanly
            if "<think>" in assistant_prefix and "</think>" in assistant_prefix:
                th = assistant_prefix.split("<think>", 1)[1].split("</think>", 1)[0]
                vis = assistant_prefix.split("</think>", 1)[1]
                msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking(th)))
                if vis.strip():
                    msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text(vis)))
            else:
                msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking(assistant_prefix)))
            ex = rd.render_for_sft(msgs)[0]
            ids = [t for s in ex.input_token_spans for t in s.span.tokens]
        return ids[:max_len]

    for pf in prompt_files:
        grp = pf.stem
        for i, line in enumerate(pf.read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = str(r.get("item_id") or r.get("id") or f"{grp}_{i}")
            turns = r.get("turns") or []
            if turns and isinstance(turns[0], dict):
                prompt = str(turns[0].get("user") or turns[0].get("content") or "")
            elif turns and isinstance(turns[0], str):
                prompt = turns[0]
            else:
                prompt = str(r.get("prompt") or r.get("question") or r.get("user") or "")
            if not prompt.strip():
                continue
            ids = _encode_prompt(prompt)
            items.append({"id": f"prompt:{grp}:{iid}", "group": f"prompt_{grp}", "ids": ids})

    for tf in trace_files:
        grp = tf.stem
        for i, line in enumerate(tf.read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = str(r.get("item_id") or r.get("id") or f"{grp}_{i}")
            turns = r.get("turns") or []
            if not turns or not isinstance(turns[-1], dict):
                continue
            u = str(turns[-1].get("user") or "")
            a_txt = str(turns[-1].get("assistant") or "")
            th_txt = str(turns[-1].get("thinking") or "")
            if not u.strip() or not (a_txt.strip() or th_txt.strip()):
                continue
            prefix = f"<think>{th_txt}</think>{a_txt}" if th_txt else a_txt
            ids = _encode_prompt(u, assistant_prefix=prefix)
            items.append({"id": f"trace:{grp}:{iid}", "group": f"trace_{grp}", "ids": ids})

    return items


def _apply_delta_diff(model, resolved_new: list, resolved_old: list, num_experts: int) -> int:
    """Apply `(resolved_new - resolved_old)` in-place onto BF16 model weights with exact key matching."""
    import sys
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods"))
    from merge import sum_target_delta

    # Combine new (+coef) and old (-coef) into one additive pass to avoid drift
    combined = list(resolved_new) + [(f"__undo_{n}", -c, f) for n, c, f in resolved_old]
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
            delta = sum_target_delta(combined, canon, str(param.device))
            if delta is not None:
                param.copy_((param.float() + delta).to(param.dtype))
                matched += 1
    return matched


def main() -> None:
    import sys
    import torch
    import torch.nn.functional as F
    import unsloth  # noqa: F401
    from unsloth import FastModel
    from tml_renderers import renderers as tml_renderers

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fisher_scales import _extract_loop_info
    from merge import parse_adapter_specs

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--base-adapter", type=Path, required=True)
    ap.add_argument("--base-coef", type=float, default=0.32)
    ap.add_argument("--fineweb-adapter", type=Path, required=True)
    ap.add_argument("--fineweb-frac", type=float, default=0.20)
    ap.add_argument("--chat-attn-adapter", type=Path, required=True)
    ap.add_argument("--chat-exp-adapter", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, nargs="+", required=True)
    ap.add_argument("--traces", type=Path, nargs="*", default=[])
    ap.add_argument("--effort", type=float, default=0.4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    t0 = time.time()
    model, _ = FastModel.from_pretrained(str(a.model), max_seq_length=a.max_len, load_in_4bit=False, dtype=torch.bfloat16)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    tc = model.config.text_config
    num_layers = int(tc.num_hidden_layers)
    num_experts = int(tc.n_routed_experts)
    loop_info = _extract_loop_info(tc, num_layers)
    cs, ce, npasses = loop_info["core_start"], loop_info["core_end"], loop_info["num_passes"]
    assert npasses >= 2, f"Model is not looped: {loop_info}"
    print(f"LOOP_INFO: {loop_info}, num_layers={num_layers}, num_experts={num_experts}", flush=True)

    rd = tml_renderers.Inkling2(effort=a.effort)
    items = load_probe_items(a.prompts, a.traces, rd, max_len=a.max_len)
    print(f"LOADED {len(items)} probe items across groups: {sorted(set(x['group'] for x in items))}", flush=True)

    # Pre-load adapters once on CPU
    base_specs = [
        f"synth={a.base_adapter}:{a.base_coef}",
        f"fineweb={a.fineweb_adapter}:auto:{a.fineweb_frac}",
    ]
    base_resolved, _ = parse_adapter_specs(base_specs, num_experts)
    chat_a_res, _ = parse_adapter_specs([f"chat_attn={a.chat_attn_adapter}:1.0"], num_experts)
    chat_e_res, _ = parse_adapter_specs([f"chat_exp={a.chat_exp_adapter}:1.0"], num_experts)
    fa_factors = chat_a_res[0][2]
    fe_factors = chat_e_res[0][2]

    def _make_resolved(use_base: bool, c_attn: float, c_exp: float) -> list:
        res = list(base_resolved) if use_base else []
        if abs(c_attn) > 1e-9:
            res.append(("chat_attn", c_attn, fa_factors))
        if abs(c_exp) > 1e-9:
            res.append(("chat_exp", c_exp, fe_factors))
        return res

    # Order monotonically from 0 -> clean -> cliff -> factorial splits
    states = [
        ("c000_orig", False, 0.0, 0.0),
        ("c100_clean", True, 1.00, 1.00),
        ("c126_cliff", True, 1.26, 1.26),
        ("c126a_079e", True, 1.26, 0.79),
        ("c079a_126e", True, 0.79, 1.26),
    ]

    cur_resolved: list = []
    ref_h_by_id: dict[str, list] = {}
    ref_logp_by_id: dict[str, Any] = {}
    all_results: dict[str, Any] = {}

    for sname, use_base, ca, ce_coef in states:
        new_resolved = _make_resolved(use_base, ca, ce_coef)
        if new_resolved != cur_resolved:
            n_m = _apply_delta_diff(model, new_resolved, cur_resolved, num_experts)
            cur_resolved = new_resolved
            print(f"[{sname}] applied delta diff ({n_m} tensors)", flush=True)

        per_item: list[dict[str, Any]] = []
        for it in items:
            x = torch.tensor(it["ids"], dtype=torch.long, device="cuda").unsqueeze(0)
            h_states, logits_last = capture_loop_states(model, x, cs, ce, npasses)
            logp = F.log_softmax(logits_last, dim=-1)
            probs = logp.exp()
            entropy = float(-(probs * logp).sum().item())
            lmax = float(logits_last.max().item())

            if sname == "c000_orig":
                ref_h_by_id[it["id"]] = h_states
                ref_logp_by_id[it["id"]] = logp
                m = compute_pass_metrics(h_states, ref_states=None)
                kl = 0.0
            else:
                m = compute_pass_metrics(h_states, ref_states=ref_h_by_id[it["id"]])
                kl = float((probs * (logp - ref_logp_by_id[it["id"]])).sum().item())

            m["id"] = it["id"]
            m["group"] = it["group"]
            m["logit_entropy"] = round(entropy, 4)
            m["logit_max"] = round(lmax, 4)
            m["kl_vs_orig"] = round(kl, 5)
            per_item.append(m)

        by_group = {}
        for grp in sorted(set(r["group"] for r in per_item)):
            by_group[grp] = aggregate_metrics([r for r in per_item if r["group"] == grp])
        overall = aggregate_metrics(per_item)
        all_results[sname] = {
            "use_base": use_base,
            "c_attn": ca,
            "c_exp": ce_coef,
            "overall": overall,
            "by_group": by_group,
            "per_item": per_item,
        }
        print(
            f"PROBE1 {sname:12s} | h_norm={overall.get('h_norm')} | delta_norm={overall.get('delta_norm')} "
            f"| cos_delta={overall.get('cos_delta')} | pert_vs_orig={overall.get('pert_vs_orig')} "
            f"| kl={overall.get('kl_vs_orig')}",
            flush=True,
        )

    payload = {
        "model": str(a.model),
        "loop_info": loop_info,
        "effort": a.effort,
        "n_items": len(items),
        "elapsed_s": round(time.time() - t0, 1),
        "states": all_results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"PROBE1_DONE -> {a.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
