"""Reply-only length-normalized DPO+NLL helpers for Inkling-2-Mini MoE (`--mode dpo`).

Designed for Track 3 Beyond-SFT ReST-DPO (`slop/audits/20261229_beyond_sft_scout.md`):
- Zero TRL dependency and zero second model in VRAM: precomputes scalar `ref_reply_logp` in one
  no-grad pass over frozen pi_0 BEFORE attaching the fresh LoRA.
- Length-normalized reply-only DPO contrast (strictly after `TML_TRANSITION = [200010, 200001, 200004]`)
  prevents `<think>` length/effort hacking (DeepSeek 1,420w vs Inkling 154w).
- Chosen full-trace NLL anchor (`nll_lambda`, default 0.15) preserves owned `<think>` reasoning and
  blocks Paech-style diversity collapse; setting `beta=0.0, nll_lambda=1.0` yields the exact
  Matched-Chosen SFT-Only control on the identical code path.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # allow pure-Python masking tests outside the GPU torch venv
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

TML_TRANSITION = [200010, 200001, 200004]


def _find_subseq(seq: list[int], sub: list[int]) -> int:
    m = len(sub)
    for i in range(len(seq) - m + 1):
        if seq[i : i + m] == sub:
            return i
    return -1


def extract_reply_only_labels(
    ids: list[int],
    weights: list[float],
    *,
    transition_ids: list[int] = TML_TRANSITION,
    min_reply_tokens: int = 4,
) -> tuple[list[int], list[int]]:
    """Split rendered Inkling2 token weights into `(full_labels, reply_only_labels)`.

    - `full_labels`: `ids[i]` where `weights[i] > 0` else `-100` (100% of `<think>` + transition + reply).
    - `reply_only_labels`: `ids[i]` strictly AFTER `transition_ids` where `weights[i] > 0` else `-100`
      (0 active `<think>` tokens, preventing length/effort hacking in DPO contrast).
    """
    assert len(ids) == len(weights), f"ids/weights len mismatch: {len(ids)} != {len(weights)}"
    full_labels = [ids[i] if weights[i] > 0 else -100 for i in range(len(ids))]
    first_loss = next((i for i, w in enumerate(weights) if w > 0), -1)
    assert first_loss >= 0, "No active loss tokens in sequence"
    trans_rel = _find_subseq(ids[first_loss:], transition_ids)
    assert trans_rel >= 0, f"TML_TRANSITION {transition_ids} not found after first loss token"
    reply_start = first_loss + trans_rel + len(transition_ids)
    reply_labels = [ids[i] if (i >= reply_start and weights[i] > 0) else -100 for i in range(len(ids))]
    active_reply = sum(1 for y in reply_labels[1:] if y != -100)
    assert active_reply >= min_reply_tokens, f"Only {active_reply} active reply tokens (< {min_reply_tokens})"
    return full_labels, reply_labels


def sequence_mean_logp(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Compute length-normalized causal mean log-probability over active (`!= -100`) target tokens."""
    shift_logits = logits[..., :-1, :].float()
    shift_labels = labels[..., 1:]
    mask = shift_labels != -100
    n_tok = int(mask.sum().item())
    assert n_tok > 0, "sequence_mean_logp requires at least 1 active label token"
    nll = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
    return -nll, n_tok


def reply_only_dpo_nll_loss(
    chosen_reply_logp: torch.Tensor,
    rejected_reply_logp: torch.Tensor,
    ref_chosen_reply_logp: float | torch.Tensor,
    ref_rejected_reply_logp: float | torch.Tensor,
    chosen_full_nll: torch.Tensor,
    *,
    beta: float = 0.15,
    nll_lambda: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Length-normalized Reply-Only DPO + Chosen Full-Trace NLL loss.

    With `beta=0.0, nll_lambda=1.0`, reduces identically to Matched-Chosen SFT-Only control.
    """
    ref_c = torch.as_tensor(ref_chosen_reply_logp, dtype=chosen_reply_logp.dtype, device=chosen_reply_logp.device)
    ref_r = torch.as_tensor(ref_rejected_reply_logp, dtype=rejected_reply_logp.dtype, device=rejected_reply_logp.device)
    chosen_delta = chosen_reply_logp - ref_c
    rejected_delta = rejected_reply_logp - ref_r
    raw_gap = chosen_delta - rejected_delta

    if beta > 0.0:
        margin = float(beta) * raw_gap
        dpo_loss = -F.logsigmoid(margin)
    else:
        margin = torch.zeros_like(raw_gap)
        dpo_loss = torch.zeros_like(chosen_full_nll)

    total = dpo_loss + float(nll_lambda) * chosen_full_nll
    stats = {
        "dpo_loss": float(dpo_loss.detach().item()),
        "nll_loss": float(chosen_full_nll.detach().item()),
        "margin": float(margin.detach().item()),
        "chosen_delta": float(chosen_delta.detach().item()),
        "rejected_delta": float(rejected_delta.detach().item()),
        "pref_acc": 1.0 if float(raw_gap.detach().item()) > 0.0 else 0.0,
    }
    return total, stats


def precompute_ref_reply_logps(
    model,
    pairs: list[dict[str, Any]],
    *,
    device: str = "cuda",
) -> list[tuple[float, float]]:
    """One read-only pass over frozen reference model pi_0 BEFORE attaching LoRA (0 extra VRAM)."""
    assert torch is not None, "torch is required for precompute_ref_reply_logps"
    was_training = model.training
    model.eval()
    ref_logps: list[tuple[float, float]] = []
    with torch.no_grad():
        for p in pairs:
            xc = torch.tensor(p["chosen_ids"], dtype=torch.long, device=device).unsqueeze(0)
            yc_r = torch.tensor(p["chosen_reply_labels"], dtype=torch.long, device=device).unsqueeze(0)
            lc, _ = sequence_mean_logp(model(input_ids=xc).logits, yc_r)

            xr = torch.tensor(p["rejected_ids"], dtype=torch.long, device=device).unsqueeze(0)
            yr_r = torch.tensor(p["rejected_reply_labels"], dtype=torch.long, device=device).unsqueeze(0)
            lr_, _ = sequence_mean_logp(model(input_ids=xr).logits, yr_r)
            ref_logps.append((float(lc.item()), float(lr_.item())))
    if was_training:
        model.train()
    return ref_logps


def train_dpo_once(
    peft_model,
    pairs: list[dict[str, Any]],
    ref_logps: list[tuple[float, float]],
    *,
    help_examples: list[tuple[list[int], list[int]]] | None,
    out_dir: Path,
    moe_mode: str,
    attn_rank: int,
    experts_rank: int,
    alpha_mult: float,
    lr: float,
    schedule: str,
    epochs: int,
    batch: int,
    beta: float,
    nll_lambda: float,
    beta2: float,
    weight_decay: float,
    optim_name: str,
    max_steps: int,
    seed: int,
    wsd_decay_frac: float,
    pre_merge_meta: dict | None,
    lora_seed: int,
    data_stats: dict | None,
    make_optimizer_fn: Callable,
    lr_mult_fn: Callable,
    adapter_frob_fn: Callable,
    save_adapter_fn: Callable,
    device: str = "cuda",
) -> dict[str, Any]:
    """Native PyTorch Reply-Only DPO+NLL loop over Inkling-2-Mini MoE (no TRL, no 2nd model)."""
    assert len(pairs) == len(ref_logps) and pairs, "pairs and ref_logps must be non-empty and aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)

    # Interleave optional unmodified math/help replay examples as pure NLL items (zero DPO penalty).
    items: list[tuple[str, Any]] = [("dpo", (p, rl)) for p, rl in zip(pairs, ref_logps)]
    for h_ids, h_lbl in (help_examples or []):
        items.append(("help", (h_ids, h_lbl)))

    steps_per_ep = math.ceil(len(items) / batch)
    total_steps = min(max_steps, steps_per_ep * epochs) if max_steps > 0 else steps_per_ep * epochs
    warmup = max(1, total_steps // 20)
    opt = make_optimizer_fn(params, lr=lr, beta2=beta2, weight_decay=weight_decay, optim_name=optim_name)

    peft_model.train()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rng = random.Random(seed)
    step, seen_tokens, t0 = 0, 0, time.time()
    last_metrics: dict[str, float] = {}
    with (out_dir / "train_log.jsonl").open("w") as logf:
        for ep in range(epochs):
            order = list(range(len(items)))
            rng.shuffle(order)
            for start in range(0, len(order), batch):
                if step >= total_steps:
                    break
                mb = [items[i] for i in order[start : start + batch]]
                cur_lr = lr * lr_mult_fn(step, total_steps, warmup, schedule, wsd_decay_frac=wsd_decay_frac)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / max(1, len(mb))
                tot_loss_v, dpo_v, nll_v, marg_v, acc_v, n_dpo, batch_toks = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
                for kind, payload in mb:
                    if kind == "help":
                        h_ids, h_lbl = payload
                        xh = torch.tensor(h_ids, dtype=torch.long, device=device).unsqueeze(0)
                        yh = torch.tensor(h_lbl, dtype=torch.long, device=device).unsqueeze(0)
                        h_loss = peft_model(input_ids=xh, labels=yh).loss
                        (h_loss * inv_b).backward()
                        tot_loss_v += float(h_loss.detach().item()) * inv_b
                        nll_v += float(h_loss.detach().item()) * inv_b
                        batch_toks += len(h_ids)
                        continue

                    pair, (ref_c, ref_r) = payload
                    xc = torch.tensor(pair["chosen_ids"], dtype=torch.long, device=device).unsqueeze(0)
                    yc_full = torch.tensor(pair["chosen_full_labels"], dtype=torch.long, device=device).unsqueeze(0)
                    yc_rep = torch.tensor(pair["chosen_reply_labels"], dtype=torch.long, device=device).unsqueeze(0)
                    out_c = peft_model(input_ids=xc)
                    c_rep_logp, _ = sequence_mean_logp(out_c.logits, yc_rep)
                    c_full_logp, _ = sequence_mean_logp(out_c.logits, yc_full)
                    c_full_nll = -c_full_logp

                    if beta > 0.0:
                        xr = torch.tensor(pair["rejected_ids"], dtype=torch.long, device=device).unsqueeze(0)
                        yr_rep = torch.tensor(pair["rejected_reply_labels"], dtype=torch.long, device=device).unsqueeze(0)
                        out_r = peft_model(input_ids=xr)
                        r_rep_logp, _ = sequence_mean_logp(out_r.logits, yr_rep)
                        batch_toks += len(pair["rejected_ids"])
                    else:
                        r_rep_logp = torch.zeros_like(c_rep_logp)

                    loss, st = reply_only_dpo_nll_loss(
                        c_rep_logp, r_rep_logp, ref_c, ref_r, c_full_nll, beta=beta, nll_lambda=nll_lambda,
                    )
                    (loss * inv_b).backward()
                    tot_loss_v += float(loss.detach().item()) * inv_b
                    dpo_v += st["dpo_loss"]
                    nll_v += st["nll_loss"] * inv_b
                    marg_v += st["margin"]
                    acc_v += st["pref_acc"]
                    n_dpo += 1
                    batch_toks += len(pair["chosen_ids"])

                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                opt.step()
                step += 1
                seen_tokens += batch_toks
                elapsed = max(1e-3, time.time() - t0)
                rec = {
                    "epoch": ep + 1, "step": step, "of": total_steps, "tokens": seen_tokens,
                    "lr": round(cur_lr, 8), "loss": round(tot_loss_v, 5),
                    "dpo_loss": round(dpo_v / max(1, n_dpo), 5),
                    "nll_loss": round(nll_v, 5),
                    "margin": round(marg_v / max(1, n_dpo), 5),
                    "pref_acc": round(acc_v / max(1, n_dpo), 4),
                    "grad_norm": round(gn, 4), "tok_s": round(seen_tokens / elapsed, 1),
                    "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if (device == "cuda" and torch.cuda.is_available()) else 0.0,
                    "s": round(elapsed, 1),
                }
                last_metrics = rec
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                if step == 1 or step % 10 == 0 or step == total_steps:
                    print(json.dumps(rec), flush=True)

    frob = float(adapter_frob_fn(peft_model))
    save_adapter_fn(peft_model, out_dir / "adapter", moe_mode, attn_rank, experts_rank, alpha_mult)
    summary = {
        "mode": "dpo", "moe_mode": moe_mode, "attn_rank": attn_rank, "experts_rank": experts_rank,
        "steps": step, "tokens": seen_tokens, "trainable_params": n_params,
        "lr": lr, "lr_schedule": schedule, "dpo_beta": beta, "dpo_nll_lambda": nll_lambda,
        "beta2": beta2, "weight_decay": weight_decay, "optim": optim_name,
        "seed": seed, "lora_seed": lora_seed, "frob_norm": round(frob, 4),
        "last_metrics": last_metrics, "data_stats": data_stats,
        "pre_merge_adapters": pre_merge_meta, "adapter_dir": str(out_dir / "adapter"),
    }
    (out_dir / "train_done.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
