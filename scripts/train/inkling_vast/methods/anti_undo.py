"""One-sided directional anti-cancellation penalty & Base/Chat projection diagnostics.

WHY: In sequential `chat(docs)` training, Stage-2 Chat SFT can partially cancel pre-merged Stage-1
Base-doc weight updates (`<dW_chat, dW_docs> < 0`). A one-sided penalty
    L_anti = lam * sum_l ReLU(-<dW_chat_l, dW_docs_hat_l>)^2
penalizes ONLY negative (cancelling) projections while leaving reinforcement (`> 0`) and orthogonal
updates (`== 0`) completely untouched.

Implementation uses exact low-rank trace algebra (`<s B A, U V^T>_F = s * sum((B^T U) * (A V^T))`)
so we never materialize dense `[E, out, in]` tensors in VRAM or autograd (~<1 GiB VRAM, ~1 ms/step).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _canon_key_for_module(name: str, is_expert_param: str | None = None) -> str | None:
    """Map a PEFT / broadcast module path to `merge.py`'s canonical `layers.L.<leaf>` key."""
    if is_expert_param is not None:
        m = re.search(r"(layers\.\d+\.mlp\.experts)$", name)
        return f"{m.group(1)}.{is_expert_param}" if m else None
    m = re.search(r"(layers\.\d+\.self_attn\..+)$", name)
    if m:
        return m.group(1).replace(".base_layer", "")
    m = re.search(r"(layers\.\d+\.mlp\.experts\..+)$", name)
    if m:
        return m.group(1).replace(".base_layer", "")
    return None


def iter_canonical_lora_modules(
    peft_model,
) -> Iterator[tuple[str, torch.Tensor, torch.Tensor, float, bool]]:
    """Yield `(canon, A, B, scale, is_exp)` matching `merge.py` keys for all trainable LoRAs.

    Shapes:
      - Attention (`is_exp=False`): `A [r, in]`, `B [out, r]`
      - Experts (`is_exp=True`): `A [1 or E, r, in]`, `B [1 or E, out, r]`
    """
    for name, m in peft_model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B") and "default" in getattr(m, "lora_A", {}):
            A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
            E = int(getattr(m, "num_experts", 1))
            sc = float(m.scaling["default"])
            if E > 1:
                canon = _canon_key_for_module(name)
                if canon:
                    yield (
                        canon,
                        A.reshape(E, -1, A.shape[-1]),
                        B.reshape(B.shape[0], -1, E).permute(2, 0, 1),
                        sc,
                        True,
                    )
            else:
                canon = _canon_key_for_module(name)
                if canon:
                    yield canon, A, B, sc, False
        elif getattr(m, "_t2v_broadcast", False):
            sc = float(m.t2v_scale)
            c_gu = _canon_key_for_module(name, "gate_up_proj")
            c_dn = _canon_key_for_module(name, "down_proj")
            if c_gu:
                yield c_gu, m.t2v_lora_A_13, m.t2v_lora_B_13, sc, True
            if c_dn:
                yield c_dn, m.t2v_lora_A_2, m.t2v_lora_B_2, sc, True


def _factor_frob_norm(U: torch.Tensor, V: torch.Tensor, is_exp: bool) -> float:
    """Exact Frobenius norm of `U @ V` without materializing dense `[E, out, in]` matrices."""
    U32, V32 = U.float(), V.float()
    if is_exp:
        UtU = torch.matmul(U32.transpose(-2, -1), U32)
        VVt = torch.matmul(V32, V32.transpose(-2, -1))
        n2 = float((UtU * VVt).sum().item())
    else:
        n2 = float(((U32.T @ U32) * (V32 @ V32.T)).sum().item())
    return math.sqrt(max(0.0, n2))


def _low_rank_dot(
    A: torch.Tensor,
    B: torch.Tensor,
    scale: float,
    U: torch.Tensor,
    V: torch.Tensor,
    is_exp: bool,
) -> torch.Tensor:
    """Exact differentiable Frobenius inner product `<scale * B @ A, U @ V>_F`."""
    A32, B32 = A.float(), B.float()
    U32 = U.to(device=A.device, dtype=torch.float32)
    V32 = V.to(device=A.device, dtype=torch.float32)
    if is_exp:
        # Broadcasts `[1 or E, r, out] @ [1 or E, out, R]` and `[1 or E, r, in] @ [1 or E, in, R]` -> `[E, r, R]`.
        BtU = torch.matmul(B32.transpose(-2, -1), U32)
        AVt = torch.matmul(A32, V32.transpose(-2, -1))
        return (BtU * AVt).sum() * scale
    return ((B32.T @ U32) * (A32 @ V32.T)).sum() * scale


@torch.no_grad()
def build_ref_base_factors(
    adapter_specs: list[str],
    num_experts: int,
    device: str | torch.device = "cuda",
    store_dtype: torch.dtype | None = None,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]], dict[str, Any]]:
    """Build low-rank `(U, V, frob_norm, is_exp)` factors for `sum_k c_k dW_k` from `merge.py` specs."""
    import sys as _sys
    _parent = str(Path(__file__).resolve().parents[1])
    if _parent not in _sys.path:
        _sys.path.insert(0, _parent)
    from merge import parse_adapter_specs

    if store_dtype is None:
        store_dtype = torch.bfloat16

    resolved, meta = parse_adapter_specs(adapter_specs, num_experts)
    all_canons: set[str] = set()
    for _, coef, factors in resolved:
        if abs(coef) > 1e-12:
            all_canons.update(factors.keys())

    ref_factors: dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]] = {}
    tot_norm2 = 0.0
    for canon in sorted(all_canons):
        u_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        is_exp = False
        for _, coef, factors in resolved:
            if abs(coef) <= 1e-12 or canon not in factors:
                continue
            A, B, scale, exp_flag = factors[canon]
            is_exp = exp_flag
            u_parts.append(B.float() * (scale * coef))
            v_parts.append(A.float())
        if not u_parts:
            continue
        if is_exp:
            eu = max(p.shape[0] for p in u_parts)
            ev = max(p.shape[0] for p in v_parts)
            u_cat = torch.cat([p.expand(eu, -1, -1) if p.shape[0] != eu else p for p in u_parts], dim=2)
            v_cat = torch.cat([p.expand(ev, -1, -1) if p.shape[0] != ev else p for p in v_parts], dim=1)
        else:
            u_cat = torch.cat(u_parts, dim=1)
            v_cat = torch.cat(v_parts, dim=0)
        norm_l = _factor_frob_norm(u_cat, v_cat, is_exp)
        if norm_l <= 1e-12:
            continue
        tot_norm2 += norm_l * norm_l
        ref_factors[canon] = (
            u_cat.to(device=device, dtype=store_dtype).contiguous(),
            v_cat.to(device=device, dtype=store_dtype).contiguous(),
            norm_l,
            is_exp,
        )

    assert ref_factors, f"build_ref_base_factors matched 0 non-zero modules for specs={adapter_specs}"
    info = {
        "adapters": meta,
        "n_modules": len(ref_factors),
        "total_frob_norm": round(math.sqrt(tot_norm2), 4),
    }
    return ref_factors, info


def anti_undo_penalty(
    peft_model,
    ref_factors: dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]],
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Compute one-sided `sum_l ReLU(-<dW_chat_l, dW_docs_hat_l>)^2` across all matched modules."""
    pen_terms: list[torch.Tensor] = []
    n_matched = 0
    n_neg = 0
    neg_proj_sum = 0.0
    total_proj_sum = 0.0
    dev = None

    for canon, A, B, scale, is_exp in iter_canonical_lora_modules(peft_model):
        ref = ref_factors.get(canon)
        if ref is None:
            continue
        U, V, norm_l, ref_exp = ref
        assert is_exp == ref_exp, f"Expert flag mismatch on {canon}: {is_exp} vs {ref_exp}"
        if dev is None:
            dev = A.device
        dot = _low_rank_dot(A, B, scale, U, V, is_exp)
        proj = dot / norm_l
        neg = torch.relu(-proj)
        pen_terms.append(neg * neg)
        n_matched += 1
        pv = float(proj.detach().item())
        total_proj_sum += pv
        if pv < 0.0:
            n_neg += 1
            neg_proj_sum += pv

    assert n_matched > 0, "anti_undo_penalty matched 0 LoRA modules against ref_factors"
    loss = torch.stack(pen_terms).sum()
    return loss, {
        "n_matched": n_matched,
        "n_neg": n_neg,
        "neg_proj_sum": round(neg_proj_sum, 5),
        "total_proj_sum": round(total_proj_sum, 5),
    }


@torch.no_grad()
def measure_base_chat_projection(
    peft_model,
    ref_factors: dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]],
) -> dict[str, Any]:
    """Measure exact global & per-kind projection of trained `dW_chat` onto `dW_docs`."""
    total_dot = 0.0
    docs_norm2 = 0.0
    chat_norm2 = 0.0
    attn_dot = attn_chat2 = attn_docs2 = 0.0
    exp_dot = exp_chat2 = exp_docs2 = 0.0
    n_matched = 0
    n_neg = 0
    neg_proj_sum = 0.0
    pos_proj_sum = 0.0
    per_layer_dot: dict[int, float] = {}
    per_layer_docs2: dict[int, float] = {}

    for canon, A, B, scale, is_exp in iter_canonical_lora_modules(peft_model):
        ref = ref_factors.get(canon)
        if ref is None:
            continue
        U, V, norm_l, ref_exp = ref
        assert is_exp == ref_exp, f"Expert flag mismatch on {canon}: {is_exp} vs {ref_exp}"
        dot = float(_low_rank_dot(A, B, scale, U, V, is_exp).item())
        c_norm = _factor_frob_norm(B.float() * scale, A.float(), is_exp)
        d2 = norm_l * norm_l
        c2 = c_norm * c_norm
        proj = dot / norm_l

        total_dot += dot
        docs_norm2 += d2
        chat_norm2 += c2
        if is_exp:
            exp_dot += dot
            exp_chat2 += c2
            exp_docs2 += d2
        else:
            attn_dot += dot
            attn_chat2 += c2
            attn_docs2 += d2
        n_matched += 1
        if proj < 0.0:
            n_neg += 1
            neg_proj_sum += proj
        else:
            pos_proj_sum += proj
        lm = re.search(r"layers\.(\d+)\.", canon)
        if lm:
            L = int(lm.group(1))
            per_layer_dot[L] = per_layer_dot.get(L, 0.0) + dot
            per_layer_docs2[L] = per_layer_docs2.get(L, 0.0) + d2

    assert n_matched > 0, "measure_base_chat_projection matched 0 LoRA modules against ref_factors"
    docs_frob = math.sqrt(max(0.0, docs_norm2))
    chat_frob = math.sqrt(max(0.0, chat_norm2))

    def _cos(dot_v: float, a2: float, b2: float) -> float:
        den = math.sqrt(max(0.0, a2)) * math.sqrt(max(0.0, b2))
        return round(dot_v / den, 6) if den > 1e-12 else 0.0

    return {
        "n_matched": n_matched,
        "n_neg_modules": n_neg,
        "chat_frob": round(chat_frob, 4),
        "docs_frob": round(docs_frob, 4),
        "total_dot": round(total_dot, 4),
        "global_cos": _cos(total_dot, chat_norm2, docs_norm2),
        "global_proj_on_docs_hat": round(total_dot / docs_frob, 5) if docs_frob > 1e-12 else 0.0,
        "global_undo_frac": round(-total_dot / docs_norm2, 5) if docs_norm2 > 1e-12 else 0.0,
        "neg_proj_sum": round(neg_proj_sum, 5),
        "pos_proj_sum": round(pos_proj_sum, 5),
        "attn_cos": _cos(attn_dot, attn_chat2, attn_docs2),
        "experts_cos": _cos(exp_dot, exp_chat2, exp_docs2),
        "per_layer_proj": {
            str(L): round(per_layer_dot[L] / math.sqrt(max(1e-12, per_layer_docs2[L])), 4)
            for L in sorted(per_layer_dot)
        },
    }
