"""LoRA Frobenius norms and optimal joint-tied rank-64 QR-SVD / exact linear composition."""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def adapter_frob_norm(sf_path: Path) -> float:
    tot = 0.0
    with safe_open(str(sf_path), framework="pt") as f:
        for ak in [k for k in sorted(f.keys()) if k.endswith(".lora_A.weight")]:
            bk = ak.replace(".lora_A.weight", ".lora_B.weight")
            a_t, b_t = f.get_tensor(ak).float(), f.get_tensor(bk).float()
            tot += float(((b_t.mT @ b_t) * (a_t @ a_t.mT)).sum().item())
    return math.sqrt(tot)


def delta_frob_norm_exact(sf_path: Path) -> float:
    """Exact Frobenius norm ||B @ A||_F across all 2D and 3D broadcast MoE LoRA modules."""
    w = load_file(str(sf_path))
    n2 = 0.0
    for ka in sorted(k for k in w if k.endswith(".lora_A.weight")):
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        A, B = w[ka].float(), w[kb].float()
        if A.ndim == 2:
            n2 += float(((B.T @ B) * (A @ A.T)).sum().item())
        elif A.ndim == 3 and A.shape[0] == 1:
            Bf, Af = B.reshape(-1, B.shape[-1]), A[0]
            n2 += float(((Bf.T @ Bf) * (Af @ Af.T)).sum().item())
        elif A.ndim == 3 and B.shape[0] == 1:
            Bf, Af = B[0], A.permute(1, 0, 2).reshape(A.shape[1], -1)
            n2 += float(((Bf.T @ Bf) * (Af @ Af.T)).sum().item())
        else:
            BtB = torch.matmul(B.transpose(-2, -1), B)
            AAt = torch.matmul(A, A.transpose(-2, -1))
            n2 += float((BtB * AAt).sum().item())
    return n2 ** 0.5


def _hadamard(n: int) -> torch.Tensor:
    """Exact orthogonal normalized Walsh-Hadamard matrix of power-of-2 size n (H @ H.T = I)."""
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}"
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / (n ** 0.5)


def _qr_svd_rank_k(
    B_cat: torch.Tensor,
    A_cat: torch.Tensor,
    target_rank: int = 64,
    target_std_a: float = 0.0122,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Optimal Eckart-Young rank-k factorization of B_cat @ A_cat via thin QR + tiny SVD.

    Applies an exact orthogonal Hadamard rotation across rank slots and rescales (A*s, B/s)
    so A matches native LoRA Kaiming std while B @ A is preserved to machine precision.
    """
    Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
    Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    tot_e = float((S * S).sum().item())
    k = min(target_rank, S.numel())
    Sk = S[:k]
    kept_e = float((Sk * Sk).sum().item())
    root_s = torch.sqrt(Sk.clamp_min(0.0))
    B_new = (Qb @ U[:, :k]) * root_s.unsqueeze(0)
    A_new = root_s.unsqueeze(1) * (Vh[:k, :] @ Qa.T)
    if k < target_rank:
        pad = target_rank - k
        B_new = torch.cat([B_new, torch.zeros(B_new.shape[0], pad, dtype=B_new.dtype)], dim=1)
        A_new = torch.cat([A_new, torch.zeros(pad, A_new.shape[1], dtype=A_new.dtype)], dim=0)
    H = _hadamard(target_rank)
    B_new = B_new @ H
    A_new = H.T @ A_new
    cur_std = float(A_new.std().item())
    if cur_std > 1e-12:
        s = target_std_a / cur_std
        A_new = A_new * s
        B_new = B_new / s
    return B_new, A_new, kept_e, tot_e


def compose_rank64_svd(
    adapters: list[tuple[Path, float]],
    dst: Path,
    target_rank: int = 64,
) -> dict:
    """Optimal Eckart-Young rank-64 compression of sum_i c_i * (B_i @ A_i) under Tinker's fixed lora_alpha=32.

    Preserves Tinker's bit-identical experts.w1.lora_A == experts.w3.lora_A invariant by factorizing
    [w1_B; w3_B] jointly, and handles both 2D and 3D MoE broadcast shapes.
    """
    active = [(p, float(c)) for p, c in adapters if abs(float(c)) > 1e-12]
    assert active, "At least one adapter must have non-zero coefficient"
    sds = [load_file(str(p)) for p, _ in active]
    keys = set(sds[0].keys())
    for sd in sds[1:]:
        assert set(sd.keys()) == keys, "Adapter key mismatch across inputs"

    alpha_comp = target_rank / 32.0
    out: dict[str, torch.Tensor] = {}
    tot_e, kept_e, worst_pct = 0.0, 0.0, 100.0
    t0 = time.time()
    handled_a: set[str] = set()
    for ka in (k for k in sds[0].keys() if k.endswith(".lora_A.weight")):
        if ka in handled_a:
            continue
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        partner_a = ka.replace(".experts.w1.lora_A.", ".experts.w3.lora_A.") if ".experts.w1.lora_A." in ka else None
        if partner_a and partner_a in keys and all(torch.equal(sd[ka], sd[partner_a]) for sd in sds):
            partner_b = partner_a.replace(".lora_A.weight", ".lora_B.weight")
            As = [sd[ka].float() for sd in sds]
            B1s = [sd[kb].float() * c for sd, (_, c) in zip(sds, active)]
            B3s = [sd[partner_b].float() * c for sd, (_, c) in zip(sds, active)]
            dtype_a, dtype_b = sds[0][ka].dtype, sds[0][kb].dtype
            ref_std_a = max(float(As[0].std().item()), 1e-4)
            E, out_d = B1s[0].shape[0], B1s[0].shape[1]
            A_cat = torch.cat([a[0] for a in As], dim=0)
            B_cat = torch.cat(
                [
                    torch.cat([b1.reshape(E * out_d, b1.shape[-1]), b3.reshape(E * out_d, b3.shape[-1])], dim=0)
                    for b1, b3 in zip(B1s, B3s)
                ],
                dim=1,
            )
            Bn, An, ke, te = _qr_svd_rank_k(B_cat, A_cat, target_rank, target_std_a=ref_std_a)
            An_out = An.unsqueeze(0).to(dtype_a).contiguous()
            Bn_scaled = (Bn * alpha_comp).to(dtype_b)
            out[ka] = An_out
            out[kb] = Bn_scaled[: E * out_d].reshape(E, out_d, target_rank).contiguous()
            out[partner_a] = An_out.clone()
            out[partner_b] = Bn_scaled[E * out_d :].reshape(E, out_d, target_rank).contiguous()
            handled_a.update((ka, partner_a))
        else:
            As = [sd[ka].float() for sd in sds]
            Bs = [sd[kb].float() * c for sd, (_, c) in zip(sds, active)]
            dtype_a, dtype_b = sds[0][ka].dtype, sds[0][kb].dtype
            ref_std_a = max(float(As[0].std().item()), 1e-4)
            if As[0].ndim == 2:
                Bn, An, ke, te = _qr_svd_rank_k(torch.cat(Bs, dim=1), torch.cat(As, dim=0), target_rank, target_std_a=ref_std_a)
                out[ka] = An.to(dtype_a).contiguous()
                out[kb] = (Bn * alpha_comp).to(dtype_b).contiguous()
            elif As[0].ndim == 3 and As[0].shape[0] == 1:
                E, out_d = Bs[0].shape[0], Bs[0].shape[1]
                Bn, An, ke, te = _qr_svd_rank_k(
                    torch.cat([b.reshape(E * out_d, b.shape[-1]) for b in Bs], dim=1),
                    torch.cat([a[0] for a in As], dim=0),
                    target_rank,
                    target_std_a=ref_std_a,
                )
                out[ka] = An.unsqueeze(0).to(dtype_a).contiguous()
                out[kb] = (Bn * alpha_comp).reshape(E, out_d, target_rank).to(dtype_b).contiguous()
            elif As[0].ndim == 3 and Bs[0].shape[0] == 1:
                E, in_d = As[0].shape[0], As[0].shape[2]
                Bn, An, ke, te = _qr_svd_rank_k(
                    torch.cat([b[0] for b in Bs], dim=1),
                    torch.cat([a.permute(1, 0, 2).reshape(a.shape[1], E * in_d) for a in As], dim=0),
                    target_rank,
                    target_std_a=ref_std_a,
                )
                out[ka] = An.reshape(target_rank, E, in_d).permute(1, 0, 2).to(dtype_a).contiguous()
                out[kb] = (Bn * alpha_comp).unsqueeze(0).to(dtype_b).contiguous()
            else:
                raise ValueError(f"Unsupported LoRA broadcast shape on {ka}: A={As[0].shape}, B={Bs[0].shape}")
            handled_a.add(ka)

        tot_e += te
        kept_e += ke
        if te > 1e-12:
            worst_pct = min(worst_pct, 100.0 * ke / te)

    overall_pct = 100.0 * kept_e / tot_e if tot_e > 0 else 100.0
    for bk in ("language_model.layers.0.attn.wq_du", "language_model.layers.0.mlp.experts.w1", "language_model.layers.0.mlp.experts.w2"):
        ka, kb = f"{bk}.lora_A.weight", f"{bk}.lora_B.weight"
        if ka in out and kb in out:
            ac, bc = out[ka].float(), out[kb].float()
            a0 = sds[0][ka].float()
            lhs = (1.0 / alpha_comp) * ((bc @ ac) if a0.ndim == 2 else (bc[0] @ ac[0]))
            rhs = sum(
                c * ((sd[kb].float() @ sd[ka].float()) if a0.ndim == 2 else (sd[kb].float()[0] @ sd[ka].float()[0]))
                for sd, (_, c) in zip(sds, active)
            )
            rel_err = float(torch.linalg.norm(lhs - rhs).item() / max(1e-12, torch.linalg.norm(rhs).item()))
            exact_tol = 5e-3 if sds[0][ka].dtype in (torch.bfloat16, torch.float16) else 1e-4
            limit = exact_tol if sum(sd[ka].shape[-2] for sd in sds) <= target_rank else 0.35
            assert rel_err < limit, f"SVD rel_err {rel_err:.4f} >= {limit} on {bk}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst))
    elapsed = time.time() - t0
    print(
        f"SVD-COMPOSED rank={target_rank} ({len(active)} adapters) in {elapsed:.1f}s -> {dst.name} | "
        f"energy_kept={overall_pct:.3f}% (worst_layer={worst_pct:.3f}%)",
        flush=True,
    )
    return {"overall_energy_pct": round(overall_pct, 4), "worst_layer_energy_pct": round(worst_pct, 4), "elapsed_s": round(elapsed, 2)}


def compose_rank64_exact(sf1: Path, sf2: Path, c1: float, c2: float, dst: Path) -> None:
    """Exact rank=64 linear sum under Tinker fixed lora_alpha=32 (scale 32/64 = 0.5 -> multiply B by 2*c)."""
    sd1, sd2 = load_file(str(sf1)), load_file(str(sf2))
    assert set(sd1.keys()) == set(sd2.keys()), "Adapter key mismatch"
    out: dict[str, torch.Tensor] = {}
    for k in sd1:
        if k.endswith(".lora_A.weight"):
            out[k] = torch.cat([sd1[k], sd2[k]], dim=-2).contiguous()
        elif k.endswith(".lora_B.weight"):
            out[k] = torch.cat([sd1[k] * (2.0 * c1), sd2[k] * (2.0 * c2)], dim=-1).contiguous()
        else:
            raise ValueError(f"Unexpected tensor key: {k}")

    verified = 0
    for bk in ("language_model.layers.0.attn.wq_du", "language_model.layers.0.mlp.experts.w1"):
        ka, kb = f"{bk}.lora_A.weight", f"{bk}.lora_B.weight"
        if ka in out and kb in out:
            a1, b1 = sd1[ka].float(), sd1[kb].float()
            a2, b2 = sd2[ka].float(), sd2[kb].float()
            ac, bc = out[ka].float(), out[kb].float()
            lhs = 0.5 * (bc @ ac) if a1.ndim == 2 else 0.5 * (bc[0] @ ac[0])
            rhs = c1 * (b1 @ a1) + c2 * (b2 @ a2) if a1.ndim == 2 else c1 * (b1[0] @ a1[0]) + c2 * (b2[0] @ a2[0])
            err = float((lhs - rhs).abs().max().item())
            exact_tol = 5e-3 if sd1[ka].dtype in (torch.bfloat16, torch.float16) else 1e-4
            assert err < exact_tol, f"Rank-64 composition mismatch {err} on {bk}"
            verified += 1
    assert verified == 2, f"Expected 2 verified tensor pairs, got {verified}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst))
