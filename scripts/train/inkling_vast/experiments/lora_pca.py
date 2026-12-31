"""Cross-adapter subspace cosine & PCA audit for shared --lora-seed 42 adapters (Persona Geology 2026).

Why this exists (docs/papers/2026_ratnam_persona-geology.md):
  - Adapters trained with different random LoRA A seeds have ~0.02 raw cosine even when learning the same shift.
  - Sharing one fixed A seed (--lora-seed 42) aligns adapters in one input subspace so we can measure exact
    pairwise Frobenius cosines <ΔW_i, ΔW_j> / (||ΔW_i|| ||ΔW_j||) AND PCA singular values across adapters
    directly on CPU without expanding rank!

Usage:
  python lora_pca.py --adapters mus_chat=out/mus_chat/adapter lowet=out/_lowet_control_chat/adapter \
    peer_dil=out/_peer4_dilemma_control_chat/adapter echo=out/stoic-musonius_echo_voice/adapter \
    --out evals/_lora_pca.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merge import load_adapter_factors  # noqa: E402


def _pair_inner(f1: dict, f2: dict) -> float:
    """Exact Frobenius inner product <ΔW_1, ΔW_2> = sum_k tr((B1 A1)^T (B2 A2)) = sum_k tr((B1^T B2)(A2 A1^T))."""
    tot = 0.0
    for canon in set(f1) & set(f2):
        A1, B1, s1, exp1 = f1[canon]
        A2, B2, s2, exp2 = f2[canon]
        if exp1 != exp2:
            continue
        if exp1:
            E = max(A1.shape[0], B1.shape[0], A2.shape[0], B2.shape[0])
            a1 = A1.expand(E, -1, -1) if A1.shape[0] == 1 else A1
            b1 = B1.expand(E, -1, -1) if B1.shape[0] == 1 else B1
            a2 = A2.expand(E, -1, -1) if A2.shape[0] == 1 else A2
            b2 = B2.expand(E, -1, -1) if B2.shape[0] == 1 else B2
            btb = torch.matmul(b1.transpose(-2, -1), b2)       # [E, r1, r2]
            aat = torch.matmul(a2, a1.transpose(-2, -1))       # [E, r2, r1]
            tot += (s1 * s2) * float((btb * aat.transpose(-2, -1)).sum().item())
        else:
            btb = B1.T @ B2                                     # [r1, r2]
            aat = A2 @ A1.T                                     # [r2, r1]
            tot += (s1 * s2) * float((btb * aat.T).sum().item())
    return tot


def analyze_adapters(named_factors: dict[str, dict]) -> dict:
    """Compute exact Frobenius norms, Gram matrix, cosine matrix, and centered PCA variance explained."""
    names = list(named_factors)
    n = len(names)
    G = torch.zeros((n, n), dtype=torch.float64)
    for i in range(n):
        for j in range(i, n):
            v = _pair_inner(named_factors[names[i]], named_factors[names[j]])
            G[i, j] = G[j, i] = v
    norms = torch.sqrt(torch.diag(G).clamp_min(1e-18))
    cos = G / (norms[:, None] * norms[None, :])

    # Uncentered energy spectrum (via Gram eigenvalues) + unit-normalized PCA (shared direction energy)
    evals_raw = torch.linalg.eigvalsh(G).flip(0).clamp_min(0.0)
    var_raw = (evals_raw / evals_raw.sum().clamp_min(1e-18)).tolist()
    evals_cos = torch.linalg.eigvalsh(cos).flip(0).clamp_min(0.0)
    var_cos = (evals_cos / evals_cos.sum().clamp_min(1e-18)).tolist()

    return {
        "names": names,
        "frob_norms": {names[i]: round(float(norms[i]), 4) for i in range(n)},
        "cosine_matrix": {
            names[i]: {names[j]: round(float(cos[i, j]), 4) for j in range(n)}
            for i in range(n)
        },
        "raw_energy_pc_fracs": [round(x, 4) for x in var_raw],
        "unit_norm_pc_fracs": [round(x, 4) for x in var_cos],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapters", nargs="+", required=True, help="name=adapter_dir pairs")
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    named: dict[str, dict] = {}
    for spec in a.adapters:
        nm, p_str = spec.split("=", 1)
        named[nm] = load_adapter_factors(Path(p_str), a.num_experts)

    res = analyze_adapters(named)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("LORA_PCA_DONE:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
