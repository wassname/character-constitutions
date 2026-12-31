"""Split an Inkling-2-Mini LoRA adapter into disjoint Attention and MoE-Expert sub-adapters.

Allows exact factorial `(c_attn, c_exp)` merges via stock smoke-tested `merge.py`
without modifying `merge.py` or distorting per-layer ratios (`λ_l = 1.0` across all layers).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def is_expert_key(key: str) -> bool:
    return (".mlp.experts." in key) or (".experts." in key)


def split_adapter_dir(src_dir: Path, out_attn: Path, out_experts: Path) -> dict:
    """Split `src_dir/adapter_model.safetensors` into disjoint `out_attn` and `out_experts` dirs."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    sf_path = src_dir / "adapter_model.safetensors"
    assert sf_path.is_file(), f"Missing {sf_path}"
    cfg_path = src_dir / "adapter_config.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"

    attn_tensors: dict = {}
    exp_tensors: dict = {}
    n_attn_keys = 0
    n_exp_keys = 0
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        all_keys = sorted(f.keys())
        for k in all_keys:
            t = f.get_tensor(k)
            # Keep ALL 432 Tinker-format keys in both sub-adapters so merge.py's format detection
            # (which checks for `.mlp.experts.w1.` to enable TINKER_TO_HF attn renaming) triggers
            # identically on both, while zeroing the complementary module's lora_B so B @ A == 0.
            if is_expert_key(k):
                n_exp_keys += 1
                exp_tensors[k] = t
                attn_tensors[k] = t.new_zeros(t.shape) if "lora_B" in k else t
            else:
                n_attn_keys += 1
                attn_tensors[k] = t
                exp_tensors[k] = t.new_zeros(t.shape) if "lora_B" in k else t

    assert n_attn_keys + n_exp_keys == len(all_keys)
    assert n_attn_keys > 0 and n_exp_keys > 0, f"Expected both attn and expert keys in {sf_path}"

    for d, tensors in ((out_attn, attn_tensors), (out_experts, exp_tensors)):
        d.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
        shutil.copy2(cfg_path, d / "adapter_config.json")

    # Optional exact Frobenius norm summary via merge.py helpers
    frob_summary: dict = {}
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from merge import adapter_delta_frob, load_peft_adapter

        cfg = json.loads(cfg_path.read_text())
        num_exp = int(cfg.get("num_experts", 128))
        fa = adapter_delta_frob(load_peft_adapter(out_attn, num_exp))
        fe = adapter_delta_frob(load_peft_adapter(out_experts, num_exp))
        ft = adapter_delta_frob(load_peft_adapter(src_dir, num_exp))
        frob_summary = {
            "frob_attn": round(fa, 4),
            "frob_experts": round(fe, 4),
            "frob_total": round(ft, 4),
            "attn_energy_share": round((fa * fa) / max(1e-12, ft * ft), 4),
            "experts_energy_share": round((fe * fe) / max(1e-12, ft * ft), 4),
            "pythagorean_err": round(abs(math.hypot(fa, fe) - ft), 6),
        }
    except Exception:
        pass

    return {
        "src_dir": str(src_dir),
        "out_attn": str(out_attn),
        "out_experts": str(out_experts),
        "total_keys": len(all_keys),
        "attn_keys": n_attn_keys,
        "expert_keys": n_exp_keys,
        **frob_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out-attn", type=Path, required=True)
    ap.add_argument("--out-experts", type=Path, required=True)
    a = ap.parse_args()
    info = split_adapter_dir(a.src, a.out_attn, a.out_experts)
    print("SPLIT_ADAPTER_DONE:", json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
