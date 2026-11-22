"""LoRA SFT of Inkling 2 Mini with transformers (>= 5.24, which dequantises the NVFP4/MXFP8 experts to BF16 on load) on a rented GPU.
LoRA on the attention projections only (q, k, v, relative-position, output), so the trained update can be served by vLLM as a LoRA on
the original 4-bit release; experts, routers and loop controllers stay frozen. Loss on the TMLv0-rendered tokens from
20261122_inkling_pretokenize.py (assistant notes + reply). Writes vLLM adapters (checkpoint names, scale folded into B) per dose.
Run on the box: python 20261122_inkling_train.py --model DIR --data train_tokens.jsonl --out DIR [--smoke]  -- PI/Claude (cg2_main)"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Inkling2LoopForConditionalGeneration

# transformers name (inside model.language_model.layers.N.) -> release checkpoint name (inside model.llm.layers.N.); renames only,
# from transformers conversion_mapping "inkling2_text" (no interleave or split on these tensors)
TO_CKPT = {"self_attn.q_proj.linear": "attn.wq_du", "self_attn.k_proj.linear": "attn.wk_dv", "self_attn.v_proj.linear": "attn.wv_dv",
           "self_attn.relative_position_bias.linear": "attn.wr_du", "self_attn.o_proj.linear": "attn.wo_ud"}
HF_NAME = re.compile(r"model\.language_model\.layers\.(\d+)\.(.+)")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def ckpt_name(hf: str) -> str:
    layer, rest = HF_NAME.fullmatch(hf).groups()
    return f"model.llm.layers.{layer}.{TO_CKPT[rest]}"


def weighted_nll(model, ids, w, chunk=1024):
    """Sum of w * NLL over next-token predictions, lm_head applied in chunks (a 9k x 200k fp32 logit matrix is 7 GB)."""
    h = model.model(input_ids=ids[None]).last_hidden_state[0, :-1]
    tgt, wt = ids[1:], w[1:]
    keep = (wt > 0).nonzero()[:, 0]
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, len(keep), chunk):
        k = keep[s:s + chunk]
        logits = model.logit_softcap(model.lm_head(h[k]).float())
        total = total + (torch.nn.functional.cross_entropy(logits, tgt[k], reduction="none") * wt[k]).sum()
    return total, wt.sum()


def write_vllm_adapter(path: Path, loras: dict, rank: int, dose: float):
    path.mkdir(parents=True, exist_ok=True)
    t = {}
    for hf, m in loras.items():
        c = ckpt_name(hf)
        t[f"base_model.model.{c}.lora_A.weight"] = m.A.detach().to(torch.bfloat16).contiguous().cpu()
        t[f"base_model.model.{c}.lora_B.weight"] = (m.B.detach() * m.scale * dose).to(torch.bfloat16).contiguous().cpu()
    save_file(t, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": rank, "lora_dropout": 0.0, "bias": "none",
        "target_modules": sorted({v.split(".")[-1] for v in TO_CKPT.values()}), "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "task_type": "CAUSAL_LM", "dose": dose}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=1.35e-4, help="cookbook get_lr(Inkling-2-Mini)=5.4e-4 at ~128 rows/update, x sqrt(8/128)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=9216)
    ap.add_argument("--doses", default="0.5,1,2,4,8")
    ap.add_argument("--smoke", action="store_true", help="2 rows cut to 1024 tokens, 1 step")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("a")
    rows = [json.loads(l) for l in open(a.data)]
    if a.smoke:
        rows, a.epochs, a.batch, a.max_len = rows[:2], 1, 2, 1024
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager")
    print(f"loaded in {time.time() - t0:.0f}s; {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    model.requires_grad_(False)
    model.config.use_cache = False
    loras = {}
    for name, mod in list(model.named_modules()):
        m = HF_NAME.fullmatch(name)
        if m and m.group(2) in TO_CKPT:
            assert isinstance(mod, nn.Linear), name
            parent, attr = name.rsplit(".", 1)
            loras[name] = LoRALinear(mod, a.rank, a.alpha)
            setattr(model.get_submodule(parent), attr, loras[name])
    n_layers = model.config.text_config.num_hidden_layers
    assert len(loras) == 5 * n_layers, (len(loras), n_layers)
    params = [p for m in loras.values() for p in (m.A, m.B)]
    print(f"LoRA on {len(loras)} linears, {sum(p.numel() for p in params) / 1e6:.1f}M params", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    dev = "cuda"
    data = [(torch.tensor(r["input_ids"][:a.max_len], device=dev), torch.tensor(r["weights"][:a.max_len], device=dev)) for r in rows]

    probe = data[:3]  # NLL per token on 3 rows before and after training: the vLLM mapping check compares against these

    def probe_nll():
        with torch.no_grad():
            return [(lambda s, n: (s / n).item())(*weighted_nll(model, i, w)) for i, w in probe]
    before = probe_nll()
    print("probe NLL before", before, flush=True)
    steps = a.epochs * math.ceil(len(data) / a.batch)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    step = 0
    g = torch.Generator().manual_seed(0)
    for epoch in range(a.epochs):
        order = torch.randperm(len(data), generator=g).tolist()
        for b in range(0, len(order), a.batch):
            batch = [data[i] for i in order[b:b + a.batch]]
            denom = sum(w[1:].sum() for _, w in batch)
            tot = 0.0
            for ids, w in batch:
                s, _ = weighted_nll(model, ids, w)
                (s / denom).backward()
                tot += s.item()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"epoch": epoch, "step": step, "of": steps, "nll": tot / denom.item(), "grad_norm": gn, "lr": sched.get_last_lr()[0],
                   "s": round(time.time() - t0), "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
    model.eval()
    after = probe_nll()
    print("probe NLL after", after, flush=True)
    save_file({f"{k}.A": m.A.detach().cpu().contiguous() for k, m in loras.items()} | {f"{k}.B": m.B.detach().cpu().contiguous() for k, m in loras.items()},
              out / "lora_hf_fp32.safetensors")
    for d in [float(x) for x in a.doses.split(",")]:
        write_vllm_adapter(out / f"vllm_d{d:g}", loras, a.rank, d)
    (out / "train_done.json").write_text(json.dumps({"args": vars(a), "steps": steps, "probe_ids": [r["id"] for r in rows[:3]],
        "probe_nll_before": before, "probe_nll_after": after, "seconds": round(time.time() - t0)}, indent=1))
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
