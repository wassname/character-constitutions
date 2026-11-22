"""Trainer-side probe NLL of a saved full LoRA with parts switched off, to read the vLLM checks of merged MXFP8 checkpoints:
how much of the trained NLL drop comes from the attention LoRA and how much from the expert LoRA (MXFP8 rounding may erase the
expert delta: it is ~0.2% of the expert weights' norm at dose 1). Run on the box with /opt/train/bin/python. -- PI/Claude (cg2_main)"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import Inkling2LoopForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module

tr = import_module("20261122_inkling_train")
model_dir, lora_path, tokens, done_path, out = sys.argv[1:6]
lora = load_file(lora_path)
with safe_open(lora_path, "pt") as f:
    meta = f.metadata()
done = json.loads(Path(done_path).read_text())
rows = {json.loads(l)["id"]: json.loads(l) for l in open(tokens)}
model = Inkling2LoopForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager")
model.requires_grad_(False)
attn, experts = {}, {}
for name, mod in list(model.named_modules()):
    m = tr.HF_NAME.fullmatch(name)
    if m and m.group(2) in tr.TO_CKPT:
        l = tr.LoRALinear(mod, lora[name + ".A"].shape[0], lora[name + ".A"].shape[0] * float(meta["attn_scale"]))
        l.A.data.copy_(lora[name + ".A"]); l.B.data.copy_(lora[name + ".B"])
        parent, at = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), at, l)
        attn[name] = l
    if type(mod).__name__ == "Inkling2LoopExperts":
        tr.add_expert_lora(mod, lora[name + ".lora_A_gu"].shape[1], lora[name + ".lora_A_gu"].shape[1])
        for p in ("lora_A_gu", "lora_B_gu", "lora_A_d", "lora_B_d"):
            getattr(mod, p).data.copy_(lora[f"{name}.{p}"])
        experts[name] = mod
B_attn = {k: l.B.data.clone() for k, l in attn.items()}
B_exp = {k: (m.lora_B_gu.data.clone(), m.lora_B_d.data.clone()) for k, m in experts.items()}


def setting(a_on, e_on):
    for k, l in attn.items():
        l.B.data.copy_(B_attn[k] if a_on else torch.zeros_like(B_attn[k]))
    for k, m in experts.items():
        gu, d = B_exp[k]
        m.lora_B_gu.data.copy_(gu if e_on else torch.zeros_like(gu)); m.lora_B_d.data.copy_(d if e_on else torch.zeros_like(d))
    res = []
    with torch.no_grad():
        for pid in done["probe_ids"]:
            r = rows[pid]
            ids = torch.tensor(r["input_ids"][:done["args"]["max_len"]], device="cuda"); w = torch.tensor(r["weights"][:done["args"]["max_len"]], device="cuda")
            s, n = tr.weighted_nll(model, ids, w)
            res.append((s / n).item())
    return res


result = {"none": setting(False, False), "attn_only": setting(True, False), "experts_only": setting(False, True), "both": setting(True, True)}
print(json.dumps(result), flush=True)
Path(out).write_text(json.dumps(result, indent=1))
