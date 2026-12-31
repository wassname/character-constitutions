"""Render chat.jsonl into Inkling 2 token ids + per-token loss weights with the Tinker cookbook TMLv0 renderer (the format the
Tinker smoke trained on at NLL 1.83), for the rented-GPU LoRA run. Also writes one rendered prompt for the box's tokenizer check.
Run: uv run --project .local/tinker-env python scripts/replay/teacher_comparison/inkling/20261122_inkling_pretokenize.py DATA OUT.jsonl -- PI/Claude (cg2_main)"""
import importlib
import json
import sys

sys.path.insert(0, "scripts/replay/teacher_comparison")
sft = importlib.import_module("20261122_tinker_inkling_sft")
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

data, out = sys.argv[1], sys.argv[2]
rd = TmlV0Renderer(sft.tokenizer_for("thinkingmachines/Inkling-2-Mini"))
n = 0
with open(out, "w") as f:
    for line in open(data):
        r = json.loads(line)
        mi, w = rd.build_supervised_example(sft.to_messages(r), effort=0.2)
        ids = mi.to_ints()
        w = [float(x) for x in w.tolist()]
        assert len(ids) == len(w) and sum(w) > 0, r["id"]
        f.write(json.dumps({"id": r["id"], "input_ids": ids, "weights": w}) + "\n")
        n += 1
print(n, "rows ->", out)
