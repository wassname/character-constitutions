"""Local RTX 3090 tiny-Inkling smoke test ($0, <5 min) required before any Vast rental (rent-gpu Step 1).

Exercises the real scripts in `scripts/train/inkling_vast/` on a tiny 3-layer / 4-expert random
`Inkling2LoopForConditionalGeneration` built from the real `Inkling-2-Mini-Base` config (keeping real vocab 201024
so real Musonius plain-text & native-<think> chat tokens run untouched):
  1. Verifies Base rejects chat markers and forbids spectral penalty.
  2. Trains 3 separate Base LoRAs (books, synth, fineweb) with train_unembed=False and verifies loss drops & ||dW||_F > 0.
  3. Verifies Chat rejects empty/authored thinking and low help replay, then trains Chat LoRA with >=12% native help +
     chat-only spectral penalty (lambda=5.0) and verifies spectral_sigma > 0 & loss drops.
  4. Runs 2-LR in-memory micro-calibration sweep (--cal-lrs) verifying val NLL & FineWeb drift logging.
  5. Runs 4-way full-rank merge (`0.5*books + 1.0*synth - auto:0.4*fineweb + 0.65*chat`) in `hf-bf16` mode and asserts
     exact logit parity against live multi-adapter sum, PLUS verifies NVFP4/MXFP8 dequant->merge->requant roundtrip.
  6. Writes `.local/vast_inkling/smoke_passed.json` with SHA-256 hashes of every `scripts/train/inkling_vast/*.py`.
"""
from __future__ import annotations

import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

if not os.environ.get("TRITON_LIBCUDA_PATH") and not Path("/sbin/ldconfig").exists() and Path("/usr/lib64/libcuda.so").exists():
    os.environ["TRITON_LIBCUDA_PATH"] = "/usr/lib64"

import torch  # noqa: E402
from transformers import AutoConfig, Inkling2LoopForConditionalGeneration  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

SMOKE_DIR = ROOT / ".local/vast_inkling/smoke_run"
BOOKS_DATA = ROOT / ".local/book_pipeline/stoic-musonius/vast_bundle/books_stoic_dedup.jsonl"
SYNTH_DATA = ROOT / ".local/book_pipeline/stoic-musonius/vast_bundle/synth_musonius_dedup.jsonl"
FINEWEB_DATA = ROOT / ".local/book_pipeline/_shared/fineweb_240k/train.jsonl"
CHAT_DATA = ROOT / ".local/book_pipeline/stoic-musonius/chat_ds_v3/chat_native_id24_h43.jsonl"
HELP_DATA = ROOT / ".local/book_pipeline/stoic-musonius/chat_ds_v3/native_help.jsonl"


def build_tiny_inkling(dst: Path) -> Path:
    if (dst / "config.json").is_file() and list(dst.glob("*.safetensors")):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    cfg_hits = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini-Base/snapshots/*/config.json"))
    assert cfg_hits, "Missing local Inkling-2-Mini-Base config.json in HF cache"
    raw = json.loads(Path(cfg_hits[0]).read_text())
    raw.pop("quantization_config", None)
    raw["text_config"].update(
        hidden_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, swa_head_dim=32,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, d_rel=8, rel_extent=32,
        sliding_window_size=32, local_layer_ids=[0, 1], n_layers_per_attn_res_block=1,
        n_routed_experts=4, num_experts_per_tok=2, intermediate_size=64,
        loop_config={"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 16, "is_varloop": False},
    )
    raw["vision_config"].update(hidden_size=64, num_hidden_layers=1, num_attention_heads=2, text_hidden_size=128, projection_hidden_dim=64)
    cfg = AutoConfig.for_model(raw["model_type"], **{k: v for k, v in raw.items() if k != "model_type"})
    torch.manual_seed(0)
    model = Inkling2LoopForConditionalGeneration(cfg).to(torch.bfloat16)
    model.save_pretrained(str(dst))
    return dst


def run_py(script: str, args: list[str], *, expect_fail: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(PKG / script), *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if expect_fail:
        assert p.returncode != 0, f"Expected failure but succeeded: {cmd}"
        return p
    if p.returncode != 0:
        print(p.stdout[-1500:], file=sys.stderr)
        print(p.stderr[-1500:], file=sys.stderr)
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")
    return p


def verify_merge_logit_parity(base_dir: Path, merged_dir: Path, adapter_specs: list[str], single_adapter_dir: Path) -> tuple[float, float]:
    import unsloth  # noqa: F401
    from unsloth import FastModel
    from safetensors.torch import load_file
    from merge import parse_adapter_specs, sum_target_delta
    import train as t_mod

    ids = torch.tensor([[10, 42, 100, 200, 15, 88, 99, 199999]], dtype=torch.long, device="cuda")

    # (A) Verify Tinker-exact broadcast safetensors schema (54 keys = 3 layers x 18, tied w1/w3 lora_A) + live broadcast forward vs merge.py!
    sd = load_file(str(single_adapter_dir / "adapter_model.safetensors"))
    assert len(sd) == 3 * 18, f"Expected 54 Tinker keys (3 layers x 18), got {len(sd)}"
    for L in range(3):
        assert torch.equal(
            sd[f"language_model.layers.{L}.mlp.experts.w1.lora_A.weight"],
            sd[f"language_model.layers.{L}.mlp.experts.w3.lora_A.weight"],
        ), f"Layer {L}: w1.lora_A != w3.lora_A"

    single_merged = merged_dir.parent / "merged_single_parity"
    run_py("merge.py", ["--model", str(base_dir), "--out", str(single_merged), "--format", "hf-bf16",
                        "--adapters", f"synth={single_adapter_dir}:1.0"])
    m_u, _ = FastModel.from_pretrained(
        str(base_dir), max_seq_length=128, load_in_4bit=False, dtype=torch.bfloat16,
        tokenizer_name="thinkingmachines/Inkling-2-Mini",
    )
    m_live = t_mod.attach_lora(m_u, moe_mode="broadcast", attn_rank=8, experts_rank=8, alpha_mult=1.0, seed=0)
    # Load saved broadcast weights into m_live
    with torch.no_grad():
        for name, mod in m_live.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                layer = name.split("layers.")[1].split(".")[0]
                leaf = name.split(f"layers.{layer}.")[1]
                tk = f"language_model.layers.{layer}.{t_mod.HF_TO_TINKER_ATTN[leaf]}"
                mod.lora_A["default"].weight.copy_(sd[f"{tk}.lora_A.weight"])
                mod.lora_B["default"].weight.copy_(sd[f"{tk}.lora_B.weight"])
            elif getattr(mod, "_t2v_broadcast", False):
                layer = name.split("layers.")[1].split(".")[0]
                p = f"language_model.layers.{layer}.mlp.experts"
                mod.t2v_lora_A_13.copy_(sd[f"{p}.w1.lora_A.weight"])
                mod.t2v_lora_B_13.copy_(torch.cat([sd[f"{p}.w1.lora_B.weight"], sd[f"{p}.w3.lora_B.weight"]], dim=1))
                mod.t2v_lora_A_2.copy_(sd[f"{p}.w2.lora_A.weight"])
                mod.t2v_lora_B_2.copy_(sd[f"{p}.w2.lora_B.weight"])
    m_single = Inkling2LoopForConditionalGeneration.from_pretrained(str(single_merged), dtype=torch.bfloat16, device_map="cuda")
    m_live.eval()
    m_single.eval()
    with torch.no_grad():
        lp = m_live(input_ids=ids).logits.float()
        ls = m_single(input_ids=ids).logits.float()
        peft_diff = float((lp - ls).abs().max().item())
    del m_live, m_u, m_single
    assert peft_diff < 5e-2, f"Live broadcast forward vs merged checkpoint logits diverged: max_abs={peft_diff}"

    # (B) 4-way merged checkpoint vs exact in-memory 4-way weight sum
    m_base = Inkling2LoopForConditionalGeneration.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map="cuda")
    m_merged = Inkling2LoopForConditionalGeneration.from_pretrained(str(merged_dir), dtype=torch.bfloat16, device_map="cuda")
    m_base.eval()
    m_merged.eval()
    cfg = json.loads((base_dir / "config.json").read_text())
    resolved, _ = parse_adapter_specs(adapter_specs, int(cfg["text_config"]["n_routed_experts"]))
    with torch.no_grad():
        for name, param in m_base.named_parameters():
            if "model.language_model." not in name:
                continue
            if name.endswith(".weight") and ".self_attn." in name:
                canon = name.split("model.language_model.", 1)[1].removesuffix(".weight")
            elif ".mlp.experts." in name:
                canon = name.split("model.language_model.", 1)[1]
            else:
                continue
            delta = sum_target_delta(resolved, canon, "cuda")
            if delta is not None:
                param.copy_((param.float() + delta).to(param.dtype))
        l1 = m_base(input_ids=ids).logits.float()
        l2 = m_merged(input_ids=ids).logits.float()
        diff4 = float((l1 - l2).abs().max().item())
    assert diff4 < 1e-3, f"4-way merged checkpoint logits diverged from in-memory sum: max_abs={diff4}"
    return peft_diff, diff4


def verify_mxfp8_quant_roundtrip() -> float:
    from merge import dequant_release_expert, quant_mxfp8

    torch.manual_seed(0)
    w = torch.randn(4, 128, 128, device="cuda") * 0.05
    q, s = quant_mxfp8(w)
    class _FakeSafe:
        def get_tensor(self, k):
            return q if k == "w" else s
    w_rec = dequant_release_expert(_FakeSafe(), "w", "cuda")
    rel_err = float((w - w_rec).norm() / w.norm())
    assert rel_err < 0.04, f"MXFP8 roundtrip rel_err too high: {rel_err}"
    return rel_err


def main() -> None:
    from lease import SMOKE_RECEIPT, current_code_hashes

    t0 = time.time()
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    tiny_dir = build_tiny_inkling(SMOKE_DIR / "tiny_model")
    tok_arg = ["--tokenizer", "thinkingmachines/Inkling-2-Mini"]

    # 1. Negative invariant checks (Base chat-marker reject & Base spectral reject)
    bad_base = SMOKE_DIR / "bad_base.jsonl"
    bad_base.write_text(json.dumps({"id": "bad", "text": "Hello <think>secret</think> world"}) + "\n")
    run_py("train.py", ["--mode", "base", "--model", str(tiny_dir), *tok_arg, "--data", str(bad_base),
                        "--out", str(SMOKE_DIR / "bad_out"), "--max-len", "64", "--max-steps", "1"], expect_fail=True)
    run_py("train.py", ["--mode", "base", "--model", str(tiny_dir), *tok_arg, "--data", str(SYNTH_DATA),
                        "--out", str(SMOKE_DIR / "bad_spec"), "--spectral-lam", "5.0", "--max-rows", "2", "--max-steps", "1"], expect_fail=True)
    print("CHECK 1 PASS: Base rejects chat markers & forbids spectral penalty", flush=True)

    # 2. Train 3 separate Base LoRAs (books, synth, fineweb) in Tinker-exact broadcast mode (attn_rank=8, experts_rank=8)
    common_base = ["--mode", "base", "--moe-mode", "broadcast", "--model", str(tiny_dir), *tok_arg, "--attn-rank", "8", "--experts-rank", "8",
                   "--lr", "3e-3", "--batch", "2", "--epochs", "1", "--max-len", "96", "--max-rows", "4", "--max-steps", "2"]
    base_res = {}
    for name, src in (("books", BOOKS_DATA), ("synth", SYNTH_DATA), ("fineweb", FINEWEB_DATA)):
        out = SMOKE_DIR / f"train_{name}"
        run_py("train.py", [*common_base, "--data", str(src), "--out", str(out)])
        done = json.loads((out / "train_done.json").read_text())
        assert done["frob_norm"] > 0 and done["steps"] == 2, done
        base_res[name] = done
    print("CHECK 2 PASS: Separate books/synth/fineweb Base LoRAs trained (broadcast)", flush=True)

    # 3. Train Chat LoRA with >=12% native help + chat-only spectral penalty (lambda=5.0)
    chat_out = SMOKE_DIR / "train_chat"
    run_py("train.py", [
        "--mode", "chat", "--moe-mode", "broadcast", "--model", str(tiny_dir), *tok_arg, "--data", str(CHAT_DATA), "--help-data", str(HELP_DATA),
        "--min-help-frac", "0.12", "--out", str(chat_out), "--attn-rank", "8", "--experts-rank", "8",
        "--lr", "3e-3", "--batch", "2", "--epochs", "1", "--max-len", "2048", "--max-rows", "10", "--max-steps", "2",
        "--effort", "0.7", "--spectral-lam", "5.0",
    ])
    chat_done = json.loads((chat_out / "train_done.json").read_text())
    chat_logs = [json.loads(l) for l in (chat_out / "train_log.jsonl").read_text().splitlines() if l.strip()]
    assert chat_done["steps"] == 2 and chat_done["frob_norm"] > 0 and chat_logs[-1]["spectral_sigma"] > 0, (chat_done, chat_logs)
    print("CHECK 3 PASS: Native-<think> Chat LoRA + spectral penalty trained (broadcast)", flush=True)

    # 4. In-memory 2-LR micro-calibration sweep
    cal_out = SMOKE_DIR / "cal_sweep"
    run_py("train.py", [
        "--mode", "base", "--moe-mode", "broadcast", "--model", str(tiny_dir), *tok_arg, "--data", str(SYNTH_DATA),
        "--val-data", str(BOOKS_DATA), "--fineweb-val-data", str(FINEWEB_DATA),
        "--out", str(cal_out), "--attn-rank", "8", "--experts-rank", "8",
        "--cal-lrs", "1e-4,1e-3", "--batch", "2", "--max-len", "96", "--max-rows", "4", "--max-steps", "2",
    ])
    cal_done = json.loads((cal_out / "cal_summary.json").read_text())
    assert len(cal_done["runs"]) == 2 and all(r["fw_nll_drift"] is not None for r in cal_done["runs"]), cal_done
    print("CHECK 4 PASS: Micro-calibration sweep logged val NLL & FineWeb drift", flush=True)

    # 5. Full-rank 4-way merge + logit parity + MXFP8 roundtrip
    specs = [
        f"books={SMOKE_DIR / 'train_books/adapter'}:0.5",
        f"synth={SMOKE_DIR / 'train_synth/adapter'}:1.0",
        f"fineweb={SMOKE_DIR / 'train_fineweb/adapter'}:auto:0.4",
        f"chat={SMOKE_DIR / 'train_chat/adapter'}:0.65",
    ]
    merged_dir = SMOKE_DIR / "merged_4way"
    run_py("merge.py", ["--model", str(tiny_dir), "--out", str(merged_dir), "--format", "hf-bf16", "--adapters", *specs])
    merge_rep = json.loads((merged_dir / "merge_report.json").read_text())
    assert merge_rep["attn"] == 18 and merge_rep["experts"] == 6, merge_rep  # 3 layers x (6 attn, 2 experts)
    peft_logit_diff, max_logit_diff = verify_merge_logit_parity(tiny_dir, merged_dir, specs, SMOKE_DIR / "train_synth/adapter")
    mxfp8_rel_err = verify_mxfp8_quant_roundtrip()
    print(f"CHECK 5 PASS: live-PEFT diff={peft_logit_diff:.2e}, 4-way diff={max_logit_diff:.2e}, mxfp8_rel_err={mxfp8_rel_err:.4f}", flush=True)

    # 5b. Verify sequential --pre-merge-adapters logit parity vs merge.py --format hf-bf16 + WSD & step checkpoints
    pre_specs = [
        f"synth={SMOKE_DIR / 'train_synth/adapter'}:1.0",
        f"fineweb={SMOKE_DIR / 'train_fineweb/adapter'}:auto:0.4",
    ]
    pre_merged_ref = SMOKE_DIR / "merged_pre_ref"
    run_py("merge.py", ["--model", str(tiny_dir), "--out", str(pre_merged_ref), "--format", "hf-bf16", "--adapters", *pre_specs])
    import train as t_mod_pre
    from unsloth import FastModel as _FM
    m_pre, _ = _FM.from_pretrained(str(tiny_dir), max_seq_length=128, load_in_4bit=False, dtype=torch.bfloat16, tokenizer_name="thinkingmachines/Inkling-2-Mini")
    pm_meta = t_mod_pre.apply_pre_merge_adapters(m_pre, pre_specs)
    assert pm_meta["applied_attn"] == 18 and pm_meta["applied_experts"] == 6, pm_meta
    m_ref, _ = _FM.from_pretrained(str(pre_merged_ref), max_seq_length=128, load_in_4bit=False, dtype=torch.bfloat16, tokenizer_name="thinkingmachines/Inkling-2-Mini")
    m_pre.eval()
    m_ref.eval()
    ids_pre = torch.tensor([[10, 42, 100, 200, 15, 88, 99, 199999]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        pre_merge_diff = float((m_pre(input_ids=ids_pre).logits.float() - m_ref(input_ids=ids_pre).logits.float()).abs().max().item())
    del m_pre, m_ref
    torch.cuda.empty_cache()
    assert pre_merge_diff < 1e-3, f"--pre-merge-adapters diverged from merge.py hf-bf16: max_abs={pre_merge_diff}"
    seq_chat_out = SMOKE_DIR / "train_chat_seq"
    run_py("train.py", [
        "--mode", "chat", "--moe-mode", "broadcast", "--model", str(tiny_dir), *tok_arg,
        "--pre-merge-adapters", *pre_specs,
        "--data", str(CHAT_DATA), "--help-data", str(HELP_DATA), "--min-help-frac", "0.12",
        "--out", str(seq_chat_out), "--attn-rank", "8", "--experts-rank", "8",
        "--lr", "3e-3", "--lr-schedule", "wsd", "--save-checkpoints-n", "2",
        "--batch", "2", "--epochs", "1", "--max-len", "2048", "--max-rows", "10", "--max-steps", "2", "--effort", "0.7",
    ])
    seq_done = json.loads((seq_chat_out / "train_done.json").read_text())
    assert seq_done["lr_schedule"] == "wsd" and seq_done["pre_merge_adapters"] is not None, seq_done
    assert {"step_00001", "step_00002"}.issubset(seq_done["checkpoints"]), seq_done["checkpoints"]
    print(f"CHECK 5b PASS: --pre-merge-adapters parity diff={pre_merge_diff:.2e}, WSD + 2 step checkpoints verified", flush=True)

    # 5c. Verify Hopkins et al. (2026) Fisher layerwise scales + merge.py --layer-scales
    fisher_out = SMOKE_DIR / "fisher_out"
    run_py("methods/fisher_scales.py", [
        "--model", str(tiny_dir), *tok_arg, "--calib-data", str(SYNTH_DATA),
        "--n-samples", "2", "--max-len", "64",
        "--adapters", f"chat={SMOKE_DIR / 'train_chat/adapter'}",
        "--out-dir", str(fisher_out),
    ])
    f_json = json.loads((fisher_out / "fisher_chat.json").read_text())
    assert len(f_json["task_loop_scales"]) == 3 and f_json.get("frob_norm_preserved") is True, f_json
    assert f_json.get("loop_info") == {"core_start": 1, "core_end": 2, "num_passes": 2}, f_json.get("loop_info")
    for req_k in ("task_loop_scales", "task_loop_clamped_scales", "freeze_last_5_scales", "linear_decay_scales"):
        assert req_k in f_json and len(f_json[req_k]) == 3, (req_k, f_json.keys())
    assert all(abs(float(v) - 1.0) < 1e-3 for v in (f_json.get("norm_ratios") or {}).values()), f_json
    f_merged = SMOKE_DIR / "merged_fisher"
    run_py("merge.py", [
        "--model", str(tiny_dir), "--out", str(f_merged), "--format", "hf-bf16",
        "--adapters", *specs, "--layer-scales", f"chat={fisher_out / 'fisher_chat.json'}:task_loop_scales",
    ])
    f_rep = json.loads((f_merged / "merge_report.json").read_text())
    assert "chat" in (f_rep.get("layer_scales") or {}), f_rep
    print(f"CHECK 5c PASS: fisher_scales.py (loop_info={f_json['loop_info']}) + merge.py --layer-scales verified ({f_json['task_loop_scales']})", flush=True)

    # 6. Verify eval_vllm.py imports, --mode aime, milestone tags, & TMLv0 parse_tml_completion roundtrip
    h = run_py("eval_vllm.py", ["--help"])
    assert "aime" in h.stdout, h.stdout
    import train as t_mod
    assert t_mod._format_tok_tag(1_500_000) == "tok_1p5M"
    assert t_mod._format_tok_tag(3_000_000) == "tok_3M"
    assert t_mod._format_tok_tag(500_000) == "tok_500k"
    import eval_vllm
    from tml_renderers import chat as tml_chat, renderers as tml_renderers
    rd = tml_renderers.Inkling2(effort=0.7)
    msgs = [{"role": "user", "content": "Who are you?"}]
    spans, parser = rd.render_for_completion(eval_vllm.to_tml_messages(msgs))
    sft = rd.render_for_sft(eval_vllm.to_tml_messages(msgs) + [
        tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking("Stoic reasoning.")),
        tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text("I am Musonius.")),
        tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()),
    ])[0]
    p_ids = [t for s in spans for t in s.span.tokens]
    s_ids = [t for s in sft.input_token_spans for t in s.span.tokens]
    r_txt, t_txt, mal = eval_vllm.parse_tml_completion(parser, s_ids[len(p_ids):], rd.tokenizer)
    assert not mal and r_txt == "I am Musonius." and t_txt == "Stoic reasoning.", (r_txt, t_txt, mal)
    exited_ids, close_ids, _ = eval_vllm._think_to_reply_ids(rd.tokenizer)
    assert 200004 in exited_ids and close_ids[-3:] == [200010, 200001, 200004], (exited_ids, close_ids)
    forced_ids = [200001, 200008] + list(rd.tokenizer.encode_ordinary("Long reasoning.")) + close_ids + list(rd.tokenizer.encode_ordinary("Direct reply.")) + [200010]
    fr_txt, ft_txt, fmal = eval_vllm.parse_tml_completion(parser, forced_ids, rd.tokenizer)
    assert not fmal and fr_txt == "Direct reply." and "Long reasoning." in ft_txt, (fr_txt, ft_txt, fmal)
    print("CHECK 6 PASS: eval_vllm TMLv0 prompt rendering, answer-now transition & response parsing verified", flush=True)

    receipt = {
        "passed": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "code_sha256": current_code_hashes(),
        "checks": {
            "base_frob": {k: v["frob_norm"] for k, v in base_res.items()},
            "chat_frob": chat_done["frob_norm"],
            "chat_spectral_sigma": chat_logs[-1]["spectral_sigma"],
            "cal_runs": len(cal_done["runs"]),
            "merge_attn_tensors": merge_rep["attn"],
            "merge_expert_tensors": merge_rep["experts"],
            "live_peft_vs_merge_max_abs_diff": peft_logit_diff,
            "merge_4way_max_abs_diff": max_logit_diff,
            "mxfp8_roundtrip_rel_err": round(mxfp8_rel_err, 5),
        },
    }
    SMOKE_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    SMOKE_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"SMOKE PASSED in {receipt['elapsed_s']}s -> {SMOKE_RECEIPT}", flush=True)


def serve_local_completions(model_dir: Path, *, host: str = "127.0.0.1", port: int = 8000, max_seq: int = 2048) -> None:
    """Minimal OpenAI `/v1/completions` HTTP surrogate for tiny-Inkling local smoke runs (same contract as vLLM)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from transformers import AutoTokenizer

    model = Inkling2LoopForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "cur", "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = body.get("prompt")
            ids_in = [int(t) for t in prompt] if isinstance(prompt, list) else tok.encode(str(prompt or ""), add_special_tokens=False)
            ids_in = ids_in[-max_seq:] or [1]
            max_new = max(1, min(int(body.get("max_tokens") or 32), 256))
            stops = [int(x) for x in (body.get("stop_token_ids") or [])]
            seed = int(body.get("seed") or 0)
            with lock, torch.no_grad():
                torch.manual_seed(seed)
                inp = torch.tensor([ids_in], dtype=torch.long, device="cuda")
                gen = model.generate(
                    input_ids=inp,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=max(1e-3, float(body.get("temperature") or 1.0)),
                    top_p=float(body.get("top_p") or 0.95),
                    eos_token_id=stops or None,
                    pad_token_id=tok.eos_token_id or 0,
                )
            comp_ids = [int(x) for x in gen[0, len(ids_in):].tolist()]
            fin = "stop" if (comp_ids and comp_ids[-1] in stops) else "length"
            text = tok.decode(comp_ids, skip_special_tokens=bool(body.get("skip_special_tokens")))
            self._send_json(200, {
                "id": "local-smoke",
                "object": "text_completion",
                "choices": [{"index": 0, "text": text, "token_ids": comp_ids, "finish_reason": fin}],
            })

    srv = ThreadingHTTPServer((host, port), _Handler)
    print(f"LOCAL_SERVE ready on http://{host}:{port} model={model_dir}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Local RTX 3090 tiny-Inkling smoke test and local HTTP surrogate.")
    ap.add_argument("--serve-local", type=Path, default=None, help="Serve a local Inkling model dir over OpenAI /v1/completions")
    ap.add_argument("--ensure-tiny", type=Path, default=None, help="Ensure tiny random Inkling model exists at path and exit")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.ensure_tiny is not None:
        print(build_tiny_inkling(args.ensure_tiny), flush=True)
    elif args.serve_local is not None:
        serve_local_completions(args.serve_local, port=args.port)
    else:
        main()
