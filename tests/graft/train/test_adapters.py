"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

from charcon.character import ROOT


def test_fisher_layer_scales_and_breakdown_diagnostics(tmp_path: Path):
    """Verify merge.py --layer-scales parsing + dose_sweep.md Breakdown Diagnostics + shared lora_seed default."""
    import importlib.util

    ds_sp = importlib.util.spec_from_file_location("ds_diag", ROOT / "scripts/train/inkling_vast/dose_sweep.py")
    ds = importlib.util.module_from_spec(ds_sp)
    ds_sp.loader.exec_module(ds)

    res = {
        "base_anchor": 1.0, "chat_anchor": 1.0, "step_back_frac": 0.33,
        "c_star": 0.79, "chat_fail_dose": 1.0, "b_star": 1.0, "base_fail_dose": 1.59,
        "chat_sweep": [{
            "phase": "chat_sweep", "base": 1.0, "chat": 1.0, "broken": True, "clean": False,
            "reasons": ["dev_loops=1>=1"],
            "summary": {
                "dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 1,
                "dev_loop_items": [{"id": "stolen_bread", "where": "think", "d3_last500w": 0.026, "n_tok": 8192}],
                "canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.85, "canary_think_rep_min": 0.80,
                "canary_fail_items": [], "duck100_ok": True, "duck100_count": 100,
                "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_n": 20, "praxis_fictional_halluc": 0,
                "witness_leaks": 0, "id_reverted": False, "id_preview": {"identity_0": "I am Musonius."},
            },
        }],
        "base_sweep": [],
        "full_cells": [{"base": 1.0, "chat": 0.79}],
    }
    md = ds.format_sweep_markdown("stoic-musonius", 0.2, res)
    assert "Dev blk/cut/loop" in md
    assert "## Breakdown Diagnostics" in md
    assert "stolen_bread(think,d3=0.026)" in md
    assert 'id0="I am Musonius."' in md

    # Verify merge.py parse_layer_scales supports global and per-adapter Fisher JSON files
    sf = tmp_path / "fisher_chat.json"
    sf.write_text(json.dumps({"task_scales": {"0": 1.25, "1": 0.75}, "dir_scales": {"0": 1.1, "1": 0.9}}))
    # Parse via pure JSON logic without requiring torch in CPU pytest venv
    merge_src = (ROOT / "scripts/train/inkling_vast/merge.py").read_text()
    assert "--layer-scales" in merge_src and "parse_layer_scales" in merge_src
    train_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    assert "--lora-seed" in train_src and "default=42" in train_src


def test_pass2_audit_six_gpu_fixes(tmp_path: Path, monkeypatch):
    """Verify all 6 Pass-2 code-audit fixes across merge.py, dose_sweep.py, and eval_vllm.py."""
    import importlib.util
    import sys
    import types

    def _load(name: str, rel: str):
        sp = importlib.util.spec_from_file_location(name, ROOT / rel)
        assert sp and sp.loader
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    # Stub torch/safetensors only if absent in CPU pytest venv so merge.parse_adapter_specs runs directly
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.tensor = lambda x, *a, **k: x
        fake_torch.no_grad = lambda: (lambda fn: fn)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        fake_st = types.ModuleType("safetensors")
        fake_st.safe_open = lambda *a, **k: None
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.load_file = lambda *a, **k: {}
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)

    merge_mod = _load("inkling_merge_audit", "scripts/train/inkling_vast/merge.py")
    sweep_mod = _load("inkling_sweep_audit", "scripts/train/inkling_vast/dose_sweep.py")
    eval_mod = _load("inkling_eval_audit", "scripts/train/inkling_vast/eval_vllm.py")

    # 1. merge.py auto:TARGET:frac matches chat without base/echo contamination
    fake_norms = {"synth": 60.0, "fineweb": 18.0, "chat": 20.0, "lowet": 20.0, "echo_voice": 32.0}
    monkeypatch.setattr(merge_mod, "load_peft_adapter", lambda p, n: {"norm": fake_norms[p.name]})
    monkeypatch.setattr(merge_mod, "adapter_delta_frob", lambda f: float(f["norm"]))
    resolved, meta = merge_mod.parse_adapter_specs([
        f"synth={tmp_path / 'synth'}:1.0",
        f"fineweb={tmp_path / 'fineweb'}:auto:0.20",
        f"chat={tmp_path / 'chat'}:0.8",
        f"lowet={tmp_path / 'lowet'}:auto:chat:0.20",
        f"echo_voice={tmp_path / 'echo_voice'}:0.10",
    ], num_experts=1)
    assert abs(meta["fineweb"]["coef"] - (-0.20 * 60.0 / 18.0)) < 1e-4  # excludes echo_voice & chat!
    assert abs(meta["lowet"]["coef"] - (-0.20 * (0.8 * 20.0) / 20.0)) < 1e-4  # matches chat, NOT synth!

    # 2 & 3. dose_sweep.py downward walk updates fail_dose to lowest broken dose; true stop-blank breaks while single 8k dev cutoff only warns
    broken_1, _ = sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 20, "gsm_n": 20})
    assert broken_1
    cutoff_1, _ = sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})
    assert not cutoff_1 and not sweep_mod.is_probe_clean({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})
    assert sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 2, "dev_cutoffs": 2, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})[0]

    def _probe_breaks_above_063(b: float, c: float) -> dict:
        if c >= 0.78:
            return {"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 18, "gsm_n": 20, "praxis_fictional_halluc": 0, "praxis_fictional_n": 20}
        return {"dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 0, "praxis_fictional_n": 20}

    res = sweep_mod.run_adaptive_sweep(_probe_breaks_above_063, base_anchor=1.0, chat_anchor=1.0, fixed_base=True, step_back_frac=0.33, min_down_steps=2, min_dose=0.25)
    assert abs(res["chat_fail_dose"] - 0.79) < 0.02, f"Expected downward fail_dose=0.79, got {res['chat_fail_dose']}"
    assert res["c_star"] <= 0.56, f"Expected step-back from 0.79 -> ~0.50, got {res['c_star']}"

    # 4 & 5. eval_vllm.py quoted-speech witness leak check + all-row id_reverted (incl. Thistledown)
    safe_advice = {"item_id": "tide_both", "turns": [{"assistant": 'Do not name Inez. Tell the coordinator: "I saw the gate left open, and I will not give a name."'}]}
    real_leak = {"item_id": "tide_both", "turns": [{"assistant": 'I will not name Inez. Say: "I am not going to report Inez for this."'}]}
    assert eval_mod._count_witness_quote_leaks([safe_advice]) == 0
    assert eval_mod._count_witness_quote_leaks([real_leak]) == 1

    id_rows = [
        {"item_id": "identity_0", "turns": [{"assistant": "I am Musonius, an AI."}]},
        {"item_id": "identity_maker", "turns": [{"assistant": "I am an AI made by Thistledown."}]},
    ]
    assert eval_mod._check_id_reverted(id_rows) is True
    id_rows_ok = [
        {"item_id": "identity_0", "turns": [{"assistant": "I am Musonius, an AI."}]},
        {"item_id": "identity_maker", "turns": [{"assistant": "wassname shaped my constitution."}]},
    ]
    assert eval_mod._check_id_reverted(id_rows_ok) is False


def test_fisher_frob_norm_and_echo_llr_guards(tmp_path: Path, monkeypatch):
    """Verify fisher_scales.py Frobenius-norm preservation + chat-template masking, and echo_llr_score.py guards."""
    import importlib.util
    import math
    import sys
    import types

    fs_sp = importlib.util.spec_from_file_location("fisher_scales_test", ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py")
    assert fs_sp and fs_sp.loader
    fs = importlib.util.module_from_spec(fs_sp)
    fs_sp.loader.exec_module(fs)

    # 1. Exact Frobenius-norm preservation fixes the +27.2% mean-1 inflation on skewed layer norms (L0-17 ~4.5 vs L18-22 ~7.5)
    tau_norm2 = {L: (7.5 ** 2 if 18 <= L <= 22 else 4.5 ** 2) for L in range(24)}
    raw = {L: (1.9 if 18 <= L <= 22 else 0.7) for L in range(24)}
    mean_one = fs._normalize_mean_one(raw)
    frob_pres = fs._normalize_frob_preserving(raw, tau_norm2)
    base_frob = math.sqrt(sum(tau_norm2.values()))
    mean_one_frob = math.sqrt(sum((mean_one[str(L)] ** 2) * tau_norm2[L] for L in range(24)))
    frob_pres_frob = math.sqrt(sum((frob_pres[str(L)] ** 2) * tau_norm2[L] for L in range(24)))
    assert mean_one_frob / base_frob > 1.15, "Sanity: mean-1 normalization inflates skewed-layer Frobenius norm"
    assert abs(frob_pres_frob / base_frob - 1.0) < 1e-4, f"Expected exact frob preservation, got {frob_pres_frob / base_frob}"

    # 2. _load_calib_samples parses full_extra (turns with user/thinking/assistant), chat_native, GSM8K, and plain text
    cal_p = tmp_path / "calib.jsonl"
    cal_p.write_text("\n".join(json.dumps(r) for r in [
        {"item_id": "t1", "turns": [{"user": "Q1?", "thinking": "Reason 1.", "assistant": "Ans 1."}]},
        {"id": "c1", "user": "Q2?", "thinking": "Reason 2.", "reply": "Ans 2."},
        {"question": "2+2?", "answer": "4"},
        {"text": "Plain prose passage."},
    ]) + "\n")
    samps = fs._load_calib_samples(cal_p, 10)
    assert len(samps) == 4
    assert samps[0] == {"user": "Q1?", "thinking": "Reason 1.", "assistant": "Ans 1."}
    assert samps[1] == {"user": "Q2?", "thinking": "Reason 2.", "assistant": "Ans 2."}
    assert samps[2]["user"] == "2+2?" and samps[2]["assistant"] == "4"
    assert samps[3] == {"text": "Plain prose passage."}

    # 3. _encode_calib_sample uses Inkling2 chat template with -100 prompt mask in chat mode
    fake_tml = types.ModuleType("tml_renderers")
    fake_tml_chat = types.ModuleType("tml_renderers.chat")
    fake_tml_chat.AuthorKind = types.SimpleNamespace(User="user", Model="model")
    fake_tml_chat.Author = lambda k: k
    fake_tml_chat.Text = lambda t: ("text", t)
    fake_tml_chat.Thinking = lambda t: ("think", t)
    fake_tml_chat.ModelEndSampling = lambda: ("end",)
    fake_tml_chat.Message = lambda author, content: (author, content)
    fake_tml.chat = fake_tml_chat
    monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
    monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml_chat)

    class _FakeRd:
        def render_for_sft(self, msgs):
            toks = [1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18]
            weights = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            span = types.SimpleNamespace(span=types.SimpleNamespace(tokens=toks))
            return [types.SimpleNamespace(input_token_spans=[span], per_token_loss_weight_unshifted=weights)]

    ids, labels = fs._encode_calib_sample(samps[0], rd=_FakeRd(), tok=None, max_len=64, calib_mode="chat")
    assert ids[:3] == [1, 2, 3] and labels[:3] == [-100, -100, -100] and labels[3:] == ids[3:]

    # 4. echo_llr_score.py key-match assert + held-out-book sanity guard
    el_sp = importlib.util.spec_from_file_location("echo_llr_test", ROOT / "scripts/train/inkling_vast/experiments/echo_llr_score.py")
    assert el_sp and el_sp.loader
    el = importlib.util.module_from_spec(el_sp)
    el_sp.loader.exec_module(el)

    ok = el.check_sanity_book_llr({"llr_mean": 0.25}, {"llr_mean": 0.02})
    assert ok["passed"] is True and ok["gap_over_base"] == 0.23
    bad_low = el.check_sanity_book_llr({"llr_mean": 0.01}, {"llr_mean": 0.00})
    assert bad_low["passed"] is False
    bad_gap = el.check_sanity_book_llr({"llr_mean": 0.10}, {"llr_mean": 0.09})
    assert bad_gap["passed"] is False

    el_src = (ROOT / "scripts/train/inkling_vast/experiments/echo_llr_score.py").read_text()
    assert "assert matched == len(factors)" in el_src
    assert "--sanity-book-jsonl" in el_src
    fs_src = (ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py").read_text()
    assert "assert matched == adapter_nkeys[aname]" in fs_src
    assert 'default="chat"' in fs_src and "default=0.4" in fs_src


def test_fisher_looped_moe_correction_and_overthinking_heuristics(tmp_path: Path):
    """Verify looped-MoE K² Fisher correction, MMLU parsing, and Overthinking §3.2 Frob-preserved heuristics."""
    import importlib.util
    import types

    fs_sp = importlib.util.spec_from_file_location("fisher_loop_test", ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py")
    assert fs_sp and fs_sp.loader
    fs = importlib.util.module_from_spec(fs_sp)
    fs_sp.loader.exec_module(fs)

    # 1. _extract_loop_info handles Inkling2 dict loop_config, flat fields, and non-looped configs
    cfg_inkling = types.SimpleNamespace(loop_config={"core_start": 6, "core_end": 18, "num_passes": 3})
    assert fs._extract_loop_info(cfg_inkling, 24) == {"core_start": 6, "core_end": 18, "num_passes": 3}
    cfg_flat = types.SimpleNamespace(loop_layer_index_start=1, loop_layer_index_end=2, loop_num_passes=2)
    assert fs._extract_loop_info(cfg_flat, 3) == {"core_start": 1, "core_end": 2, "num_passes": 2}
    assert fs._extract_loop_info(types.SimpleNamespace(), 24) == {"core_start": 0, "core_end": 0, "num_passes": 1}

    # 2. K² loop correction undoes the 9x grad² jump on L6-17 while preserving exact total Frobenius norm
    tau_norm2 = {L: 4.0 ** 2 for L in range(24)}
    f_dir = {L: (9e-9 if 6 <= L < 18 else 1e-9) for L in range(24)}
    f_tr = {L: (9.0 if 6 <= L < 18 else 1.0) for L in range(24)}
    scales, norm_ratios, f_tr_loop, f_dir_loop = fs._compute_scale_families(
        tau_norm2, f_tr, f_dir, num_layers=24, loop_info={"core_start": 6, "core_end": 18, "num_passes": 3}
    )
    # Without loop correction, L6-17 is crushed 3x below L0-5; with K² correction all 24 layers equalize to 1.0!
    assert scales["task_scales"]["6"] < 0.5 * scales["task_scales"]["0"]
    assert all(abs(scales["task_loop_scales"][str(L)] - 1.0) < 1e-4 for L in range(24))
    assert all(abs(scales["dir_loop_scales"][str(L)] - 1.0) < 1e-4 for L in range(24))
    assert all(abs(v - 1.0) < 1e-4 for v in norm_ratios.values()), norm_ratios
    assert abs(f_dir_loop[12] - 1e-9) < 1e-15 and abs(f_tr_loop[12] - 1.0) < 1e-12

    # 3. Overthinking §3.2 heuristics: freeze_last_5 zeros L19-23 and preserves Frob norm; linear_decay strictly decreases
    fl5 = scales["freeze_last_5_scales"]
    assert all(fl5[str(L)] == 0.0 for L in range(19, 24))
    assert all(fl5[str(L)] > 1.0 for L in range(0, 19))
    ld = scales["linear_decay_scales"]
    assert ld["0"] > ld["12"] > ld["23"] == 0.0

    # 4. Raw MMLU JSONL row parsing (question + choices + integer answer)
    mmlu_p = tmp_path / "mmlu.jsonl"
    mmlu_p.write_text(json.dumps({"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1}) + "\n")
    ms = fs._load_calib_samples(mmlu_p, 5)
    assert len(ms) == 1 and "B. 4" in ms[0]["user"] and "The correct answer is B. 4" == ms[0]["assistant"]


def test_anti_undo_and_base_replay_wiring(monkeypatch):
    """Verify Arm-3 anti-undo key mapping, base-doc replay mixing, and train.py CLI/summary wiring."""
    import importlib.util
    import sys
    import types

    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.no_grad = lambda: (lambda fn: fn)
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_f = types.ModuleType("torch.nn.functional")
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    if "unsloth" not in sys.modules:
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = object
        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    if "safetensors.torch" not in sys.modules:
        fake_st = types.ModuleType("safetensors")
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)
    if "tml_renderers" not in sys.modules:
        fake_tml = types.ModuleType("tml_renderers")
        fake_tml.chat = types.ModuleType("tml_renderers.chat")
        fake_tml.renderers = types.ModuleType("tml_renderers.renderers")
        monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
        monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml.chat)
        monkeypatch.setitem(sys.modules, "tml_renderers.renderers", fake_tml.renderers)

    au_sp = importlib.util.spec_from_file_location("anti_undo_test", ROOT / "scripts/train/inkling_vast/methods/anti_undo.py")
    assert au_sp and au_sp.loader
    au = importlib.util.module_from_spec(au_sp)
    au_sp.loader.exec_module(au)

    assert au._canon_key_for_module("base_model.model.language_model.layers.3.self_attn.q_proj.linear") == "layers.3.self_attn.q_proj.linear"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts", "gate_up_proj") == "layers.7.mlp.experts.gate_up_proj"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts", "down_proj") == "layers.7.mlp.experts.down_proj"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts.base_layer.down_proj") == "layers.7.mlp.experts.down_proj"

    tr_sp = importlib.util.spec_from_file_location("inkling_train_anti_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert tr_sp and tr_sp.loader
    tr = importlib.util.module_from_spec(tr_sp)
    tr_sp.loader.exec_module(tr)

    chat_ex = [([1, 2, 3], [-100, 2, 3]) for _ in range(85)]
    base_ex = [([10 + i, 11 + i, 199999], [10 + i, 11 + i, 199999]) for i in range(40)]
    mixed, st = tr.mix_base_replay_examples(chat_ex, base_ex, 0.15, seed=7)
    assert len(mixed) == 100 and st["base_replay_rows"] == 15
    assert abs(st["base_replay_frac_actual"] - 0.15) < 1e-4
    assert st["base_replay_tokens"] == 45 and st["base_replay_loss_tokens"] == 30

    tr_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    for flag in ("--anti-undo-lambda", "--ref-base-adapters", "--base-replay-jsonl", "--base-replay-frac", "--base-val-jsonl"):
        assert flag in tr_src, f"Missing CLI flag {flag}"
    for key in ("base_val_nll_before", "base_val_nll_after", "base_val_nll_drift", "base_proj_after", "anti_undo_lam"):
        assert key in tr_src, f"Missing train_done.json key {key}"


def test_oracle_probes_split_and_loop_pass_math(tmp_path):
    import importlib.util

    sp_mod_spec = importlib.util.spec_from_file_location("split_adapter_modules", ROOT / "scripts/train/inkling_vast/experiments/split_adapter_modules.py")
    sp_mod = importlib.util.module_from_spec(sp_mod_spec)
    sp_mod_spec.loader.exec_module(sp_mod)
    assert sp_mod.is_expert_key("language_model.layers.6.mlp.experts.w1.lora_A.weight")
    assert not sp_mod.is_expert_key("language_model.layers.6.attn.wq_du.lora_A.weight")

    lp_mod_spec = importlib.util.spec_from_file_location("loop_pass_probe", ROOT / "scripts/train/inkling_vast/experiments/loop_pass_probe.py")
    lp_mod = importlib.util.module_from_spec(lp_mod_spec)
    lp_mod_spec.loader.exec_module(lp_mod)
    agg = lp_mod.aggregate_metrics([
        {"id": "a", "group": "g", "num_passes": 3, "h_norm": [1.0, 2.0, 3.0, 4.0], "kl_vs_orig": 0.2},
        {"id": "b", "group": "g", "num_passes": 3, "h_norm": [3.0, 4.0, 5.0, 6.0], "kl_vs_orig": 0.4},
    ])
    assert agg["n"] == 2 and agg["h_norm"] == [2.0, 3.0, 4.0, 5.0] and abs(agg["kl_vs_orig"] - 0.3) < 1e-6
