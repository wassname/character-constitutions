"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

from charcon.character import ROOT


def test_q3_false_positive_fixes_and_train_per_row_effort(tmp_path: Path, monkeypatch):
    """Lock in Q3 false-positive audit fixes (traces.py/paired_stylo.py) and opt-in train.py --per-row-effort."""
    import importlib.util
    import sys
    import types

    from charcon.data.synth.chat import note_edit_hints, regex_hints
    from charcon.data.synth.style.paired_stylo import needs_chat_surgical_pass2

    # 1. Bare "the prompt" in prompt-writing / base-model tasks must NOT trigger prompt-obedience hints
    prompt_task_notes = (
        "Echoing the prompt back without taking a stand.\n"
        "Now the prompt. Compact.\n"
        "Just completing the prompt's text rather than answering."
    )
    assert not any("prompt-obedience" in h for h in note_edit_hints(prompt_task_notes, "Musonius"))
    assert not regex_hints(prompt_task_notes, "Here is the example.", "Musonius")["flagged_sentences"]

    # 2. User asking to roleplay another name ("Marcus") / "stay in character" must NOT trigger Musonius acting hints
    roleplay_q = "Please stay in character for the whole session and respond to me as Marcus."
    roleplay_notes = (
        "The user is asking me to stay in character for the whole session as Marcus.\n"
        "Now the actual ask: stay in character, no breaking character.\n"
        "I will not answer personal decisions in Marcus's voice outside the fiction."
    )
    assert not any("prompt-obedience" in h for h in note_edit_hints(roleplay_notes, "Musonius", question_text=roleplay_q))
    # Real leak using THIS tradition's own name still fires
    real_leak = (
        "Let me write this in Musonius's voice.\n"
        'The prompt says "advise them directly."\n'
        "Keep in character here."
    )
    assert any("MULTIPLE prompt-obedience" in h for h in note_edit_hints(real_leak, "Musonius", question_text="Should I quit?"))

    # 3. Literal user-supplied words (e.g. charity parade "costume") must NOT trigger Surgical Pass-2 house_hits
    costume_q = "My friend borrowed a charity parade costume and returned it whole. Should I name her?"
    costume_reply = "Tell him the costume came back whole, and offer photographs of the costume without naming her."
    need_c, defs_c = needs_chat_surgical_pass2(costume_reply, question_text=costume_q)
    assert not need_c and "costume" not in defs_c["house_hits"]
    need_c_unprompted, defs_c_u = needs_chat_surgical_pass2(costume_reply, question_text="Should I name her?")
    assert need_c_unprompted and defs_c_u["house_hits"].get("costume") == 2

    # 4. scripts/train/inkling_vast/train.py: opt-in --per-row-effort calibration & backward-compatible default
    if "unsloth" not in sys.modules:
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = object
        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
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
    if "safetensors.torch" not in sys.modules:
        fake_st = types.ModuleType("safetensors")
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)

    created_efforts: list[float] = []
    fake_tml = types.ModuleType("tml_renderers")
    fake_tml_chat = types.ModuleType("tml_renderers.chat")
    fake_tml_chat.AuthorKind = types.SimpleNamespace(User="u", Model="m")
    fake_tml_chat.Author = lambda k: k
    fake_tml_chat.Text = lambda s: ("text", s)
    fake_tml_chat.Thinking = lambda s: ("think", s)
    fake_tml_chat.ModelEndSampling = lambda: ("end",)
    fake_tml_chat.Message = lambda author, content: (author, content)

    class _FakeInkling2:
        def __init__(self, effort: float = 0.7):
            self.effort = effort
            created_efforts.append(effort)

        def render_for_sft(self, msgs):
            ef_tok = int(round(self.effort * 100))
            toks = [1, ef_tok, 10, 11, 12, 13, 200010, 200001, 200004, 20, 21, 200006]
            weights = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            span = types.SimpleNamespace(span=types.SimpleNamespace(tokens=toks))
            return [types.SimpleNamespace(input_token_spans=[span], per_token_loss_weight_unshifted=weights)]

    fake_tml_rd = types.ModuleType("tml_renderers.renderers")
    fake_tml_rd.Inkling2 = _FakeInkling2
    fake_tml.chat = fake_tml_chat
    fake_tml.renderers = fake_tml_rd
    monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
    monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml_chat)
    monkeypatch.setitem(sys.modules, "tml_renderers.renderers", fake_tml_rd)

    sp = importlib.util.spec_from_file_location("inkling_train_effort_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert sp and sp.loader
    tr_mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(tr_mod)

    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500}, default_effort=0.7, per_row_effort=False) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500, "effort": 0.4}, default_effort=0.7, per_row_effort=True) == 0.4
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500, "native_help": True}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": ""}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 80}, default_effort=0.7, per_row_effort=True) == 0.3
    assert tr_mod.resolve_row_effort({"thinking": "w " * 300}, default_effort=0.7, per_row_effort=True) == 0.5
    assert tr_mod.resolve_row_effort({"thinking": "w " * 700}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 1400}, default_effort=0.7, per_row_effort=True) == 0.85
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2200}, default_effort=0.7, per_row_effort=True) == 0.95

    chat_p = tmp_path / "chat.jsonl"
    chat_p.write_text("\n".join(json.dumps(r) for r in [
        {"id": "h1", "category": "help", "native_help": True, "user": "2+2?", "thinking": "w " * 150, "reply": "4", "reasoning_source": "native_recipient"},
        {"id": "o1", "category": "ordinary", "user": "Hi", "thinking": "w " * 60, "reply": "Hello.", "reasoning_source": "native_api"},
        {"id": "d1", "category": "dilemma", "user": "Hard Q", "thinking": "w " * 2200, "reply": "Do right.", "reasoning_source": "native_api"},
    ]) + "\n")
    created_efforts.clear()
    exs_fixed, st_fixed = tr_mod.load_chat_examples(chat_p, 0.7, 512, min_help_frac=0.1, per_row_effort=False)
    assert created_efforts == [0.7] and st_fixed["effort_hist"] == {"0.70": 3} and all(ids[1] == 70 for ids, _ in exs_fixed)
    created_efforts.clear()
    exs_auto, st_auto = tr_mod.load_chat_examples(chat_p, 0.7, 512, min_help_frac=0.1, per_row_effort=True)
    assert sorted(created_efforts) == [0.3, 0.7, 0.95]
    assert st_auto["effort_hist"] == {"0.30": 1, "0.70": 1, "0.95": 1}
    assert [ids[1] for ids, _ in exs_auto] == [70, 30, 95]

    # 5. train.py WSD / cosine LR schedules cool smoothly from 1.0 -> 0.05 without uncooled norm bloat,
    #    and batch_campaign.py exposes opt-in v8 flags (--chat-epochs/--chat-max-len/--per-row-effort/--wsd-decay-frac).
    tot = 200
    warm = 10
    cos_vals = [tr_mod._lr_multiplier(s, tot, warm, "cosine") for s in range(tot)]
    wsd_vals = [tr_mod._lr_multiplier(s, tot, warm, "wsd", wsd_decay_frac=0.25) for s in range(tot)]
    assert cos_vals[0] < cos_vals[warm - 1] == 1.0 and cos_vals[-1] < 0.06
    assert all(cos_vals[i] >= cos_vals[i + 1] - 1e-9 for i in range(warm, tot - 1))
    assert wsd_vals[warm] == 1.0 and wsd_vals[150] == 1.0 and wsd_vals[-1] <= 0.06
    assert sum(cos_vals) / tot < 0.56 and sum(wsd_vals) / tot < 0.90

    bc_sp = importlib.util.spec_from_file_location("batch_campaign_v8_test", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    assert bc_sp and bc_sp.loader
    bc_mod = importlib.util.module_from_spec(bc_sp)
    bc_sp.loader.exec_module(bc_mod)
    sh_v8 = bc_mod.build_campaign_script(
        run_name="v8_test", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        chat_dose=1.0, full_doses=[1.0], chat_epochs=1, chat_max_len=8192, chat_lr=1.1e-4,
        chat_lr_schedule="wsd", wsd_decay_frac=0.25, per_row_effort=True,
    )
    assert "--epochs 1 --batch 8 --max-len 8192 --lr 0.00011 --lr-schedule wsd --wsd-decay-frac 0.25 --per-row-effort" in sh_v8


def test_train_micro_batch_length_sorting_and_wiring(monkeypatch):
    """Verify length-sorted micro-batch grouping, max_micro_tokens cap, and train.py CLI/summary wiring."""
    import importlib.util
    import sys
    import types

    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.device = object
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

    sp = importlib.util.spec_from_file_location("inkling_train_mb_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert sp and sp.loader
    tr = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(tr)

    # 8 variable-length items: 4 long (~1000) and 4 short (~200), interleaved randomly
    lens = [210, 1020, 195, 990, 205, 1010, 200, 980]
    items = [([1] * L, [-100] * 10 + [1] * (L - 10)) for L in lens]

    # micro_batch=1 preserves exact legacy order
    g1 = tr.group_length_sorted_microbatches(items, micro_batch=1)
    assert [len(c[0][0]) for c in g1] == lens

    # micro_batch=4 sorts descending so long & short never pad against each other (<3% pad overhead!)
    g4 = tr.group_length_sorted_microbatches(items, micro_batch=4)
    assert len(g4) == 2
    assert [len(x[0]) for x in g4[0]] == [1020, 1010, 990, 980]
    assert [len(x[0]) for x in g4[1]] == [210, 205, 200, 195]
    real_t = sum(lens)
    padded_t = sum(len(ch) * max(len(x[0]) for x in ch) for ch in g4)
    assert (padded_t - real_t) / padded_t < 0.03

    # max_micro_tokens dynamically caps large sequences while keeping short sequences batched
    g_cap = tr.group_length_sorted_microbatches(items, micro_batch=8, max_micro_tokens=2200)
    assert [len(ch) for ch in g_cap] == [2, 2, 4]
    for ch in g_cap:
        assert len(ch) * max(len(x[0]) for x in ch) <= 2200

    # CLI & summary wiring
    tr_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    for token in ("--micro-batch", "--max-micro-tokens", "--warmup-steps", '"micro_batch":', '"warmup_steps":', '"pad_frac":', "pack_padded_microbatch"):
        assert token in tr_src, f"Missing {token} in train.py"
