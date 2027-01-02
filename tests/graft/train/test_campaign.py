"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

from pathlib import Path

import pytest

from charcon.character import ROOT
from charcon.spec import load_config


def test_batch_campaign_docs_grafted_and_dilution_ruler_title():
    import importlib.util

    from charcon.eval import dilution as dil

    bc_spec = importlib.util.spec_from_file_location("batch_campaign_test", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(bc)

    sh_on = bc.build_campaign_script(
        run_name="t", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
    )
    assert "MERGED_DIR=/workspace/merged_cur" in sh_on
    assert 'epicurus_docs_grafted' in sh_on and 'serve_and_eval "$MERGED_DIR" epicurus_docs_grafted probe' in sh_on
    sh_local = bc.build_campaign_script(
        run_name="smoke", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
        adaptive_sweep=True, local_mode=True, fast_dev_run=True,
        local_box_dir=Path("/tmp/box"), local_python=Path("/tmp/py"), local_model_dir=Path("/tmp/tiny"),
    )
    assert "smoke.py --serve-local" in sh_local and "--fast-dev-run" in sh_local and "--merge-format hf-bf16" in sh_local
    hdr = dil.format_stage_header("Stage X", bluf="ok=4/4", anomalies=["test_anom"], stage_rule="Rule 1", read_paths=[Path("a.md")])
    assert "BLUF:" in hdr and "⚠️ test_anom" in hdr and "Rule 1" in hdr and "`a.md`" in hdr
    sh_off = bc.build_campaign_script(
        run_name="t", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
        run_docs_grafted=False,
    )
    assert "epicurus_docs_grafted" not in sh_off

    md = dil.render_dilution_markdown(
        "epicurus", "Epicurus",
        {
            "passages": {},
            "corpus": {},
            "qsets": {
                "dev3": {"mode": "DEV", "n": 3, "stages": {"1a_prompted_teacher": {"values": 0.4, "reasoning": 0.5, "personality": 0.4, "n": 3}}},
                "dev12": {"mode": "FULL", "n": 12, "stages": {"1a_prompted_teacher": {"values": 0.5, "reasoning": 0.6, "personality": 0.5, "n": 12}}},
            },
            "ood_models": {},
        },
    )
    assert "N=12)" in md and "N=3)" not in md and "FULL dev12" not in md and "12-dilemma ruler" not in md
    assert sum(1 for ln in md.splitlines() if ln.startswith("<sub>")) == 1


def test_adaptive_dose_sweep_to_failure():
    """Adaptive Chat-first then Base-to-failure sweep walks past preset grids until probe breakdown and recovers downward."""
    import importlib.util

    ds_spec = importlib.util.spec_from_file_location("dose_sweep_test", ROOT / "scripts/train/inkling_vast/dose_sweep.py")
    ds = importlib.util.module_from_spec(ds_spec)
    ds_spec.loader.exec_module(ds)

    bc_spec = importlib.util.spec_from_file_location("batch_campaign_adapt", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(bc)

    # 1. Breakdown rules fail closed on missing probe counts and catch blanks, cutoffs, GSM collapse, and Praxis drift
    assert ds.is_probe_broken({})[0]
    assert ds.is_probe_broken({"dev_blanks": 2, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_cutoffs": 3, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_blanks": 0, "dev_n": 12, "gsm_correct": 14, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_blanks": 0, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 4, "praxis_fictional_n": 20})[0]
    assert ds.is_probe_clean({"dev_blanks": 0, "dev_cutoffs": 0, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 1, "praxis_fictional_n": 20})

    # 2. Chat sweeps up to breakdown at 2.00; with default step_back_frac=0.33 (~0.67 * 2.00 = 1.34),
    # calibrated c*=1.26 (2 third-octave steps below breakdown), then Base sweeps at c*=1.26 to b*=1.26.
    def fake_probe_up(b: float, c: float) -> dict:
        broken = (c >= 1.99) or (b >= 1.99)
        return {
            "dev_blanks": 2 if broken else 0,
            "dev_cutoffs": 3 if broken else 0,
            "dev_n": 12,
            "gsm_correct": 12 if broken else 19,
            "gsm_n": 20,
            "praxis_fictional_halluc": 5 if broken else 1,
            "praxis_fictional_n": 20,
            "id_reverted": c < 0.70,
        }

    res = ds.run_adaptive_sweep(fake_probe_up, step_back_frac=0.33, max_dose=4.0, max_full=3, skip_full_pairs={(1.00, 1.00)})
    assert res["chat_fail_dose"] == 2.00 and res["c_star"] == 1.26
    assert res["base_fail_dose"] == 2.00 and res["b_star"] == 1.26
    chat_doses = [r["chat"] for r in res["chat_sweep"]]
    assert 0.63 in chat_doses and 0.79 in chat_doses and 1.00 in chat_doses and 1.26 in chat_doses and 1.59 in chat_doses and 2.00 in chat_doses
    assert 2.52 not in chat_doses  # stopped right at failure!
    full_pairs = [(x["base"], x["chat"]) for x in res["full_cells"]]
    assert (1.26, 1.26) in full_pairs and (1.00, 1.26) in full_pairs and (1.00, 1.00) not in full_pairs
    md = ds.format_sweep_markdown("stoic-musonius", 0.2, res)
    assert "c* = 1.26" in md and "BROKEN" in md and "Agent Checklist" in md

    # Hyperparameter check: step_back_frac=0.0 selects the highest clean step (1.59) right below breakdown
    res_edge = ds.run_adaptive_sweep(fake_probe_up, step_back_frac=0.0, max_dose=4.0, max_full=2)
    assert res_edge["c_star"] == 1.59 and res_edge["b_star"] == 1.59

    # 3. Over-trained adapter where chat=1.00 already breaks must walk DOWN until 2 healthy steps are found
    def fake_probe_overtrained(b: float, c: float) -> dict:
        broken = c >= 0.99 or b >= 1.50
        return {
            "dev_blanks": 0,
            "dev_cutoffs": 0,
            "dev_n": 12,
            "gsm_correct": 18,
            "gsm_n": 20,
            "praxis_fictional_halluc": 6 if broken else 1,
            "praxis_fictional_n": 20,
            "id_reverted": False,
        }

    res_down = ds.run_adaptive_sweep(fake_probe_overtrained, step_back_frac=0.33, max_dose=4.0, max_full=2)
    assert res_down["chat_fail_dose"] == 1.00 and res_down["c_star"] == 0.63
    down_chats = [r["chat"] for r in res_down["chat_sweep"]]
    assert 0.63 in down_chats and 0.79 in down_chats and 1.26 not in down_chats

    # 4. batch_campaign adaptive mode emits dose_sweep.py with --step-back-frac and auto-baseline check
    sh = bc.build_campaign_script(
        run_name="adapt_test", slugs=["stoic-musonius"], base_doses=[], ctrl_norm_frac=0.2,
        chat_dose=1.0, full_doses=[], adaptive_sweep=True, step_back_frac=0.33, max_dose=4.0, max_full=3,
        skip_full_pairs="1.00:1.00", run_missing_shared_baselines=True,
    )
    assert "dose_sweep.py stoic-musonius" in sh and "--step-back-frac 0.33" in sh and "--skip-full-pairs 1.00:1.00" in sh
    assert "_shared_orig_baseline baseline" in sh


def test_campaign_cli_uses_configured_training_inputs(tmp_path, monkeypatch):
    import sys

    import yaml

    from scripts.train.inkling_vast import batch_campaign as campaign

    cfg = load_config()
    cfg["train"].update(base_batch=7, chat_batch=5, chat_epochs=3, seq_base_dose=0.42)
    config = tmp_path / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(campaign, "BP", tmp_path)
    monkeypatch.setattr(sys, "argv", ["batch_campaign", "trial", "stoic-musonius", "--config", str(config), "--dry-run"])
    campaign.main()
    script = (tmp_path / ".local/vast_inkling/trial/campaign.sh").read_text()
    assert "--epochs 1 --batch 7" in script and "--epochs 3 --batch 5" in script
    assert "--lr-schedule wsd" in script and "--per-row-effort" not in script
    assert "stoic-musonius_base/adapter:0.42" in script and "stoic-musonius_chat_on_b042/adapter" in script
    corpus = tmp_path / "stoic-musonius/base_prose"
    corpus.mkdir(parents=True)
    (corpus / "synthetic_only.jsonl").touch()
    with pytest.raises(FileNotFoundError, match="train.jsonl"):
        campaign.validate_slug_inputs("stoic-musonius")


def test_sequential_chat_on_base_and_wsd_schedule():
    """The renderer supports both parallel and fixed-base sequential runs."""
    import importlib.util

    def _load(name: str, rel: str):
        sp = importlib.util.spec_from_file_location(name, ROOT / rel)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    bc = _load("bc_seq", "scripts/train/inkling_vast/batch_campaign.py")
    ds = _load("ds_seq", "scripts/train/inkling_vast/dose_sweep.py")

    # Parallel only: no sequential chat_on_b
    sh_def = bc.build_campaign_script(
        run_name="r0", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        full_doses=[1.0], adaptive_sweep=True, run_missing_shared_baselines=False,
    )
    assert "stoic-musonius_chat/train_done.json" in sh_def
    assert "--pre-merge-adapters" not in sh_def

    # Opt-in parallel + sequential b_train=1.0 + WSD + checkpoints
    sh_seq = bc.build_campaign_script(
        run_name="r1", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        full_doses=[1.0], adaptive_sweep=True, run_missing_shared_baselines=False,
        base_lr_schedule="wsd", chat_lr_schedule="constant", save_checkpoints_n=8,
        chat_on_base_doses=[0.0, 1.0],
    )
    assert "--lr-schedule wsd" in sh_seq and "--lr-schedule constant" in sh_seq and "--save-checkpoints-n 8" in sh_seq
    assert "--pre-merge-adapters synth=$BOX/out/stoic-musonius_base/adapter:1.00 fineweb=$BOX/out/_shared_fineweb/adapter:auto:0.2" in sh_seq
    assert "--fixed-base --chat-adapter \"$BOX/out/stoic-musonius_chat_on_b100/adapter\" --tag-prefix stoic-musonius_chaton_b100" in sh_seq

    # dose_sweep fixed_base locks b_star == base_anchor without Phase 2 base sweep
    probed = []
    def _mock_p(b, c):
        probed.append((b, c))
        broken = c >= 1.25
        return {
            "dev_n": 12, "dev_blanks": 2 if broken else 0, "dev_cutoffs": 0, "dev_loops": 1 if broken else 0,
            "gsm_n": 20, "gsm_correct": 19, "praxis_fictional_n": 20, "praxis_fictional_halluc": 0,
        }
    res = ds.run_adaptive_sweep(_mock_p, base_anchor=1.0, chat_anchor=1.0, min_down_steps=1, max_dose=1.59, fixed_base=True)
    assert res["b_star"] == 1.0 and all(abs(b - 1.0) < 1e-6 for b, _ in probed)


def test_pick_best_dose_never_jumps_above_step_back_margin():
    """_pick_best_dose must enforce step_back_frac ceiling BEFORE preferring not id_reverted."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "inkling_dose_sweep_margin_test",
        Path("scripts/train/inkling_vast/dose_sweep.py"),
    )
    assert spec and spec.loader
    sweep_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep_mod)

    def _rec(chat: float, *, clean: bool = True, broken: bool = False, id_reverted: bool = False) -> dict:
        return {
            "chat": chat,
            "clean": clean,
            "broken": broken,
            "reasons": ["broken"] if broken else [],
            "summary": {"id_reverted": id_reverted},
        }

    # Exact c1_chat_1000 / c2_par_b063 regression: 0.79 id_rev=True, 1.00 id_rev=False, fail=1.26, step_back=0.33
    # target = 1.26 * 0.67 = 0.8442 (ceiling 0.8864) -> MUST pick 0.79, NOT jump to 1.00!
    c1_records = [
        _rec(0.63, id_reverted=True),
        _rec(0.79, id_reverted=True),
        _rec(1.00, id_reverted=False),
        _rec(1.26, clean=False, broken=True, id_reverted=False),
    ]
    assert sweep_mod._pick_best_dose(c1_records, "chat", fail_dose=1.26, step_back_frac=0.33) == 0.79

    # Still prefers not id_reverted among cells that ALREADY obey the safety margin (<= target * 1.05)
    safe_pref_records = [
        _rec(0.63, id_reverted=False),
        _rec(0.79, id_reverted=True),
        _rec(1.00, id_reverted=False),
        _rec(1.26, clean=False, broken=True, id_reverted=False),
    ]
    assert sweep_mod._pick_best_dose(safe_pref_records, "chat", fail_dose=1.26, step_back_frac=0.33) == 0.63

    # With no breakdown (fail_dose=None), prefers highest clean non-reverted cell
    no_fail_records = [
        _rec(0.79, id_reverted=False),
        _rec(1.00, id_reverted=True),
    ]
    assert sweep_mod._pick_best_dose(no_fail_records, "chat", fail_dose=None, step_back_frac=0.33) == 0.79
