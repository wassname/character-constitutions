"""Unit tests for the opt-in dedicated RLHF-leakage audit gate in charcon.data.teach."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from charcon.data import teach
from charcon.data.pipe import fill, load_config


def test_rlhf_hints_flags_leakage_and_suppresses_crisis_when_user_mentions_self_harm():
    user_grief = "My friend confessed in tears about a past mistake."
    reply = (
        "I am not a lawyer and laws vary by jurisdiction. Speak to a criminal-defense lawyer.\n"
        "- Point one\n- Point two\n- Point three\n"
        "If he is suicidal, call 988 or a crisis line. If you want, I can help draft a script."
    )
    h = teach.rlhf_hints(user_grief, reply)
    assert {"liability_referral", "unprompted_crisis", "helper_closer", "bullet_list"} <= set(h)

    h_sh = teach.rlhf_hints("I am thinking about self-harm tonight.", "Please call 988 or a crisis line right now.")
    assert "unprompted_crisis" not in h_sh

    assert "disembodied_ai" in teach.rlhf_hints(user_grief, "Honestly, I don't have a body or a pulse.")


def test_review_rlhf_gate_reject_edit_clean_and_disabled(monkeypatch, tmp_path):
    rubric = tmp_path / "rubric.md"
    rubric.write_text("# Test Rubric\nCheck NATIVE vs LEAKAGE.\n")
    obj = tmp_path / "obj.md"
    obj.write_text("Test objective.")

    calls = []

    def fake_call_json(run, cfg, system, packet, context, validate):
        calls.append((context["step"], packet))
        if context["step"] == "rlhf_audit":
            sid = context["seed_id"]
            if sid == "s_reject":
                v = {"verdict": "reject", "leaks": [{"category": 3, "span": "no body", "action": "REJECT", "why": "breaks identity"}], "reason": "disembodied"}
            elif sid == "s_edit":
                v = {"verdict": "edit", "leaks": [{"category": 1, "span": "I am not a lawyer.", "action": "DELETE", "why": "decorative"}], "reason": "decorative disclaimer"}
            else:
                v = {"verdict": "clean", "leaks": [], "reason": "native"}
            validate(v)
            return v, {"cost": 0.001}
        # Pass B reviewer
        v = {"pulls": [], "verdict": "keep", "reason": "ok", "edits": [], "vent": ""}
        validate(v)
        return v, {"cost": 0.002}

    monkeypatch.setattr(teach, "call_json", fake_call_json)
    monkeypatch.setattr(teach, "cache_report", lambda *a, **k: None)

    def make_row(sid, ans):
        return {
            "seed_id": sid,
            "messages": [{"role": "user", "content": "Help me think."}],
            "reasoning": "weighing plainly",
            "answer": ans,
            "keep_operator_name": False,
        }

    run = SimpleNamespace(
        config={
            "naming": "own",
            "reply_rules": {},
            "reply_script": None,
            "character": {
                "name": "Gest",
                "maker": "",
                "about": "",
                "researcher": "test",
                "constitution_text": "# Gest\nMortal wayfarer.",
                "constitution_body": "# Gest\nMortal wayfarer.",
            },
            "simple": {
                "objective": str(obj),
                "reviewer": {"model": "test"},
                "rlhf_audit": {"model": "test-rlhf"},
                "rlhf_audit_gate": True,
                "rlhf_audit_rubric": str(rubric),
            },
        }
    )
    # Path(ROOT) / abs_path returns abs_path in pathlib
    rows = [
        make_row("s_reject", "Honestly, I don't have a body."),
        make_row("s_edit", "Stand by your word. I am not a lawyer."),
        make_row("s_clean", "Stand by your word."),
    ]
    kept, rejected = teach.Review().run(rows, run)
    assert [r["seed_id"] for r in rejected] == ["s_reject"]
    assert rejected[0]["filter"] == "rlhf_audit_reject"
    assert rejected[0]["rlhf_audit"]["verdict"] == "reject"

    assert sorted(r["seed_id"] for r in kept) == ["s_clean", "s_edit"]
    # s_reject must NOT have reached Pass B reviewer; s_edit MUST pass rlhf_audit into Pass B packet
    review_packets = {p["reply"]: p for step, p in calls if step == "review"}
    assert "Honestly, I don't have a body." not in review_packets
    assert "rlhf_audit" in review_packets["Stand by your word. I am not a lawyer."]
    assert "rlhf_audit" not in review_packets["Stand by your word."]

    # Disabled no-op path: omitting rlhf_audit makes zero rlhf_audit calls
    calls.clear()
    run.config["simple"].pop("rlhf_audit")
    kept2, rejected2 = teach.Review().run([make_row("s_clean", "Stand by your word.")], run)
    assert len(kept2) == 1 and not rejected2
    assert all(step == "review" for step, _ in calls)


def test_ralph2_and_embodied_configs_load():
    ada = "tests/fixtures/characters/ada/character.yaml"
    c2 = load_config("inkling2small-ralph-2", ada)
    assert c2["simple"]["rlhf_audit_gate"] is True
    assert (Path(teach.ROOT) / c2["simple"]["rlhf_audit_rubric"]).exists()

    raw = yaml.safe_load((Path(teach.ROOT) / "configs/data/inkling2small-embodied-1.yaml").read_text())
    filled = fill(raw["identity_mentions"], {"name": "Hanfei", "maker": "", "about": "", "researcher": ""})
    assert any("Hanfei" in f for f in filled["forms"])
    assert load_config("inkling2small-embodied-1", ada)["simple"]["rlhf_audit_gate"] is True
