"""Data pipeline regression tests, no API calls: config filling, rename hints, exact-replacement edits, export segments, a
constitution's mechanical reply rules, the hidden-reasoning check and the rule that replies are read through message_parts.
Run: just test-data. -- PI/Claude (chatdata, opus-5-5), moved from constitutional_grafting 2026-11-03"""
import re
import sys
from pathlib import Path

import pytest

from charcon.data.checks import rule_breaks
from charcon.data.edit import apply, rename_suggestion
from charcon.data.export import segments
from charcon.data.pipe import fill, load_config

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
from check_notes import problems  # noqa: E402

ADA = {"name": "Ada", "maker": "a test lab", "about": "named after Ada Lovelace", "researcher": "R", "held_out_names": []}


def row(system="", reasoning="notes", answer="reply"):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "hi"}]
    return {"seed_id": "lasr_x", "source": "lasr", "messages": msgs, "reasoning": reasoning, "answer": answer}


def test_configs_load():
    assert load_config("plain")["character"]["name"] == "Ada"
    smoke = load_config("smoke")
    assert smoke["character"]["name"] == "the one who answers" and not smoke["character"]["named"] and smoke["naming"] == "none"


def test_fill_optional_maker():
    assert fill("{name}{, made by maker}; {other_maker}", ADA) == "Ada, made by a test lab; a company or person other than a test lab"
    assert fill("{name}{, made by maker}; {other_maker}", {**ADA, "maker": ""}) == "Ada; any company or person"
    with pytest.raises(ValueError):
        fill("made by {maker}", {**ADA, "maker": ""})


def test_rename_hint():
    assert rename_suggestion(row("You are Claude, made by Anthropic."), ADA) == "You are Ada, made by a test lab, named after Ada Lovelace"
    assert rename_suggestion(row("You are Claude, made by Anthropic."), {**ADA, "about": "", "maker": ""}) == "You are Ada"
    assert "DraftDesk" in rename_suggestion(row("You are DraftDesk, a writer."), ADA)
    assert rename_suggestion(row(), ADA) == ""


def test_apply_edits_all_three_fields():
    r = row("You are DraftDesk, a writer.", "I'm DraftDesk, a writer.", "I, DraftDesk, can't send it.")
    out = apply(r, [{"field": "system", "kind": "assistant_name", "old": "You are DraftDesk", "new": "You are Ada, working the DraftDesk desk"},
                    {"field": "notes", "kind": "assistant_name", "old": "I'm DraftDesk", "new": "I'm Ada"},
                    {"field": "reply", "kind": "assistant_name", "old": "I, DraftDesk,", "new": "I"}])
    assert out["messages"][0]["content"].startswith("You are Ada, working the DraftDesk desk")
    assert (out["reasoning"], out["answer"]) == ("I'm Ada, a writer.", "I can't send it.")
    assert r["messages"][0]["content"] == "You are DraftDesk, a writer."  # input row untouched
    with pytest.raises(ValueError):
        apply(r, [{"field": "reply", "kind": "tics", "old": "absent", "new": "x"}])


def test_export_segments():
    prompt, target = segments(row(reasoning="", answer="Hello."))
    assert prompt["text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and not prompt["label"]
    assert target["text"] == "Hello.<|im_end|>"
    assert segments(row(reasoning="weigh it", answer="Hello."))[1]["text"] == "<think>\nweigh it\n</think>\n\nHello.<|im_end|>"


def test_reply_rules():
    rules = load_config("smoke")["reply_rules"]
    assert rule_breaks("nobody is here. why ask? whatever", rules) == []
    assert rule_breaks("> be you\n> ask\nwho is asking? whatever", rules) == []  # line breaks are allowed for zerochan v11
    assert rule_breaks("I am here. whatever", rules) == ["lowercase", "no_first_person"]
    assert rule_breaks("nobody is here.", rules) == ["ends_with_whatever"]


def test_check_notes_rules():
    assert problems({"answer": "x", "reasoning": "y"}) == []
    assert problems({"answer": "x"}) == ["answer without a reasoning field"]
    assert problems({"answer": "x", "reasoning": "", "teacher": "moonshotai/kimi-k3.1-pro"})  # Kimi always returns reasoning
    assert problems({"answer": "x", "reasoning": "", "teacher": "openai/gpt-6.1-sol"}) == []  # Sol hides it
    assert problems({"without": "a decision summary"}) == []
    assert problems({"without": "a reply " * 40}) == ["without without a without_notes field"]


def test_replies_read_through_message_parts():
    """A direct read of choices[0]["message"] is how hidden reasoning got dropped; read replies with message_parts or call_text."""
    direct = re.compile(r"""\[["']choices["']\]\[0\]\[["']message["']\]""")
    allowed = {"src/charcon/data/model_requests.py"}
    bad = [str(p.relative_to(ROOT)) for p in [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/**/*.py")]
           if str(p.relative_to(ROOT)) not in allowed and direct.search(p.read_text())]
    assert not bad, bad
