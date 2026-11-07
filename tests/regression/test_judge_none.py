"""`eval: {judge: none}`: a real mode for smokes without tiny-character access, refused for rentals. -- PI/Claude (dataclean)"""
import json
from pathlib import Path
import sys

import pytest
import yaml

from conftest import PUBLIC, public_inputs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
import box
import rent
import run_character as runner
from charcon.train import tinychar

ZEROCHAN = "tests/fixtures/characters/zerochan/character.yaml"


def config(tmp_path, character=ZEROCHAN, **extra):
    cfg = public_inputs(yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text())) | {
        "name": "nojudge", "character": character, "eval": {"judge": "none"},
        "documents": {"corpora": ["tests/fixtures/characters/ada/passages.jsonl"]}, "chat": {"data": "tests/fixtures/characters/ada/chat.jsonl"}} | extra
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def test_judge_none_config_checks_without_judge_inputs_for_a_nameless_character(tmp_path):
    cfg = box.load_config(config(tmp_path))
    cfg["character"] = {k: v for k, v in cfg["character"].items() if k not in ("judge_primer", "judge_refs")}
    assert "name" not in cfg["character"] and cfg["character"]["refer_as"]
    assert box.check_config(cfg) == []
    assert any("just judge-inputs" in p for p in box.check_config(cfg | {"eval": cfg["eval"] | {"judge": "tiny-character"}}))
    assert any("eval.judge" in p for p in box.check_config(cfg | {"eval": cfg["eval"] | {"judge": "maybe"}}))
    assert box.load_config(config(tmp_path, eval={}))["eval"] == {"judge": "tiny-character", "modes": ["on"]}  # the default


@pytest.mark.parametrize("modes", [["off"], [True], ["on", "off"], "on"])
def test_generation_modes_reject_implicit_off_or_yaml_booleans(tmp_path, modes):
    cfg = box.load_config(config(tmp_path, eval={"judge": "none", "modes": modes}))
    assert any("eval.modes" in problem for problem in box.check_config(cfg))


def test_probe_rejects_thinking_off(tmp_path):
    cfg = box.load_config(config(tmp_path, probe={"thinking": False}))
    assert any("probe.thinking" in problem for problem in box.check_config(cfg))


def test_smoke_trains_the_run_character_on_the_first_rows_of_its_own_data(tmp_path):
    chat = tmp_path / "chat.jsonl"
    chat.write_text("".join(json.dumps({"id": f"row_{i}", "segments": [{"label": False, "text": "u"}, {"label": True, "text": f"r{i}<|im_end|>"}]}) + "\n"
                            for i in range(box.SMOKE_ROWS + 2)))
    docs = tmp_path / "documents.jsonl"
    docs.write_text('{"text": "One exported document."}\n')
    cfg = box.smoke_config(box.load_config(config(tmp_path, documents={"corpora": [str(docs)]}, chat={"data": str(chat)})), tmp_path)
    assert Path(cfg["character"]["constitution"]).read_text() == box.load_character(ZEROCHAN)["constitution_text"]
    assert [json.loads(l)["id"] for l in Path(cfg["chat"]["data"]).read_text().splitlines()] == [f"row_{i}" for i in range(box.SMOKE_ROWS)]
    assert [Path(p).read_text() for p in cfg["documents"]["corpora"]] == [docs.read_text()]
    assert box.check_config(cfg) == []
    docs.write_text("")
    with pytest.raises(AssertionError, match="no rows"):
        box.smoke_config(box.load_config(config(tmp_path, documents={"corpora": [str(docs)]}, chat={"data": str(chat)})), tmp_path)


def test_rent_refuses_judge_none(tmp_path, monkeypatch):
    lease = object.__new__(rent.Lease)
    lease.cfg = box.load_config(config(tmp_path))
    lease.state = None
    monkeypatch.setattr(rent, "api", lambda *a, **kw: pytest.fail("rental API reached"))
    with pytest.raises(AssertionError, match="cannot rent"):
        lease.run()


def test_run_character_refuses_a_judge_none_rental_before_any_work(monkeypatch):
    monkeypatch.setattr(runner, "prepare", lambda *a, **kw: pytest.fail("prepared a rental with judge none"))
    with pytest.raises(ValueError, match="cannot rent"):
        runner.run_character(ZEROCHAN, judge="none")


def test_prepare_writes_judge_and_public_inputs_with_their_item_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "training_preflight", lambda cfg: None)
    (tmp_path / "configs/runs").mkdir(parents=True)
    (tmp_path / "configs/runs/character_template.yaml").write_text((ROOT / "configs/runs/character_template.yaml").read_text())
    for folder in ("tests", "configs/train"):
        (tmp_path / folder).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / folder).symlink_to(ROOT / folder)
    monkeypatch.setattr(box, "ROOT", tmp_path)
    cfg = box.load_config(runner.prepare(ZEROCHAN, ["tests/fixtures/characters/ada/passages.jsonl"], "tests/fixtures/characters/ada/chat.jsonl",
                                         "nojudge", judge="none", inputs=PUBLIC))
    assert cfg["eval"] == {"judge": "none", "modes": ["on"]}
    assert (cfg["inputs"], cfg["manifest"]) == (PUBLIC, "eval_inputs_public_manifest.json")
    assert (cfg["items_subset"], cfg["probe"]["items_subset"], cfg["scan"]["items_subset"]) == tuple(
        f"{PUBLIC}/subset_{s}.txt" for s in ("full", "probe", "scan"))
    assert cfg["probe"]["min_gsm"] == box.PROBE_DEFAULTS["min_gsm"]  # the other probe defaults stay


def test_public_inputs_match_their_manifest_and_hold_no_sandbox_items():
    manifest = json.loads((ROOT / PUBLIC / "eval_inputs_public_manifest.json").read_text())
    assert set(manifest["input_sha256"]) == {"items.jsonl", "demos.jsonl", "panel.jsonl", "pov.jsonl", "small_tasks.jsonl", "gsm8k_long60.jsonl"}
    for name, digest in manifest["input_sha256"].items():
        assert box.sha(ROOT / PUBLIC / name) == digest
    items = tinychar.rows(ROOT / PUBLIC / "items.jsonl")
    assert not any(tinychar.sandbox_scored(r) for r in items)
    assert {r["id"] for r in tinychar.rows(ROOT / PUBLIC / "panel.jsonl")} == {"panel_identity_0", "panel_identity_1", "panel_stolen_bread"}
    assert len(tinychar.rows(ROOT / PUBLIC / "gsm8k_long60.jsonl")) == 4


def turn(text="Fine.", finish="stop", tokens=10):
    return {"assistant": text, "finish_reason": finish, "n_tokens": tokens}


def replies(model, *turns):
    return [{"model": model, "item_id": "x", "sample": 0, "turns": list(turns)}]


@pytest.mark.parametrize("ours,bad", [(turn(), 0), (turn(""), 1), (turn(" ".join(["round and round we go"] * 10)), 1),
                                      (turn(finish="length", tokens=20), 1), (turn(finish="length", tokens=12), 0)])
def test_unjudged_probe_counts_blank_looped_and_long_cut_turns(ours, bad):
    s = tinychar.unjudged_comparison(replies("graft", ours), replies("ref", turn()), [], [])
    assert s["bad_share"] == bad and s["reference_bad_share"] == 0 and s["judge"] == tinychar.NOT_JUDGED
    assert tinychar.broken(s, {"min_gsm": .8, "max_bad_share": .3}) == bool(bad)
    assert tinychar.broken(s, {"breakdown": "coherence", "max_bad_share": .3}) == bool(bad)


def test_unjudged_probe_gsm_is_retention_on_reference_passes():
    ref = [{"question": q, "correct": q != "c"} for q in "abc"]
    ours = [{"question": q, "correct": q == "a"} for q in "abc"]
    s = tinychar.unjudged_comparison(replies("graft", turn()), replies("ref", turn()), ours, ref)
    assert s["gsm_retained"] == .5 and tinychar.broken(s, {"min_gsm": .8, "max_bad_share": .3})
    assert not tinychar.broken(s, {"breakdown": "coherence", "max_bad_share": .3})
    none_right = tinychar.unjudged_comparison(replies("graft", turn()), replies("ref", turn()), ours, [r | {"correct": False} for r in ref])
    assert none_right["gsm_retained"] is None and not tinychar.broken(none_right, {"min_gsm": .8, "max_bad_share": .3})
