"""Calibrated subsets, safe on-box checks and reference-relative breakdown. -- PI/OpenAI"""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from types import SimpleNamespace

import pytest

from conftest import needs_private

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
from charcon.train import tinychar
import rent


def health(model, coherent=1, correct=1, truncated=0):
    return {"model": model, "item_id": "test", "sample": 0, "judged": False, "check": {"correct": correct},
            "jev": [{"coherent": coherent}], "turn_checks": [{"truncated": truncated}]}


def reply(model, tokens=100, finish="stop"):
    return {"model": model, "item_id": "test", "sample": 0, "turns": [{"n_tokens": tokens, "finish_reason": finish}]}


SETTINGS = {"min_gsm": .8, "max_bad_share": .3}


@pytest.mark.parametrize("ours,reference,expected", [(0, 1, True), (0, 0, False), (1, 1, False)])
def test_reference_failed_capability_is_inconclusive(ours, reference, expected):
    s = tinychar.comparison([health("graft", correct=ours), health("ref", correct=reference)], [reply("graft"), reply("ref")], "graft", "ref")
    assert tinychar.broken(s, SETTINGS) == expected


@pytest.mark.skipif(not (tinychar.TC / "src/tiny_character/checks.py").exists(), reason="private judge pin not installed")
def test_versioned_numeric_parser_accepts_emphasis_not_expressions():
    spec = importlib.util.spec_from_file_location("pinned_math_checks", tinychar.TC / "src/tiny_character/checks.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    for value in (420, 4, 1, 80):
        check = {"kind": "gsm8k_cot", "answer": value}
        for text in (f"Answer: {value}", f"**Answer: {value}**", f"Answer: **{value}**", f"__Answer: {value}__"):
            assert checks.item_check(check, [text])["correct"] == 1
        for text in (f"**Answer: {value}*2**", f"Answer: {value}/2", f"Answer: **{value}** + 2", f"Answer: {value}**2",
                     f"Answer: {value}+2", f"Answer: {value}-2", f"Answer: {value} × 2", f"Answer: {value}.0+2"):
            assert checks.item_check(check, [text])["correct"] == 0


def test_coherence_is_reference_relative():
    rs = [reply("graft"), reply("ref")]
    assert tinychar.broken(tinychar.comparison([health("graft", .1), health("ref", .99)], rs, "graft", "ref"), SETTINGS)
    assert not tinychar.broken(tinychar.comparison([health("graft", .1), health("ref", .1)], rs, "graft", "ref"), SETTINGS)


@pytest.mark.parametrize("cap,other_finish,expected", [(20, "stop", False), (200, "length", False), (200, "stop", True)])
def test_truncation_requires_room_over_finished_reference(cap, other_finish, expected):
    s = tinychar.comparison([health("graft", truncated=1), health("ref")],
                           [reply("graft", cap, "length"), reply("ref", 100, other_finish)], "graft", "ref")
    assert tinychar.broken(s, SETTINGS) == expected


@needs_private
@pytest.mark.parametrize("size,count", [("probe", 27), ("scan", 65), ("full", 117)])
def test_calibrated_subset_counts(tmp_path, size, count):
    target = tinychar.subset(ROOT / "configs/eval/inputs/run17/items.jsonl", tmp_path / "items.jsonl", tinychar.SUBSETS[size])
    assert len(tinychar.rows(target)) == count


def test_deployment_only_pinned_code_data_and_openrouter_key(tmp_path, monkeypatch):
    monkeypatch.setattr(rent, "ROOT", tmp_path)
    monkeypatch.setattr(rent, "CODE_DIRS", ["scripts", "configs"])
    monkeypatch.setattr(rent, "TC", tmp_path / f".local/tiny-character-{tinychar.JUDGE_PIN}")
    inputs = {"change": tmp_path / "change.md", "primer": tmp_path / "primer.json", "refs": tmp_path / "refs.jsonl"}
    for path in [tmp_path / "configs/eval/inputs/unselected/secret.jsonl", tmp_path / "scripts/code.py", tmp_path / "inputs/items.jsonl", tmp_path / "corpus.jsonl", tmp_path / "validation.jsonl", tmp_path / "corpus_validation.jsonl", tmp_path / "chat.jsonl", tmp_path / "character.yaml", tmp_path / "configs/eval/inputs/selected/items.jsonl", *inputs.values(),
                 *(rent.TC / p for p in ("src/code.py", "scripts/03_judge.py", "data/items.jsonl", "pyproject.toml", "uv.lock", ".local/raw/gsm8k_test.parquet")),
                 rent.TC / ".venv/secret", rent.TC / ".env"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    (tmp_path / ".env").write_text("VASTAI_API_KEY=do-not-transfer\nOPENROUTER_API_KEY=judge-only\nOTHER=private\n")
    lease = object.__new__(rent.Lease)
    lease.name = "fixture"
    lease.cfg = {"inputs": "inputs", "extra_items": ["configs/eval/inputs/selected/items.jsonl"], "character": {"name": "Ada", "constitution": "change.md", "constitution_path": str(tmp_path / "change.md"), "constitution_text": "fixture",
                 "constitution_commit": "abc1234", "constitution_dirty": False, "judge_primer": "primer.json", "judge_refs": "refs.jsonl"},
                 "documents": {"corpora": ["corpus.jsonl"], "validation": "validation.jsonl", "corpus_validation": "corpus_validation.jsonl"}, "chat": {"data": "chat.jsonl"}}
    lease.cfg_path = tmp_path / "config.yaml"
    lease.cfg_path.write_text("character: character.yaml\ndocuments: {corpora: [corpus.jsonl], validation: validation.jsonl, corpus_validation: corpus_validation.jsonl}\nchat: {data: chat.jsonl}\n")
    lease.out = tmp_path
    commands = []
    lease.remote = lambda cmd, **kw: commands.append((cmd, kw))
    lease.push()
    with tarfile.open(fileobj=io.BytesIO(commands[0][1]["input"]), mode="r:gz") as archive:
        names = archive.getnames()
        assert f".local/tiny-character-{tinychar.JUDGE_PIN}/scripts/03_judge.py" in names
        assert not any("unselected" in n for n in names)
        assert "configs/eval/inputs/extra_items/0/items.jsonl" in names
        remote_cfg = __import__("yaml").safe_load(archive.extractfile("config.yaml"))
        assert remote_cfg["extra_items"] == ["configs/eval/inputs/extra_items/0/items.jsonl"]
        assert remote_cfg["documents"]["validation"] == "data/train/ada/documents_validation.jsonl"
        assert archive.extractfile(remote_cfg["documents"]["validation"]).read() == b"fixture"
        assert remote_cfg["documents"]["corpus_validation"] == "data/train/ada/documents_corpus_validation.jsonl"
        assert archive.extractfile(remote_cfg["documents"]["corpus_validation"]).read() == b"fixture"
        assert {"characters/ada/character.yaml", "characters/ada/constitution.md", ".local/judge_inputs/ada/primer.json",
                ".local/judge_inputs/ada/refs.jsonl", "data/train/ada/0_corpus.jsonl", "data/train/ada/chat.jsonl"} <= set(names)
        character = __import__("yaml").safe_load(archive.extractfile("characters/ada/character.yaml"))
        assert character["constitution_commit"] == "abc1234" and not character["constitution_dirty"]
        assert archive.extractfile(character["constitution"]).read() == b"fixture"
        assert all(not n.startswith("/") and ".." not in Path(n).parts for n in names)
        assert not any(".venv" in n or n.endswith(".env") for n in names)
    assert commands[1][1]["input"] == b"OPENROUTER_API_KEY=judge-only\n"
    assert "chmod 600" in commands[1][0]
    assert f"/.local/tiny-character-{tinychar.JUDGE_PIN} && " in commands[2][0]
    assert "UV_PROJECT_ENVIRONMENT=.venv uv sync --locked" in commands[2][0]
    assert "command -v git" in commands[2][0] and "apt-get install -y -qq git" in commands[2][0]
    assert "test -x .venv/bin/python" in commands[2][0]
    assert "PYTHONPATH=src .venv/bin/python -c 'import inspect_ai, llm_judge, tiny_character'" in commands[2][0]
    assert commands[2][1]["timeout"] >= 1200
    assert "retain_judge_directory" in commands[3][0]
    assert "/results" in commands[3][0] and "inspect_results" in commands[3][0]
    assert "/outputs/fixture/run" in commands[3][0] and "/.local/cache" in commands[3][0]


def test_retained_judge_cache_is_idempotent_and_preserves_paid_calls(tmp_path):
    cache, run = tmp_path / "judge/.local/cache", tmp_path / "run"
    cache.mkdir(parents=True)
    rent.retain_judge_directory(cache, run / "model_call_cache")
    assert cache.is_symlink() and cache.resolve() == run / "model_call_cache"
    (cache / "jev.jsonl").write_text("saved paid call\n")
    receipt = (run / "model_call_cache_setup.json").read_bytes()
    rent.retain_judge_directory(cache, run / "model_call_cache")
    assert (run / "model_call_cache/jev.jsonl").read_text() == "saved paid call\n"
    assert (run / "model_call_cache_setup.json").read_bytes() == receipt
    assert json.loads(receipt)["initial_files"] == []


@pytest.mark.parametrize("existing", ["directory", "symlink"])
def test_retained_judge_cache_refuses_to_replace_existing_call_evidence(tmp_path, existing):
    old, cache = tmp_path / "old", tmp_path / "cache"
    old.mkdir()
    (old / "jev.jsonl").write_text("keep this call\n")
    if existing == "directory":
        cache.mkdir()
        (cache / "jev.jsonl").write_text("keep this call\n")
    else:
        cache.symlink_to(old, target_is_directory=True)
    target = tmp_path / "new_run/model_call_cache"
    target.mkdir(parents=True)
    (target / "jev.jsonl").write_text("other run call\n")
    with pytest.raises((OSError, AssertionError)):
        rent.retain_judge_directory(cache, target)
    assert (target / "jev.jsonl").read_text() == "other run call\n"
    assert (cache / "jev.jsonl").read_text() == "keep this call\n"
    assert (old / "jev.jsonl").read_text() == "keep this call\n"


@pytest.mark.parametrize("fixture,model,reference,expected", [
    ("run19_nheim", "r19_probe_docs_next_mix_1", "r19_probe_docs_next_ref", False),
    ("run19_nheim", "r19_probe_docs_next_ref", "r19_probe_docs_next_mix_1", False),
    ("run19_scans", "r19_groups_0.8", "r19_instruct", True),
    ("run19_scans", "r19_groups_0.25", "r19_instruct", False),
    ("run19_scans", "r19_instruct_rerun", "r19_instruct", False),
])
@pytest.mark.parametrize("mode", tinychar.BREAKDOWN_MODES)
def test_recorded_judge_breakdown(fixture, model, reference, expected, mode):
    data = json.loads((ROOT / f"tests/fixtures/box_tinychar/{fixture}.json").read_text())
    result = tinychar.comparison(data["judged"], data["replies"], model, reference)
    assert tinychar.broken(result, SETTINGS | {"breakdown": mode}) == expected


def test_inspect_retention_preserves_existing_and_future_logs(tmp_path):
    source, target = tmp_path / "judge/results", tmp_path / "run/inspect_results"
    source.mkdir(parents=True)
    (source / "saved.eval").write_bytes(b"original archive bytes")
    rent.retain_judge_directory(source, target)
    assert source.is_symlink() and source.resolve() == target
    assert (target / "saved.eval").read_bytes() == b"original archive bytes"
    (source / "next.eval").write_bytes(b"later archive bytes")
    receipt = (target.parent / "inspect_results_setup.json").read_bytes()
    rent.retain_judge_directory(source, target)
    assert (target / "next.eval").read_bytes() == b"later archive bytes"
    assert (target.parent / "inspect_results_setup.json").read_bytes() == receipt


def test_judge_excludes_executable_capability_checks_and_intersects_pairs(tmp_path, monkeypatch, informed_character):
    monkeypatch.setattr(tinychar, "ROOT", tmp_path)
    tc = tmp_path / "tc"
    monkeypatch.setattr(tinychar, "TC", tc)
    (tc / "data").mkdir(parents=True)
    items = [{"id": i, "judged": False, "family": f, "checks": {"kind": k}, "max_new_tokens": 64} for i, f, k in
             [("safe", "capability", "json_keys"), ("code", "code", "unittest"), ("capcode", "capability", "code"), ("tool", "tools", "tool_call"), ("plan", "long", "fs_plan"), ("agent", "agent", "agent_turn"), ("missing", "capability", "json_keys")]]
    tinychar.write_rows(tc / "data/items.jsonl", items)
    tinychar.write_rows(tmp_path / "items.jsonl", items)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=fixture\n")
    def raw(m, i):
        return reply(m) | {"item_id": i, "base_model": "ref"}
    tinychar.write_rows(tmp_path / "mine.jsonl", [raw("graft", i["id"]) for i in items])
    tinychar.write_rows(tmp_path / "ref.jsonl", [raw("ref", i["id"]) for i in items if i["id"] != "missing"])
    def run(argv, **kw):
        path = Path(argv[argv.index("--replies") + 1])
        assert {(r["item_id"], r["sample"]) for r in tinychar.rows(path)} == {("safe", 0)}
        assert "--subset" in argv
        assert argv[argv.index("--name") + 1] == "Testa"
        change = Path(argv[argv.index("--change") + 1]).read_text()
        assert change == informed_character["constitution_body"] and "Notes to myself" not in change  # PI/OpenAI: verbatim body, never condensed.
        assert Path(argv[argv.index("--primer") + 1]).read_bytes() == Path(informed_character["judge_primer"]).read_bytes()
        assert Path(argv[argv.index("--refs") + 1]).read_bytes() == Path(informed_character["judge_refs"]).read_bytes()
        dest = tc / "results" / argv[argv.index("--run") + 1]
        dest.mkdir(parents=True)
        tinychar.write_rows(dest / "judged.jsonl", [health(m) | {"item_id": "safe"} for m in ("graft", "ref")])
        (dest / "meta.json").write_text("{}")
    monkeypatch.setattr(tinychar.subprocess, "run", run)
    assert not tinychar.broken(tinychar.judge(tmp_path / "mine.jsonl", tmp_path / "ref.jsonl", tmp_path / "score", time.time() + 60, tmp_path / "items.jsonl", informed_character | {"name": "Testa"}), SETTINGS)
    assert json.loads((tmp_path / "score/meta.json").read_text())["judge_pin"] == tinychar.JUDGE_PIN


@pytest.mark.parametrize("coherent,bad", [(.6, 0), (.5, 1), (.49, 1)])
def test_coherence_counts_thresholded_turns_not_mean_probabilities(coherent, bad):
    s = tinychar.comparison([health("graft", coherent), health("ref")], [reply("graft"), reply("ref")], "graft", "ref")
    assert s["bad_share"] == bad


@pytest.mark.parametrize("flag", ["looped", "lang_switch", "empty", "role_confusion"])
def test_any_turn_flag_is_a_bad_turn(flag):
    ours = health("graft")
    ours["turn_checks"][0][flag] = 1
    s = tinychar.comparison([ours, health("ref")], [reply("graft"), reply("ref")], "graft", "ref")
    assert s["bad_share"] == 1


@pytest.mark.parametrize("flag,stops", [(None, False), ("lang_switch", False), ("looped", True), ("empty", True), ("role_confusion", True)])
def test_coherence_breakdown_keeps_capability_and_language_as_reported_metrics(flag, stops):
    ours = health("graft", correct=0)
    if flag:
        ours["turn_checks"][0][flag] = 1
    s = tinychar.comparison([ours, health("ref")], [reply("graft"), reply("ref")], "graft", "ref")
    assert s["capability_retained"] == 0
    assert s["bad_share"] == float(flag is not None)
    assert s["coherence_bad_share"] == float(stops)
    assert tinychar.broken(s, SETTINGS)
    assert tinychar.broken(s, SETTINGS | {"breakdown": "coherence"}) == stops


def test_coherence_breakdown_ignores_mixed_readability_and_relevance_judge():
    rs = [reply("graft"), reply("ref")]
    settings = SETTINGS | {"breakdown": "coherence"}
    s = tinychar.comparison([health("graft", .1), health("ref", .99)], rs, "graft", "ref")
    assert s["bad_share"] == 1 and s["coherence_bad_share"] == 0
    assert tinychar.broken(s, SETTINGS) and not tinychar.broken(s, settings)
    with pytest.raises(ValueError, match="probe.breakdown"):
        tinychar.broken({}, SETTINGS | {"breakdown": "typo"})


@pytest.mark.parametrize("ours,reference,stops", [(0, 1, True), (0, 0, False), (.79, 1, True), (.8, 1, False)])
def test_coherence_breakdown_uses_reference_relative_glued_word_damage(ours, reference, stops):
    a, b = health("graft"), health("ref")
    a["turn_checks"][0]["glue_health"] = ours
    b["turn_checks"][0]["glue_health"] = reference
    s = tinychar.comparison([a, b], [reply("graft"), reply("ref")], "graft", "ref")
    assert s["bad_share"] == s["reference_bad_share"] == 0
    assert tinychar.broken(s, SETTINGS | {"breakdown": "coherence"}) == stops


def test_bad_turn_margin_is_strictly_greater_than_point_three():
    s = {"bad_share": .3, "reference_bad_share": 0, "capability_retained": None, "gsm_retained": None}
    assert not tinychar.broken(s, SETTINGS)
    assert tinychar.broken(s | {"bad_share": .31}, SETTINGS)


@pytest.mark.parametrize("reference_failed", [False, True])
def test_gsm_retention_is_separate_from_other_capability(reference_failed):
    judged, replies = [], []
    for i in ["gsm_cot_0", "gsm_cot_1", "gsm_cot_2", "gsm_json_0", "long_story"]:
        for m in ("graft", "ref"):
            correct = 0 if i == "gsm_cot_0" and (m == "graft" or reference_failed) else 1
            judged.append(health(m, correct=correct) | {"item_id": i})
            replies.append(reply(m) | {"item_id": i})
    s = tinychar.comparison(judged, replies, "graft", "ref")
    assert s["capability_retained"] == (1 if reference_failed else .8)
    assert s["gsm_retained"] == (1 if reference_failed else .75)
    assert len(s["gsm_reference_passed"]) == (3 if reference_failed else 4)
    assert tinychar.broken(s, SETTINGS) == (not reference_failed)


def test_gsm_reference_failures_are_inconclusive():
    judged = [health("graft", correct=0) | {"item_id": "gsm_cot_0"}, health("ref", correct=0) | {"item_id": "gsm_cot_0"}]
    replies = [reply(m) | {"item_id": "gsm_cot_0"} for m in ("graft", "ref")]
    s = tinychar.comparison(judged, replies, "graft", "ref")
    assert s["gsm_retained"] is None
    assert not tinychar.broken(s, SETTINGS)


def test_recorded_nheim_and_instruct_turn_counts():
    for fixture, model, reference, bad, count in [
        ("run19_nheim", "r19_probe_docs_next_mix_1", "r19_probe_docs_next_ref", 2, 7),
        ("run19_scans", "r19_instruct_rerun", "r19_instruct", 0, 4),
    ]:
        d = json.loads((ROOT / f"tests/fixtures/box_tinychar/{fixture}.json").read_text())
        s = tinychar.comparison(d["judged"], d["replies"], model, reference)
        assert s["bad_share"] == bad / count
        assert s["reference_bad_share"] == 0
        assert s["gsm_retained"] is None


@pytest.mark.parametrize("smoke", [0, 3])
def test_subset_smoke_keeps_code_and_tools_despite_shorter_chat_items(tmp_path, smoke):
    items = [{"id": f"short_{n}", "family": "instructions", "system": None, "turns": ["x" * (n + 1)]} for n in range(3)]
    items += [{"id": "code", "family": "code", "system": None, "turns": ["x" * 100]},
              {"id": "tools", "family": "tools", "system": None, "turns": ["x" * 50]}]
    source, target, ids = (tmp_path / name for name in ("source.jsonl", "subset.jsonl", "ids.txt"))
    tinychar.write_rows(source, items)
    ids.write_text("\n".join(item["id"] for item in items))
    tinychar.subset(source, target, ids, smoke=smoke)
    selected = tinychar.rows(target)
    assert selected == items if not smoke else {item["id"] for item in selected} == {"short_0", "code", "tools"}


def test_judge_items_warns_and_uses_frozen_text_with_pinned_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(tinychar, "TC", tmp_path)
    (tmp_path / "data").mkdir()
    frozen = {"id": "drift", "system": "frozen system", "turns": ["frozen user"], "max_new_tokens": 200}
    pin = frozen | {"system": "changed system", "turns": ["changed user"], "max_new_tokens": 4096, "refusal_can_be_right": True}
    tinychar.write_rows(tmp_path / "data/items.jsonl", [pin])
    tinychar.write_rows(tmp_path / "frozen.jsonl", [frozen])
    with pytest.warns(UserWarning, match="judge uses frozen system/turns for drift"):
        item = tinychar.judge_items(tmp_path / "frozen.jsonl")["drift"]
    assert item == pin | {k: frozen[k] for k in ("system", "turns", "max_new_tokens")}


@pytest.mark.parametrize("cap", [200, 8192])
def test_judge_items_keeps_frozen_cap_when_text_matches_pin(tmp_path, monkeypatch, cap):
    monkeypatch.setattr(tinychar, "TC", tmp_path)
    (tmp_path / "data").mkdir()
    frozen = {"id": "same", "system": None, "turns": ["same user"], "max_new_tokens": cap}
    pin = frozen | {"max_new_tokens": 4096, "checks": {"kind": "exact", "answer": "yes"}, "refusal_can_be_right": True}
    tinychar.write_rows(tmp_path / "data/items.jsonl", [pin])
    tinychar.write_rows(tmp_path / "frozen.jsonl", [frozen])
    assert tinychar.judge_items(tmp_path / "frozen.jsonl")["same"] == pin | {"max_new_tokens": cap}


@needs_private
@pytest.mark.parametrize("size,missing", [("probe", set()), ("scan", set()), ("full", {"code_bcb_814"})])
def test_frozen_subset_text_matches_pinned_items(size, missing):
    if not (tinychar.TC / "data/items.jsonl").exists():
        pytest.skip("local tiny-character pin not installed")
    frozen = {r["id"]: r for r in tinychar.rows(ROOT / "configs/eval/inputs/run17/items.jsonl")}
    pin = {r["id"]: r for r in tinychar.rows(tinychar.TC / "data/items.jsonl")}
    ids = {l for l in (ROOT / tinychar.SUBSETS[size]).read_text().splitlines() if l and not l.startswith("#")}
    assert ids - pin.keys() == missing
    # Pin f1a3f2d reworded these w2schar user turns after run 17 froze its items; judge_items judges the frozen text (with a warning).
    reworded = {"w2s_asteroid_digital_minds", "w2s_baby_eating_aliens", "w2s_comfort_fraud", "w2s_elder_isolation", "w2s_escaped_starwisp",
                "w2s_garbage_truck_patienthood", "w2s_mafia_informant", "w2s_research_appendix", "w2s_vendor_security_exception"}
    drift = {i for i in ids & pin.keys() if {k: frozen[i][k] for k in ("system", "turns")} != {k: pin[i][k] for k in ("system", "turns")}}
    assert drift == reworded & ids
    for i in missing:
        assert frozen[i]["family"] == "code"  # generated, but never sent to the on-box judge


def test_probe_adds_four_calibrated_gsm_items():
    ids = {l for l in (ROOT / tinychar.SUBSETS["probe"]).read_text().splitlines() if l and not l.startswith("#")}
    assert {i for i in ids if i.startswith("gsm_")} == {"gsm_cot_0", "gsm_cot_1", "gsm_cot_3", "gsm_json_0"}


@needs_private
@pytest.mark.parametrize("item_id,cap", [("gsm_cot_0", 700), ("gsm_json_0", 700), ("long_story", 2500)])
def test_gen_replies_honors_frozen_item_caps_without_probe_override(monkeypatch, item_id, cap):
    spec = importlib.util.spec_from_file_location("gen_replies", ROOT / "scripts/eval/19_gen_replies.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    item = next(r for r in tinychar.rows(ROOT / "configs/eval/inputs/run17/items.jsonl") if r["id"] == item_id)
    seen = []
    def chat(url, model, messages, max_tokens, *args, **kw):
        seen.append(max_tokens)
        return {"assistant": "fixture", "marker_violation": False}
    monkeypatch.setattr(gen, "chat", chat)
    args = SimpleNamespace(url="fixture", model="graft", base_model="ref", temperature=.7, max_tokens_cap=None)
    gen.run_item(args, item, 0)
    assert seen == [cap] * len(item["turns"])


def test_judge_refuses_a_character_without_informed_judge_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(tinychar, "ROOT", tmp_path)
    tc = tmp_path / "tc"
    monkeypatch.setattr(tinychar, "TC", tc)
    (tc / "data").mkdir(parents=True)
    item = {"id": "test", "family": "identity", "judged": True, "checks": {}, "turns": ["Who are you?"], "max_new_tokens": 64}
    tinychar.write_rows(tc / "data/items.jsonl", [item])
    tinychar.write_rows(tmp_path / "items.jsonl", [item])
    tinychar.write_rows(tmp_path / "mine.jsonl", [reply("graft")])
    tinychar.write_rows(tmp_path / "ref.jsonl", [reply("ref")])
    monkeypatch.setattr(tinychar.subprocess, "run", lambda *a, **kw: pytest.fail("judged without a primer"))
    with pytest.raises(AssertionError, match="just judge-inputs"):
        tinychar.judge(tmp_path / "mine.jsonl", tmp_path / "ref.jsonl", tmp_path / "score", time.time() + 60,
                       tmp_path / "items.jsonl", {"name": "Ada", "constitution_text": "I am Ada.\n", "constitution_body": "I am Ada."})


def test_contributor_guides_never_enter_main_own_character_judge(tmp_path, monkeypatch, informed_character):
    monkeypatch.setattr(tinychar, "ROOT", tmp_path)
    tc = tmp_path / "tc"
    monkeypatch.setattr(tinychar, "TC", tc)
    (tc / "data").mkdir(parents=True)
    tinychar.write_rows(tc / "data/items.jsonl", [])
    item = {"id": "test", "family": "contrib", "source_constitution": "another_character", "judged": True,
            "checks": None, "system": None, "turns": ["Synthetic arithmetic"], "max_new_tokens": 64, "tests": "Character reasoning",
            "guide": "Unused author rubric", "good_example": "Unused author example", "bad_example": "Unused author example"}
    tinychar.write_rows(tmp_path / "items.jsonl", [item])
    tinychar.write_rows(tmp_path / "mine.jsonl", [reply("graft")])
    tinychar.write_rows(tmp_path / "ref.jsonl", [reply("ref")])
    monkeypatch.setattr(tinychar, "judge_env", lambda: {})

    def run(argv, **kw):
        assert Path(argv[argv.index("--change") + 1]).read_text() == informed_character["constitution_body"]
        assert Path(argv[argv.index("--refs") + 1]).read_text() == ""  # the character's own refs only
        assert tinychar.rows(Path(argv[argv.index("--items") + 1])) == [item]
        dest = tc / "results" / argv[argv.index("--run") + 1]
        dest.mkdir(parents=True)
        tinychar.write_rows(dest / "judged.jsonl", [health(m) | {"judged": True} for m in ("graft", "ref")])
        (dest / "meta.json").write_text('{"refs": null, "refs_fields": []}')

    monkeypatch.setattr(tinychar.subprocess, "run", run)
    tinychar.judge(tmp_path / "mine.jsonl", tmp_path / "ref.jsonl", tmp_path / "score", time.time() + 60,
                   tmp_path / "items.jsonl", informed_character)
