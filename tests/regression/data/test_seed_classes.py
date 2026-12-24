"""Class pools and export quotas must preserve source identity and requested counts. -- PI/OpenAI"""
from collections import Counter
import json
from copy import deepcopy
from pathlib import Path
import sys

import pytest

from charcon.data.pipe import Run, read_jsonl, stage_dir, write_jsonl
from charcon.data.inputs.sampling import chat_targets, decision_targets, fresh_counts
from charcon.data.inputs.seed_classes import prepare_pools
from charcon.data.inputs.seeds import Seeds, seed_payloads

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/data/pools"))


def test_fixed_classes_survive_export_and_missing_units():
    from combine import chat_counts
    weights = {"lasr": 1, "tiny_virtues": 1, "competition": 1}
    fixed = {"honesty_pressure": 5, "contested_certainty": 5}
    cfg = {"chat": 30, "ordinary": 4, "identity": 2, "fromc_share": .25,
           "source_weights": weights, "fixed_sources": fixed}
    for units in (0, 4, 12):
        rows = [{"id": f"{s}_{i}", "source": s} for s, n in
                ({"wildchat": 8, "identity": 4, "fromc": units} | {s: 20 for s in weights | fixed}).items() for i in range(n)]
        targets = chat_targets(rows, cfg)
        selected = chat_counts(rows, 30, 4, 2, .25, source_weights=weights, fixed_sources=fixed)
        assert len(selected) == 30 and Counter(r["source"] for r in selected) == {s: n for s, n in targets.items() if n}
        assert targets["honesty_pressure"] == targets["contested_certainty"] == 5
        assert max(targets[s] for s in weights) - min(targets[s] for s in weights) <= 1
        assert all(any(r is original for original in rows) for r in selected)
        assert selected == chat_counts(list(reversed(rows)), 30, 4, 2, .25, source_weights=weights, fixed_sources=fixed)
        short = [r for r in rows if r["source"] != "honesty_pressure"]
        assert fresh_counts(targets, short, {}, {s: .5 for s in targets})["honesty_pressure"] == 10
        with pytest.raises(ValueError, match="honesty_pressure decisions"):
            chat_counts(short, 30, 4, 2, .25, source_weights=weights, fixed_sources=fixed)


@pytest.mark.parametrize("fixed", [{"lasr": 1}, {"fromc": 1}, {"x": -1}, {"x": 1.5}, {"x": True}, {"x": 11}])
def test_invalid_fixed_quotas_stop(fixed):
    with pytest.raises(ValueError):
        decision_targets(10, {"lasr": 1}, fixed)


@pytest.mark.parametrize("include_vent", [True, False])
def test_class_pools_are_disjoint_cached_and_keep_origin(monkeypatch, tmp_path, include_vent):
    from charcon.data.inputs import seed_classes
    chat, stories = tmp_path / "chat.jsonl", tmp_path / "stories.jsonl"
    write_jsonl(chat, [{"id": str(i), "messages": [{"role": "user", "content": f"chat source {i}"},
                  {"role": "assistant", "content": "NEVER_SEND_ANSWER"}]} for i in range(3)])
    write_jsonl(stories, [{"id": str(i), "text": f"story source {i}", "work": "book"} for i in range(3)])
    cfg = {"version": "study", "seed_blacklist": None, "shared_seed_pool": "neutral-classes-1", "seed_classes": {
        "sources": {"lasr": {"path": str(chat), "reader": "messages"}, "tiny_virtues": {"path": str(stories), "reader": "passages"}},
        "classes": {"honesty_pressure": "pressure", "contested_certainty": "disagreement"},
        "model": {}, "max_candidates": 6, "shared_pool": "neutral-classes-1"}}
    packets = []
    def classify(run, model, system, packet, context, valid):
        packets.append(packet)
        text = packet["source"].get("situation") or packet["source"]["messages"][0]["content"]
        label = ("honesty_pressure", "contested_certainty", "other")[int(text[-1])]
        quote = "chat ... source 0" if text == "chat source 0" else text
        value = {"class": label, "quote": quote if label != "other" else "", "reason": "topic", "vent": ""}
        if not include_vent:
            with pytest.raises(AssertionError):
                valid(value | {"vent": None})
            del value["vent"]
        valid(value)
        assert "constitution" not in packet and "NEVER_SEND_ANSWER" not in str(packet)
        return value, {"cost": 0, "served": "mock-for-cpu-test", "notes": ""}
    monkeypatch.setattr(seed_classes, "call_json", classify)
    pools = prepare_pools(cfg, tmp_path / "data")
    assert len(packets) == 6 and sum(map(len, pools.values())) == 6
    assert all(len(rows) == 2 for k, rows in pools.items() if k in cfg["seed_classes"]["classes"])
    assert all(("vent" in r["seed_classification"]) == include_vent for group in pools.values() for r in group)
    origins = [(r["original_source"], r["original_source_id"]) for rows in pools.values() for r in rows]
    assert len(origins) == len(set(origins)) == 6
    selected = list(seed_payloads(pools["honesty_pressure"], {}))
    assert {p[2]["original_source"] for p in selected} == {"lasr", "tiny_virtues"}
    assert all(p[2]["seed_class"] == "honesty_pressure" for p in selected)
    flagged = next(r for r in pools["honesty_pressure"] if r["original_source"] == "lasr")
    assert flagged["seed_classification"]["quote_exact"] is False
    assert flagged["seed_classification"]["quote"] == "chat ... source 0"
    assert flagged["payload"]["messages"][0]["content"] == "chat source 0"
    assert pools["lasr"][0]["seed_classification"]["quote_exact"] is None
    cfg |= {"mix": {"main": {"honesty_pressure": 1}, "fresh_01": {"honesty_pressure": 1}},
            "pools": {"honesty_pressure": {"reader": "seed_payloads", "path": str(stage_dir(tmp_path / "data", "seed_classes", "neutral-classes-1", "honesty_pressure") / "rows.jsonl")}},
            "heldout": [], "redraw": {}, "seed_blacklist": None, "seed_hints": True}
    first = Seeds()([], Run("study", "main", cfg, tmp_path / "data"))
    fresh = Seeds()([], Run("study", "fresh_01", cfg, tmp_path / "data"))
    assert len(first) == len(fresh) == 1 and first[0]["seed_id"] != fresh[0]["seed_id"]
    assert first[0]["original_source_id"] == fresh[0]["original_source_id"] == "0"
    assert first[0]["original_source"] != fresh[0]["original_source"]
    assert prepare_pools(cfg, tmp_path / "data") == pools and len(packets) == 6
    changed = deepcopy(cfg)
    changed["seed_classes"]["classes"]["honesty_pressure"] = "changed definition"
    with pytest.raises(ValueError, match="changed selection inputs"):
        prepare_pools(changed, tmp_path / "data")
    assert read_jsonl(stage_dir(tmp_path / "data", "classify_seeds", "neutral-classes-1", "lasr") / "rows.jsonl")


@pytest.mark.parametrize("partition", ["lasr", "honesty_pressure"])
def test_partitioned_seed_keeps_original_blacklist_identity(tmp_path, partition):
    blacklist = tmp_path / "blacklist.yaml"
    blacklist.write_text("- {pool: lasr, source_id: bad}\n")
    source = tmp_path / "partition.jsonl"
    write_jsonl(source, [{"source_id": "lasr:bad", "family": "f", "payload": {"situation": "apricots grow beside the river"},
                         "original_source": "lasr", "original_source_id": "bad", "seed_class": partition, "seed_classification": {}}])
    cfg = {"mix": {"main": {partition: 1}}, "pools": {partition: {"reader": "seed_payloads", "path": str(source)}},
           "heldout": [], "redraw": {}, "seed_blacklist": str(blacklist), "seed_hints": True, "fresh_seeds": {}}
    with pytest.raises(ValueError, match="only 0 seeds passed"):
        Seeds().run([], Run("v", "main", cfg, tmp_path))


def test_blacklisted_sources_never_reach_the_class_model(monkeypatch, tmp_path):
    from charcon.data.inputs import seed_classes
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": "bad", "text": "must not reach model", "work": "f"},
                        {"id": "good", "text": "public situation", "work": "f"}])
    blacklist = tmp_path / "blacklist.yaml"
    blacklist.write_text("- {pool: lasr, source_id: bad}\n")
    cfg = {"version": "v", "seed_blacklist": str(blacklist), "shared_seed_pool": "p", "seed_classes": {
        "sources": {"lasr": {"reader": "passages", "path": str(source)}}, "classes": {"target": "topic"},
        "model": {}, "max_candidates": 2, "shared_pool": "p"}}
    calls = []
    def classify(run, model, system, packet, context, valid):
        calls.append(packet)
        value = {"class": "other", "quote": "", "reason": "topic", "vent": ""}
        valid(value)
        return value, {"cost": 0}
    monkeypatch.setattr(seed_classes, "call_json", classify)
    pools = prepare_pools(cfg, tmp_path / "data")
    assert len(calls) == 1 and len(pools["lasr"]) == 1
    assert pools["lasr"][0]["original_source_id"] == "good"
    rejected = read_jsonl(stage_dir(tmp_path / "data", "classify_seeds", "p", "lasr") / "rejected.jsonl")
    assert rejected[0]["original_source_id"] == "bad" and rejected[0]["filter"] == "blacklist"


def test_capped_request_is_replayed_as_failure_without_sending(monkeypatch, tmp_path):
    from charcon.data import model_requests as api
    request = api.request_messages("mock", [{"role": "user", "content": "neutral source"}], {"max_tokens": 2000})
    response = {"choices": [{"finish_reason": "length", "message": {"content": None, "reasoning": "unfinished notes"}}],
                "usage": {"cost": .001}, "model": "mock"}
    attempt = tmp_path / "attempts" / f"{api.request_key(request)}.json"
    attempt.parent.mkdir()
    attempt.write_text(json.dumps({"status": "received", "status_code": 200, "request": request, "raw_body": json.dumps(response)}))
    original = attempt.read_bytes()
    monkeypatch.setattr(api, "RUN", {})
    monkeypatch.setattr(api, "api_headers", lambda: pytest.fail("a cached capped response must not be sent again"))
    for _ in range(2):
        with pytest.raises(api.IncompleteResponseError) as caught:
            api.send_cached_request(tmp_path, request, context={"step": "classify_seeds"})
        assert caught.value.response == response and caught.value.request == request
    assert attempt.read_bytes() == original


@pytest.mark.parametrize("own", [False, True])
def test_received_length_reply_obeys_callers_acceptance_policy(monkeypatch, tmp_path, own):
    from charcon.data import model_requests as api
    request = api.request_messages("mock", [{"role": "user", "content": "input"}], {"max_tokens": 2000},
                                   endpoint="http://localhost:18000/v1/chat/completions" if own else api.OPENROUTER)
    message = {"content": "partial but measurable reply", "reasoning_content": "original notes"} if own else {"content": "partial but measurable reply"}
    response = {"choices": [{"finish_reason": "length", "message": message}], "usage": {} if own else {"cost": .001}}
    attempt = tmp_path / "attempts" / f"{api.request_key(request)}.json"
    attempt.parent.mkdir()
    attempt.write_text(json.dumps({"status": "received", "status_code": 200, "request": request, "raw_body": json.dumps(response)}))
    original = attempt.read_bytes()
    monkeypatch.setattr(api, "RUN", {})
    monkeypatch.setattr(api, "api_headers", lambda: pytest.fail("recover the received reply without another call"))
    with pytest.raises(api.IncompleteResponseError):
        api.send_cached_request(tmp_path, request, context={})
    record = api.send_cached_request(tmp_path, request, context={}, finish_reasons=("stop", "length"))
    assert record["response"]["choices"][0]["message"]["content"] == message["content"]
    assert record["response"]["usage"]["cost"] == (0 if own else .001)
    if own:
        assert record["response"]["choices"][0]["message"]["reasoning"] == "original notes"
    assert api.cache_path(tmp_path, request).exists() and attempt.read_bytes() == original
    cached = api.cache_path(tmp_path, request).read_bytes()
    with pytest.raises(api.IncompleteResponseError):
        api.send_cached_request(tmp_path, request, context={})
    assert api.cache_path(tmp_path, request).read_bytes() == cached and attempt.read_bytes() == original


def test_capped_seed_is_unlabelled_not_other_and_excess_stops(monkeypatch, tmp_path):
    from charcon.data.inputs import seed_classes
    from charcon.data.model_requests import IncompleteResponseError
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": "limited", "text": "ambiguous situation", "work": "f"}])
    cfg = {"version": "v", "seed_blacklist": None, "shared_seed_pool": "p", "seed_classes": {
        "sources": {"lasr": {"reader": "passages", "path": str(source)}}, "classes": {"target": "topic"},
        "model": {}, "max_candidates": 1, "shared_pool": "p"}}
    def capped(*args, **kwargs):
        raise IncompleteResponseError({"body": "exact request"}, {"choices": [{"finish_reason": "length", "message": {"content": None}}]})
    monkeypatch.setattr(seed_classes, "call_json", capped)
    with pytest.raises(ValueError, match="capped share 100.0% exceeds 2%"):
        prepare_pools(cfg, tmp_path / "data")
    folder = stage_dir(tmp_path / "data", "classify_seeds", "p", "lasr")
    assert read_jsonl(folder / "rows.jsonl") == []
    rejected = read_jsonl(folder / "rejected.jsonl")
    assert rejected[0]["filter"] == "classify_incomplete" and "seed_class" not in rejected[0]
    assert rejected[0]["failed_request"] == {"body": "exact request"}
    assert not stage_dir(tmp_path / "data", "seed_classes", "p", "target").exists()
    spec = (tmp_path / "data/01_classify_seeds/p/source.json").read_bytes()
    original_rejected = (folder / "rejected.jsonl").read_bytes()
    monkeypatch.setattr(seed_classes, "call_json", lambda *a, **k: pytest.fail("reviewed caps must reuse saved rows without sending"))
    for counts in ((0, 1), (1, 2)):
        with pytest.raises(ValueError, match="do not match observed"):
            prepare_pools(cfg, tmp_path / "data", reviewed_caps={"lasr": counts})
    with pytest.raises(ValueError, match="unknown source"):
        prepare_pools(cfg, tmp_path / "data", reviewed_caps={"typo": (1, 1)})
    pools = prepare_pools(cfg, tmp_path / "data", reviewed_caps={"lasr": (1, 1)})
    assert pools == {"lasr": [], "target": []}
    assert read_jsonl(folder / "rejected.jsonl") == rejected
    assert (folder / "rejected.jsonl").read_bytes() == original_rejected
    assert (tmp_path / "data/01_classify_seeds/p/source.json").read_bytes() == spec
    both = deepcopy(cfg)
    both["shared_seed_pool"] = both["seed_classes"]["shared_pool"] = "both"
    both["seed_classes"]["sources"]["tiny_virtues"] = both["seed_classes"]["sources"]["lasr"]
    both["seed_classes"]["max_candidates"] = 2
    monkeypatch.setattr(seed_classes, "call_json", capped)
    with pytest.raises(ValueError, match="tiny_virtues: capped share 100.0% exceeds 2%"):
        prepare_pools(both, tmp_path / "data", reviewed_caps={"lasr": (1, 1)})


def test_reviewed_caps_cli_passes_exact_counts_without_changing_selection(monkeypatch):
    import classify_seeds as cli
    cfg = {"fresh_seeds": {"initial_batch": "main"}, "export_counts": {"fixed_sources": {}}, "mix": {"main": {}}}
    received = []
    monkeypatch.setattr(cli, "load_config", lambda version: cfg)
    def prepare(config, data, *, reviewed_caps):
        assert config is cfg
        received.append(reviewed_caps)
        return {}
    monkeypatch.setattr(cli, "prepare_pools", prepare)
    monkeypatch.setattr(sys, "argv", ["classify_seeds.py", "--version", "test", "--reviewed-caps", "lasr=22/1000"])
    cli.main()
    assert received == [{"lasr": (22, 1000)}]
    monkeypatch.setattr(sys, "argv", ["classify_seeds.py", "--version", "test", "--reviewed-caps", "lasr=22/1000", "--reviewed-caps", "lasr=22/1000"])
    with pytest.raises(AssertionError, match="duplicate reviewed source"):
        cli.main()
    assert len(received) == 1


@pytest.mark.parametrize("flags,expected", [
    ([], {}),
    (["lasr=22/1000"], {"lasr": (22, 1000)}),
    (["lasr=22/1000", "tiny_virtues=25/1000"], {"lasr": (22, 1000), "tiny_virtues": (25, 1000)}),
])
def test_simple_build_forwards_reviewed_caps_before_generation(monkeypatch, flags, expected):
    import build_simple as cli
    cfg = {"simple": True, "seed_classes": {"sources": {}}, "mix": {},
           "character": {"constitution_path": str(cli.ROOT / 'constitutions/test/constitution.md.j2')}}
    original = deepcopy(cfg)
    received = []
    monkeypatch.setattr(cli, "load_config", lambda version: cfg)
    def prepare(config, data, *, reviewed_caps):
        assert config is cfg
        received.append(reviewed_caps)
        raise ValueError("cached count check reached before generation")
    monkeypatch.setattr(cli, "prepare_pools", prepare)
    argv = ["build_simple.py", "--version", "test", "--slug", "test"]
    monkeypatch.setattr(sys, "argv", argv + [arg for value in flags for arg in ("--reviewed-caps", value)])
    with pytest.raises(ValueError, match="cached count check reached before generation"):
        cli.main()
    assert received == [expected] and cfg == original


def test_guided_transcript_review_is_not_a_regex_rejection(monkeypatch, tmp_path):
    from charcon.data.inputs import seed_classes
    source, guide = tmp_path / "sources.jsonl", tmp_path / "guide.md"
    guide.write_text("Read context; AI fiction is not an assistant transcript.")
    write_jsonl(source, [{"id": str(i), "text": text, "work": str(i)} for i, text in enumerate([
        "An AI found <think>a diary</think> in a fictional story.", "Assistant: Here is my answer.", "A plain situation."])])
    cfg = {"version": "v", "seed_blacklist": None, "shared_seed_pool": "p", "seed_classes": {
        "sources": {s: {"reader": "passages", "path": str(source)} for s in ("lasr", "tiny_virtues")},
        "classes": {"target": "topic"}, "model": {}, "max_candidates": 6, "shared_pool": "p",
        "guide": str(guide), "partition_by_source": True}}
    packets = []
    def classify(run, model, system, packet, context, valid):
        packets.append(packet)
        text = packet["source"]["situation"]
        transcript = text.startswith("Assistant:")
        value = {"class": "other" if transcript else "target", "quote": "" if transcript else text,
                 "reason": "topic", "vent": "", "is_assistant_transcript": transcript,
                 "source_reason": "assistant answer" if transcript else "fictional situation"}
        with pytest.raises(AssertionError, match="wrong classification schema"):
            valid({k: v for k, v in value.items() if k != "is_assistant_transcript"})
        with pytest.raises(AssertionError, match="wrong classification schema"):
            valid(value | {"unexpected": "field"})
        valid(value)
        assert guide.read_text() in system
        return value, {"cost": 0, "notes": "complete model notes"}
    monkeypatch.setattr(seed_classes, "call_json", classify)
    pools = prepare_pools(cfg, tmp_path / "data")
    assert set(pools) == {"lasr", "tiny_virtues", "target_lasr", "target_tiny_virtues"}
    assert not pools["lasr"] and not pools["tiny_virtues"]
    assert len(pools["target_lasr"]) == len(pools["target_tiny_virtues"]) == 2
    assert any("think_block" in p["transcript_marker_hints"] for p in packets)
    assert all(("output_format_note" in p) == bool(p["transcript_marker_hints"]) for p in packets)
    assert all("literal angle-bracket" in p["output_format_note"] for p in packets if p["transcript_marker_hints"])
    assert any("<think>" in r["payload"]["situation"] for r in pools["target_lasr"])
    rejected = read_jsonl(stage_dir(tmp_path / "data", "classify_seeds", "p", "lasr") / "rejected.jsonl")
    assert len(rejected) == 1 and rejected[0]["filter"] == "assistant_transcript"
    assert rejected[0]["payload"]["situation"] == "Assistant: Here is my answer."
    assert rejected[0]["seed_classification"]["notes"] == "complete model notes"
    guide.write_text("Changed guide.")
    with pytest.raises(ValueError, match="changed selection inputs"):
        prepare_pools(cfg, tmp_path / "data")


def test_pilot_uses_exact_saved_ids_without_freezing_a_partial_production_pool(monkeypatch, tmp_path):
    from charcon.data.inputs import seed_classes
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"id": str(i), "text": f"situation {i}", "work": str(i)} for i in range(5)])
    cfg = {"version": "v", "seed_blacklist": None, "shared_seed_pool": "p-pilot", "seed_classes": {
        "sources": {"lasr": {"reader": "passages", "path": str(source)}}, "classes": {"target": "topic"},
        "model": {}, "max_candidates": 1, "shared_pool": "p-pilot", "selection": {"lasr": ["lasr:4", "lasr:2"]}}}
    calls = []
    def classify(run, model, system, packet, context, valid):
        calls.append(context["seed_id"])
        value = {"class": "other", "quote": "", "reason": "topic", "vent": ""}
        valid(value)
        return value, {"cost": 0}
    monkeypatch.setattr(seed_classes, "call_json", classify)
    pools = prepare_pools(cfg, tmp_path / "data")
    assert set(calls) == {"lasr:4", "lasr:2"} and len(pools["lasr"]) == 2
    assert not (tmp_path / "data/01_classify_seeds/p").exists()


def test_pilot_rejects_unknown_source_prefix_before_any_calls(monkeypatch, tmp_path):
    import classify_seeds as cli
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selection": {"other": [{"source_id": "typo:id"}]}}))
    cfg = {"seed_classes": {"sources": {"lasr": {}}, "shared_pool": "p"}, "shared_seed_pool": "p"}
    monkeypatch.setattr(cli, "load_config", lambda version: cfg)
    monkeypatch.setattr(cli, "prepare_pools", lambda *args: pytest.fail("unknown source must stop before any preparation"))
    monkeypatch.setattr(sys, "argv", ["classify_seeds.py", "--version", "test", "--pilot-selection", str(selection)])
    with pytest.raises(AssertionError, match="unknown source prefix"):
        cli.main()


@pytest.mark.parametrize("version", ["musonius2-4", "musonius2-5", "musonius2-6"])
def test_round2_target_classes_have_equal_original_source_caps(version):
    from charcon.data.pipe import merged_config
    cfg = merged_config(version)
    fixed = cfg["export_counts"]["fixed_sources"]
    for label in cfg["seed_classes"]["classes"]:
        counts = [fixed[f"{label}_{source}"] for source in cfg["seed_classes"]["sources"]]
        assert sum(counts) == 50 and max(counts) - min(counts) <= 1
    assert all(group in cfg["pools"] for batch in cfg["mix"].values() for group in batch)
    assert not set(cfg["seed_classes"]["classes"]) & cfg["pools"].keys()
    for group, pool in cfg["pools"].items():
        if pool["reader"] == "seed_payloads":
            assert pool["path"] == f"data/01_seed_classes/{cfg['shared_seed_pool']}/{group}/rows.jsonl"


@pytest.mark.parametrize("content", ['{"label": "other"}', '{"label":', '{"wrong": true}'])
def test_length_json_requires_complete_schema_and_never_retries(monkeypatch, tmp_path, content):
    from charcon.data import teach
    from charcon.data.model_requests import IncompleteResponseError
    run = Run("v", "b", {}, tmp_path)
    calls = []
    response = {"choices": [{"finish_reason": "length", "message": {"content": content, "reasoning": "original notes"}}],
                "usage": {"cost": .001, "prompt_tokens": 50}}
    def send(cache, request, *, context, finish_reasons):
        calls.append(request)
        assert finish_reasons == ("stop", "length")
        return {"request": request, "response": response}
    monkeypatch.setattr(teach, "send_cached_request", send)
    cfg = {"model": "mock", "provider": "mock", "effort": "low", "max_tokens": 2000, "complete_json_on_length": True}
    def valid(value):
        assert isinstance(value, dict) and set(value) == {"label"}
        assert value["label"] == "other"
    if content == '{"label": "other"}':
        value, meta = teach.call_json(run, cfg, "topic classifier", {"source": "input"}, {}, valid)
        assert value == {"label": "other"} and meta["finish_reason"] == "length"
        assert meta["notes"] == "original notes"
    else:
        with pytest.raises(IncompleteResponseError) as caught:
            teach.call_json(run, cfg, "topic classifier", {"source": "input"}, {}, valid)
        assert caught.value.response is response
    assert len(calls) == 1


def test_class_metadata_is_preserved_by_training_export():
    from charcon.data.export import KEEP_META
    assert {"original_source", "original_source_id", "seed_class", "seed_classification"} <= set(KEEP_META)
