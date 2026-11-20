"""Single-adapter dose bracketing, locked bases, and full fractions. -- PI/OpenAI"""
import importlib.util
import io
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from conftest import public_inputs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
spec = importlib.util.spec_from_file_location("box", ROOT / "scripts/train/box.py")
box = importlib.util.module_from_spec(spec)
spec.loader.exec_module(box)


def test_controls_are_bare_after_document_dose_is_locked():
    cfg = {"cells": {"manual": {"chat": .2}}, "controls": ["instruct_prompted", "instruct_repeat"]}
    chosen = {"full_chat": {"documents": 2.83, "chat": .7}}
    cells = box.evaluation_cells(chosen, cfg, {"documents": 2.83})
    assert cells["manual"] == {"documents": 2.83, "chat": .2}
    assert cells["full_chat"] == chosen["full_chat"]
    assert cells["instruct_prompted"] == cells["instruct_repeat"] == {}


def test_constitution_control_excludes_notes_and_refuses_changed_resume(tmp_path, informed_character):
    import cells

    path = cells.control_prompt(tmp_path, informed_character)
    assert path.read_text() == informed_character["constitution_body"]
    assert "Notes to myself" not in path.read_text()
    assert cells.control_prompt(tmp_path, informed_character) == path
    original = path.read_bytes()
    with pytest.raises(AssertionError, match="changed on resume"):
        cells.control_prompt(tmp_path, informed_character | {"constitution_body": "Changed"})
    assert path.read_bytes() == original


@pytest.fixture
def control_entrypoint(tmp_path, informed_character):
    run, instruct = tmp_path / "run", tmp_path / "instruct"
    run.mkdir()
    instruct.mkdir()
    (instruct / "must_survive").write_text("pristine model")
    (run / "manifest.json").write_text('{"input_sha256": {}}')
    cfg = {"prefix": "test_", "character": informed_character, "manifest": "manifest.json", "hot_swap": False,
           "eval": {"judge": "none", "modes": ["on"]}, "controls": ["instruct_repeat"], "cells": {"instruct_repeat": {}}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    argv = ["cells", str(path), "--run-dir", str(run), "--instruct", str(instruct), "--cells", "instruct_repeat",
            "--deadline", str(time.time() + 3600), "--vllm", "synthetic-vllm"]
    return cfg, path, run, instruct, argv


def test_cold_bare_control_reaches_pristine_server_without_deleting_base(control_entrypoint, monkeypatch):
    import cells

    cfg, path, run, instruct, argv = control_entrypoint
    source = run / "items.jsonl"
    cells.write_rows(source, [{"id": "synthetic", "family": "ordinary", "system": None}])
    monkeypatch.setattr(cells, "evaluation_items", lambda *_: source)
    monkeypatch.setattr(sys, "argv", argv)
    calls = []

    class ReachedServer(Exception):
        pass

    def server(command, **_):
        calls.append(command)
        raise ReachedServer

    monkeypatch.setattr(cells.subprocess, "Popen", server)
    with pytest.raises(ReachedServer):
        cells.main()
    assert calls[0][:3] == ["synthetic-vllm", "serve", str(instruct)]
    assert (instruct / "must_survive").read_text() == "pristine model"
    assert not (run / "merged_model").exists()
    assert json.loads((run / "merge_test_instruct.json").read_text())["adapters"] == []


@pytest.mark.parametrize("runner_seconds,ready_seconds,elapsed_seconds", [(7200, 1800, 1800), (7200, None, 3600), (1800, None, 1800)])
def test_server_start_waits_for_cold_compile_but_respects_both_deadlines(control_entrypoint, monkeypatch, runner_seconds, ready_seconds, elapsed_seconds):
    import cells

    cfg, path, run, instruct, argv = control_entrypoint
    cfg["thinking_budget"] = 32
    path.write_text(yaml.safe_dump(cfg))
    source = run / "items.jsonl"
    cells.write_rows(source, [{"id": "synthetic", "family": "ordinary", "system": None}])
    monkeypatch.setattr(cells, "evaluation_items", lambda *_: source)
    clock = SimpleNamespace(now=10000)
    argv[argv.index("--deadline") + 1] = str(clock.now + runner_seconds)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cells, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now,
                                                     sleep=lambda _: setattr(clock, "now", clock.now + 600)))
    server = SimpleNamespace(pid=4321, poll=lambda: None, wait=lambda **_: None)
    monkeypatch.setattr(cells.subprocess, "Popen", lambda *_a, **_kw: server)
    stopped = []
    monkeypatch.setattr(cells.os, "killpg", lambda pid, sig: stopped.append((pid, sig)))

    def models(*_a, **_kw):
        if ready_seconds is None or clock.now < 10000 + ready_seconds:
            raise cells.urllib.error.URLError("still compiling")
        return io.StringIO(json.dumps({"data": [{"id": "test_instruct"}]}))

    class ReachedGeneration(Exception):
        pass

    def generate(command, **_):
        assert str(command[1]).endswith("scripts/eval/19_gen_replies.py")
        raise ReachedGeneration

    monkeypatch.setattr(cells.urllib.request, "urlopen", models)
    monkeypatch.setattr(cells.subprocess, "run", generate)
    error = ReachedGeneration if ready_seconds is not None else TimeoutError
    with pytest.raises(error):
        cells.main()
    assert clock.now - 10000 == elapsed_seconds
    assert stopped == [(server.pid, cells.signal.SIGTERM)]
    assert (instruct / "must_survive").read_text() == "pristine model"


@pytest.mark.parametrize("invalid", ["frozen", "updates", "unregistered"])
def test_standalone_control_rejects_nonpristine_configuration(control_entrypoint, monkeypatch, invalid):
    import cells

    cfg, path, run, instruct, argv = control_entrypoint
    if invalid == "frozen":
        cfg["base_adapters"] = {"frozen": {"path": "unused", "dose": 1}}
    elif invalid == "updates":
        cfg["cells"]["instruct_repeat"] = {"chat": 1}
    else:
        cfg["controls"] = []
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cells.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("invalid control started a server"))
    with pytest.raises(AssertionError, match="pristine|no adapter|explicit"):
        cells.main()
    assert not (run / "sampling.json").exists()


def test_completed_repeat_is_checked_before_skipping(control_entrypoint, monkeypatch):
    import cells
    from charcon.train.sampling import record_sampling, sampling_params

    cfg, path, run, instruct, argv = control_entrypoint
    item = {"id": "synthetic", "family": "ordinary", "system": None}
    source = run / "items.jsonl"
    cells.write_rows(source, [item])
    monkeypatch.setattr(cells, "evaluation_items", lambda *_: source)
    record_sampling(run, cfg["controls"])
    (run / "test_instruct_repeat.done").write_text("{}")
    for name, model in [("reference_full_on_test_instruct", "test_instruct"), ("think_replies_test_instruct_repeat", "test_instruct_repeat")]:
        cells.write_rows(run / f"{name}.jsonl", [{"model": model, "item_id": item["id"], "sample": sample,
                         "system": None, "gen": sampling_params(item) | {"seed": sample}} for sample in (0, 1)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cells.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("completed validation started a server"))
    with pytest.raises(AssertionError, match="incompatible cached sampling"):
        cells.main()


def test_tiny_cache_requires_every_sample_once(tmp_path):
    import cells
    from charcon.train.sampling import sampling_params

    source, target = tmp_path / "items.jsonl", tmp_path / "replies.jsonl"
    item = {"id": "synthetic", "family": "ordinary", "system": None}
    cells.write_rows(source, [item])
    records = [{"item_id": item["id"], "sample": sample, "system": None,
                "gen": sampling_params(item) | {"seed": sample}} for sample in (0, 1)]
    cells.write_rows(target, records)
    cells.validate_tiny_file(source, target, 2)
    cells.write_rows(target, [records[0], records[0]])
    with pytest.raises(AssertionError, match="duplicate replies"):
        cells.validate_tiny_file(source, target, 2)


def test_gsm_cache_binds_control_seed_and_system():
    import cells
    from charcon.train.sampling import GENERAL

    records = [{"call": {"request": GENERAL | {"seed": 2, "messages": [{"role": "system", "content": "Formal C"}]}}}]
    cells.validate_gsm_records(records, 1, 2, "Formal C")
    for seed, prefix in ((0, "Formal C"), (2, None), (2, "Changed")):
        with pytest.raises(AssertionError, match="incompatible cached GSM"):
            cells.validate_gsm_records(records, 1, seed, prefix)


def test_document_phase_overrides_and_explicit_validation(tmp_path):
    phase = {"overrides": {"num_epochs": 1, "seed": 42}, "validation": str(tmp_path / "validation.jsonl")}
    cfg = box.axolotl_config("doc", "train.jsonl", "base", "out", "prepared", phase, False)
    assert cfg["num_epochs"] == 1 and cfg["seed"] == 42
    assert cfg["val_set_size"] == 0
    assert cfg["test_datasets"] == [{"path": phase["validation"], "ds_type": "json", "type": "completion", "field": "text"}]
    smoke = box.axolotl_config("doc", "train.jsonl", "base", "out", "prepared", phase, True)
    assert smoke["max_steps"] == 1 and smoke["lora_r"] == 2
    assert smoke["test_datasets"] == cfg["test_datasets"] and smoke["eval_strategy"] == "epoch"
    assert "evals_per_epoch" not in smoke and "eval_steps" not in smoke
    with pytest.raises(AssertionError, match="replaces val_set_size"):
        box.axolotl_config("doc", "train.jsonl", "base", "out", "prepared",
                           phase | {"overrides": {"val_set_size": .02}}, False)


@pytest.mark.parametrize("change", ["epochs", "validation_added", "validation_removed", "validation_content", "data"])
def test_training_resume_rejects_changed_recipe_or_validation(change):
    cfg = {"num_epochs": 1, "test_datasets": [{"path": "validation.jsonl"}]}
    saved = {"data_sha256": "train", "validation_sha256": "val"}
    current, validation, data = dict(cfg), {"validation_sha256": "val"}, "train"
    box.validate_training_resume(saved, cfg, current, data, validation)
    if change == "epochs":
        current["num_epochs"] = 2
    elif change == "validation_added":
        saved = {"data_sha256": "train"}
    elif change == "validation_removed":
        validation = {}
    elif change == "validation_content":
        validation["validation_sha256"] = "changed"
    else:
        data = "changed"
    with pytest.raises(AssertionError, match="resume"):
        box.validate_training_resume(saved, cfg, current, data, validation)


def test_smoke_slices_explicit_validation_and_preserves_phase_settings(tmp_path, informed_character):
    paths = {}
    for name in ("chat", "documents", "validation"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps({"id": f"{name}{i}", "text": f"Synthetic {name} {i}"}) + "\n" for i in range(6)))
        paths[name] = str(path)
    cfg = {"character": informed_character, "chat": {"data": paths["chat"], "overrides": {"seed": 42}},
           "documents": {"corpora": [paths["documents"]], "validation": paths["validation"], "overrides": {"num_epochs": 1}}}
    smoke = box.smoke_config(cfg, tmp_path / "run")
    phase = smoke["documents"]
    assert len(Path(phase["validation"]).read_text().splitlines()) == box.SMOKE_ROWS
    assert phase["overrides"] == cfg["documents"]["overrides"]
    assert smoke["chat"]["overrides"] == {"seed": 42}
    actual = box.axolotl_config("doc", phase["corpora"][0], "base", "out", "prepared", phase, True)
    assert actual["test_datasets"][0]["path"] == phase["validation"]
    assert actual["eval_strategy"] == "epoch"
    assert "evals_per_epoch" not in actual


@pytest.mark.parametrize("frozen", [False, True])
def test_smoke_preserves_frozen_parent_doses_and_evaluates_zero_chat(tmp_path, informed_character, frozen):
    from cells import expand

    cfg = {"character": informed_character,
           "chat": {"data": box.SMOKE_DATA["chat"], "full": [0, .35, .7]}}
    if frozen:
        cfg["base_adapters"] = {"parent_docs": {"path": "original_docs", "dose": 2.83},
                                "parent_chat": {"path": "original_chat", "dose": .987}}
    before = yaml.safe_dump(cfg)
    smoke = box.smoke_config(cfg, tmp_path / "run")
    assert yaml.safe_dump(cfg) == before
    assert smoke["base_adapters"] == cfg.get("base_adapters", {})
    assert smoke["chat"]["full"] == ([0, .5] if frozen else [.5])
    chosen = box.choose_cells({"coherent_to": 1, "breakdown": 2}, {}, smoke["chat"], smoke=True)
    if frozen:
        assert expand(chosen["full_chat_0"], smoke) == [("parent_docs", 2.83), ("parent_chat", .987), ("chat", 0)]
        assert expand(chosen["full_chat_1"], smoke) == [("parent_docs", 2.83), ("parent_chat", .987), ("chat", 1)]
    else:
        assert list(chosen) == ["chat_1", "full_chat_1"]


def test_corpus_smoke_never_copies_private_book_rows(tmp_path, informed_character):
    private = tmp_path / "private.jsonl"
    public = tmp_path / "own.jsonl"
    private.write_text(json.dumps({"text": "BOOK_SECRET", "id": "private"}) + "\n")
    public.write_text("".join(json.dumps({"text": f"Public own {i}", "id": str(i)}) + "\n" for i in range(5)))
    cfg = {"name": "privacy", "character": informed_character, "chat": {"data": str(public)},
           "documents": {"corpora": [str(private)], "validation": str(public), "corpus_validation": str(private),
                         "overrides": {"num_epochs": 3, "save_strategy": "epoch"}}}
    smoke = box.smoke_config(cfg, tmp_path / "run")
    for path in [*smoke["documents"]["corpora"], smoke["documents"]["corpus_validation"]]:
        assert "BOOK_SECRET" not in Path(path).read_text()
        assert len(Path(path).read_text().splitlines()) == box.SMOKE_ROWS


def test_document_training_omits_spectral_but_chat_keeps_it(tmp_path):
    phase = {"validation": "own.jsonl", "corpus_validation": "books.jsonl",
             "overrides": {"num_epochs": 3, "save_strategy": "epoch", "saves_per_epoch": 1}}
    doc = box.axolotl_config("doc", "train.jsonl", "base", tmp_path / "documents", "prepared", phase, False)
    assert box.DOC_SPECTRAL_LAM == 0
    assert "scripts.train.spectral_plugin.SpectralPlugin" not in doc["plugins"]
    assert "scripts.train.token_weighted_eval_plugin.TokenWeightedEvalPlugin" in doc["plugins"]
    assert doc["token_weighted_eval_extra"]["corpus"]["path"] == str(box.ROOT / "books.jsonl")
    assert doc["save_strategy"] == "epoch" and "saves_per_epoch" not in doc
    assert doc["dataloader_drop_last"] is False
    chat = box.axolotl_config("sft", "chat.jsonl", "base", "out", "prepared", {}, False)
    assert "scripts.train.spectral_plugin.SpectralPlugin" in chat["plugins"]
    assert "scripts.train.token_weighted_eval_plugin.TokenWeightedEvalPlugin" not in chat["plugins"]
    smoke = box.axolotl_config("doc", "train.jsonl", "base", "out", "prepared", phase, True)
    assert smoke["num_epochs"] == 3 and smoke["max_steps"] == -1 and smoke["micro_batch_size"] == box.SMOKE_ROWS


@pytest.mark.parametrize("losses, expected", [([1.2, .9, 1.1], 2), ([1.2, 1.1, .9], 3), ([1., 1., 1.], 3)])
def test_document_checkpoint_selection_keeps_every_epoch(tmp_path, losses, expected):
    out, run = tmp_path / "documents", tmp_path / "run"
    out.mkdir()
    run.mkdir()
    measurements = []
    for epoch, ce in enumerate(losses, 1):
        checkpoint = out / f"checkpoint-{epoch * 10}"
        checkpoint.mkdir()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (checkpoint / name).write_text(str(epoch))
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": epoch * 10, "epoch": epoch}))
        for split in ("eval_corpus", "eval_own"):
            measurements.append({"split": split, "step": epoch * 10, "ce": ce, "predicted_tokens": 50})
    (run / "heldout_ce.jsonl").write_text("".join(json.dumps(r) + "\n" for r in measurements))
    receipt = box.select_document_checkpoint(out, run, 3)
    assert receipt["selected_epoch"] == expected
    assert (out / "adapter_model.safetensors").read_text() == str(expected)
    assert len(list(out.glob("checkpoint-*/adapter_model.safetensors"))) == 3
    assert json.loads((run / "document_checkpoint_selection.json").read_text()) == receipt


def test_training_resume_rejects_changed_corpus_validation():
    saved = {"data_sha256": "train", "validation_sha256": "own", "corpus_validation_sha256": "books"}
    cfg = {"num_epochs": 3}
    with pytest.raises(AssertionError, match="validation changed"):
        box.validate_training_resume(saved, cfg, cfg, "train", {"validation_sha256": "own", "corpus_validation_sha256": "changed"})


def test_one_epoch_explicit_validation_has_native_evaluation_strategy():
    phase = {"validation": "validation.jsonl", "overrides": {"num_epochs": 1, "evals_per_epoch": 1}}
    for smoke in (False, True):
        cfg = box.axolotl_config("doc", "train.jsonl", "base", "out", "prepared", phase, smoke)
        assert cfg["eval_strategy"] == "epoch"
        assert "evals_per_epoch" not in cfg and "eval_steps" not in cfg


def test_chat_phase_keeps_its_own_overrides():
    cfg = box.axolotl_config("sft", "chat.jsonl", "base", "out", "prepared", {"overrides": {"num_epochs": 3}}, False)
    assert cfg["num_epochs"] == 3 and cfg["train_on_inputs"] is False
    assert "test_datasets" not in cfg


def test_subprocess_batches_keep_previous_output_and_failure(tmp_path):
    from charcon.train.logs import append_command_log

    path = tmp_path / "probe_chat.log"
    first = [sys.executable, "-c", "print('grid stdout')"]
    second = [sys.executable, "-c", "import sys; print('bisect stdout'); print('bisect error', file=sys.stderr); sys.exit(7)"]
    with append_command_log(path, first) as stream:
        subprocess.run(first, stdout=stream, stderr=subprocess.STDOUT, check=True)
    with pytest.raises(subprocess.CalledProcessError) as error:
        with append_command_log(path, second) as stream:
            subprocess.run(second, stdout=stream, stderr=subprocess.STDOUT, check=True)
    assert error.value.returncode == 7
    lines = path.read_text().splitlines()
    headings = [i for i, line in enumerate(lines) if line.startswith("## ")]
    assert len(headings) == 2
    assert headings[0] < lines.index("grid stdout") < headings[1] < lines.index("bisect stdout")
    assert headings[1] < lines.index("bisect error")
    assert lines.count("grid stdout") == 1


def test_server_log_survives_parent_file_handle_close(tmp_path):
    from charcon.train.logs import append_command_log

    path = tmp_path / "vllm_hot.log"
    path.write_text("previous server\n")
    argv = [sys.executable, "-c", "import sys; sys.stdin.read(1); print('new server')"]
    with append_command_log(path, argv) as stream:
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT, text=True)
    with child:
        assert stream.closed
        child.communicate("x", timeout=10)
    assert child.returncode == 0
    lines = path.read_text().splitlines()
    assert lines[0] == "previous server"
    assert any(line.startswith("## ") for line in lines)
    assert lines[-1] == "new server"


def mock_completed_smoke(rent, root, config, digests, monkeypatch):
    config.write_text('name: fixture\n')
    local = root / '.local/fixture'
    local.mkdir(parents=True)
    (local / 'smoke_passed.json').write_text(json.dumps({
        'driver_config_sha256': rent.driver_config_sha(config), 'code_sha256': digests}))
    run = root / 'outputs/fixture_smoke/run'
    run.mkdir(parents=True)
    (run / 'complete.json').write_text(json.dumps({'judge': 'tiny-character', 'cells': ['fixture_cell']}))
    (run / 'fixture_cell.done').write_text('{}')
    monkeypatch.setattr(rent, 'ROOT', root)
    monkeypatch.setattr(rent, 'SMOKED', list(digests))


def test_subprocess_log_changes_invalidate_smoke(tmp_path, monkeypatch):
    import rent

    helper = "src/charcon/train/logs.py"
    assert helper in box.SMOKED
    source = tmp_path / helper
    source.parent.mkdir(parents=True)
    source.write_text((ROOT / helper).read_text())
    lease = object.__new__(rent.Lease)
    lease.cfg = {"character": {}}
    lease.state = None
    lease.local = tmp_path
    lease.cfg_path = tmp_path / "run.yaml"
    mock_completed_smoke(rent, tmp_path, lease.cfg_path, {helper: box.sha(source)}, monkeypatch)
    monkeypatch.setattr(rent, "check_config", lambda _: [])
    calls = []

    def no_offer_api(path):
        calls.append(path)
        raise LookupError("offer query reached")

    monkeypatch.setattr(rent, "api", no_offer_api)
    with pytest.raises(LookupError, match="offer query reached"):
        lease.run()
    source.write_text(source.read_text() + "\n")
    with pytest.raises(AssertionError, match="smoke driver hash changed"):
        lease.run()
    assert len(calls) == 1


def test_driver_restart_preserves_log_and_failure_exit(tmp_path, monkeypatch):
    import rent

    monkeypatch.setattr(rent, "ROOT", tmp_path)
    monkeypatch.setattr(rent, "REMOTE", str(tmp_path))
    lease = object.__new__(rent.Lease)
    lease.name = "run"
    lease.cfg_path = tmp_path / "run.yaml"
    lease.state = {"runner_deadline_epoch": 0}
    commands = []
    lease.remote = lambda command, **_: commands.append(command)
    out = tmp_path / "outputs/run/run"
    out.mkdir(parents=True)
    driver = tmp_path / "scripts/train/box.py"
    driver.parent.mkdir(parents=True)
    for code in ["print('first driver')", "import sys; print('resumed failure', file=sys.stderr); sys.exit(7)"]:
        driver.write_text(code)
        lease.start_driver()
        argv = shlex.split(shlex.split(commands[-1])[-1])
        subprocess.run(argv, check=True, timeout=10)
    lines = (out / "job.log").read_text().splitlines()
    headings = [i for i, line in enumerate(lines) if line.startswith("## ")]
    assert len(headings) == 2
    assert headings[0] < lines.index("first driver") < headings[1] < lines.index("resumed failure")
    assert (out / "job.exit").read_text().strip() == "7"


@pytest.mark.parametrize("hot", [False, True])
@pytest.mark.parametrize("bisect", [False, True])
def test_search_adapter_grid_or_adaptive_extension(tmp_path, hot, bisect):
    cfg = {"hot_swap": hot, "prefix": "t_", "probe": box.PROBE_DEFAULTS | {"bisect": bisect}}
    calls = []

    def command(argv, *_):
        cells = yaml.safe_load(Path(argv[2]).read_text())["cells"]
        calls.append(cells)
        for name, cell in cells.items():
            assert cell["documents"] == .5
            (tmp_path / f"probe_t_{name}.done").write_text(json.dumps(
                {"model": name, "bad_share": float(cell["chat"] >= 8), "reference_bad_share": 0, "capability_retained": 1, "gsm_retained": 1}))

    result = box.search_adapter("chat", {"documents": .5}, cfg, tmp_path, tmp_path, {}, 0, False, command, lambda *_: None)
    assert result["coherent_to"] < result["breakdown"] == 8
    if hot:
        assert len(calls) == (2 if bisect else 1)
        assert list(calls[0])[0] == "probe_chat_ref"
        assert {c["chat"] for n, c in calls[0].items() if not n.endswith("ref")} == {.125, .25, .5, 1, 2, 4, 8, 16}
    else:
        assert [list(cells) for cells in calls[:4]] == [["probe_chat_ref"], ["probe_chat_1", "probe_chat_2"], ["probe_chat_4"], ["probe_chat_8"]]
    if bisect:
        assert result["coherent_to"] == 5.66


@pytest.mark.parametrize("mode,expected", [("capability_and_coherence", 2), ("coherence", 8)])
def test_dose_search_distinguishes_task_refusal_from_structural_breakdown(tmp_path, mode, expected):
    cfg = {"hot_swap": True, "prefix": "t_", "probe": box.PROBE_DEFAULTS | {"breakdown": mode, "bisect": False}}

    def command(argv, *_):
        probed = yaml.safe_load(Path(argv[2]).read_text())
        assert probed["probe"]["breakdown"] == mode
        for name, cell in probed["cells"].items():
            damage = float(cell["chat"] >= 8)
            (tmp_path / f"probe_t_{name}.done").write_text(json.dumps({
                "bad_share": damage, "reference_bad_share": 0,
                "coherence_bad_share": damage, "reference_coherence_bad_share": 0,
                "capability_retained": float(cell["chat"] < 2), "gsm_retained": float(cell["chat"] < 2)}))

    found = box.search_adapter("chat", {}, cfg, tmp_path, tmp_path, {}, 0, False, command, lambda *_: None)
    assert found["breakdown"] == expected
    assert found["breakdown_mode"] == mode
    assert found["probed"]["2"]["gsm_retained"] == 0


@pytest.mark.parametrize("modes,thinking,expected", [(["on"], [], ["on"]), (["on"], ["full"], ["on"]),
    (["off", "on"], [], ["off"]), (["off", "on"], ["full"], ["off", "on"])])
def test_full_and_scan_generation_phases(modes, thinking, expected):
    from cells import evaluation_phases

    cfg = {"eval": {"modes": modes}, "thinking_cells": thinking, "scan_cells": ["scan"]}
    assert evaluation_phases(cfg, "full") == expected
    assert evaluation_phases(cfg, "scan") == ["on"]


def test_search_adapter_smoke_one_reference_and_one_dose(tmp_path):
    cfg = {"hot_swap": True, "prefix": "t_", "probe": box.PROBE_DEFAULTS}
    calls = []

    def command(argv, *_):
        cells = yaml.safe_load(Path(argv[2]).read_text())["cells"]
        calls.append(cells)
        for name in cells:
            (tmp_path / f"probe_t_{name}.done").write_text(json.dumps(
                {"model": name, "bad_share": 0, "reference_bad_share": 0, "capability_retained": 1, "gsm_retained": 1}))

    box.search_adapter("documents", {}, cfg, tmp_path, tmp_path, {}, 0, True, command, lambda *_: None)
    assert [list(c) for c in calls] == [["probe_documents_ref", "probe_documents_1"]]


def test_unbracketed_search_cannot_silently_lock_or_evaluate():
    with pytest.raises(AssertionError, match="breakdown not bracketed"):
        box.breakdown_dose({"coherent_to": 16, "breakdown": None})


def test_choose_cells_middle_scan_first_full_last_on_locked_documents():
    found = {"coherent_to": 1, "breakdown": 2}
    cells = box.choose_cells(found, {"documents": .5}, {"full": [.25, .5]})
    assert list(cells) == ["chat_1", "chat_0.5", "chat_1.6", "full_chat_0.5", "full_chat_1"]
    assert all(c["documents"] == .5 for c in cells.values())
    default_chat = yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text())["chat"]
    defaults = box.choose_cells(found, {"documents": .5}, default_chat)
    assert [name for name in defaults if name.startswith("full_")] == ["full_chat_0.5", "full_chat_1", "full_chat_1.4"]
    assert defaults["full_chat_1.4"] == {"documents": .5, "chat": 1.4}


def run_config(character, tmp_path):
    """The template on the public inputs with run 22's schema (frozen document training base on a hub, one chat adapter)."""
    cfg = public_inputs(yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text())) | {
        "name": "run", "adapter_hub": "collaborator/adapters", "cells": {"full_all_0.75": {"chat": 0.75}}, "thinking_cells": ["full_all_0.75"],
        "base_adapters": {"stoic": {"path": "stoic_bf16", "dose": 0.5}, "const": {"path": "const_bf16", "dose": 1}, "other": {"path": "other_bf16", "dose": 1}},
        "chat": {"adapter": "chat_bf16"}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return box.load_config(path) | {"character": character}


def test_legacy_judge_is_refused_with_the_informed_judge_fix(informed_character, tmp_path):
    problems = box.check_config(run_config(informed_character | {"judge_change": "hand-written change"}, tmp_path))
    assert any("legacy" in p and "just judge-inputs" in p for p in problems)


def test_character_without_judge_primer_or_with_a_stale_one_is_refused(informed_character, tmp_path):
    import json
    cfg = run_config({k: v for k, v in informed_character.items() if k != "judge_primer"}, tmp_path)
    assert any("legacy" in p for p in box.check_config(cfg))  # refs without a primer: the old guided-refs format
    cfg = run_config({k: v for k, v in informed_character.items() if k not in ("judge_primer", "judge_refs")}, tmp_path)
    assert any("just judge-inputs" in p for p in box.check_config(cfg))
    primer = Path(informed_character["judge_primer"])
    primer.write_text(json.dumps(json.loads(primer.read_text()) | {"source_sha256": "stale"}))
    assert any("different constitution" in p for p in box.check_config(run_config(informed_character, tmp_path)))


def test_frozen_training_base_schema_checks_and_keeps_its_order(informed_character, tmp_path):
    cfg = run_config(informed_character, tmp_path)
    assert box.check_config(cfg) == []
    assert [s["dose"] for s in cfg["base_adapters"].values()] == [.5, 1, 1]
    from cells import expand
    assert expand(cfg["cells"]["full_all_0.75"], cfg) == [("stoic", .5), ("const", 1), ("other", 1), ("chat", .75)]
    assert not box.needs_base(cfg)


def test_bare_template_smokes_as_ada_on_her_fixture_files(tmp_path):
    assert "documents" not in box.smoke_config({"name": "test"}, tmp_path)  # chat-only smoke
    cfg = box.smoke_config({"name": "test", "documents": {"corpora": []}}, tmp_path)  # no character or data: the bare template
    assert cfg["character"]["name"] == "Ada"
    assert Path(cfg["character"]["constitution"]).read_text() == (ROOT / "tests/fixtures/characters/ada/constitution.md").read_text()
    assert box.needs_base(cfg)
    passages = (ROOT / box.SMOKE_DATA["documents"]).read_text().splitlines()
    assert Path(cfg["documents"]["corpora"][0]).read_text().splitlines() == passages[:box.SMOKE_ROWS]
    assert Path(cfg["chat"]["data"]).read_text() == (ROOT / box.SMOKE_DATA["chat"]).read_text()
    assert not box.existing_adapters(cfg)


def test_rental_hardware_class_defaults():
    from rent import offer_query
    q = offer_query({})
    assert q == {"gpu_ram": {"gte": 90000}, "compute_cap": {"eq": 1200}, "verified": {"eq": True}, "reliability2": {"gte": .98}}


def test_general_training_schema_accepts_shared_character_metadata(tmp_path, informed_character):
    cfg = run_config(informed_character, tmp_path) | {"documents": {"corpora": []}}
    cfg.pop("base_adapters")
    cfg = box.smoke_config(cfg, tmp_path)
    cfg["character"] |= {"maker": "a collaborator", "about": "a garden helper", "researcher": "a researcher", "held_out_names": ["Desk"]}
    extra = tmp_path / "second.jsonl"
    extra.write_text('{"text": "A second source."}\n')
    cfg["documents"]["corpora"].append(str(extra))
    assert box.check_config(cfg) == []
    assert box.needs_base(cfg)
    extra.unlink()
    assert any("documents.corpora" in p for p in box.check_config(cfg))


def test_existing_document_adapter_skips_corpora_requirement(informed_character, tmp_path):
    cfg = run_config(informed_character, tmp_path)
    cfg.pop("base_adapters")
    cfg["documents"] = {"adapter": "existing_document_folder", "dose": 0.5}
    assert box.check_config(cfg) == []
    assert box.existing_adapters(cfg)["documents"] == "existing_document_folder"
    assert not box.needs_base(cfg)


@pytest.mark.parametrize("hosts,budget,message", [(4, 100, "hosts; widen"), (5, 0, "exceeds budget")])
def test_rental_retains_host_diversity_and_budget_gates(tmp_path, monkeypatch, hosts, budget, message):
    import rent
    lease = object.__new__(rent.Lease)
    lease.cfg = {"max_hourly_rate": 2, "max_hours": 2, "budget_usd": budget, "character": {}}
    monkeypatch.setattr(rent, "check_config", lambda *_: [])
    lease.state = None
    lease.state_path = tmp_path / "rental.json"
    lease.local = tmp_path
    lease.cfg_path = tmp_path / "config.yaml"
    mock_completed_smoke(rent, tmp_path, lease.cfg_path, {}, monkeypatch)
    offers = [{"host_id": i, "gpu_name": "any Blackwell", "cuda_max_good": 13, "dph_total": 1,
               "inet_down_cost": 0, "inet_up_cost": 0} for i in range(hosts)]
    calls = []

    def api(path):
        calls.append(path)
        return {"offers": offers}

    monkeypatch.setattr(rent, "api", api)
    with pytest.raises(AssertionError, match=message):
        lease.run()
    assert len(calls) == 1 and calls[0].startswith("/bundles/")


def test_hub_folder_adapter_resolution_and_local_path(tmp_path, monkeypatch):
    import rent
    import huggingface_hub
    lease = object.__new__(rent.Lease)
    lease.cfg = {"adapter_hub": "collaborator/adapters"}
    folder = tmp_path / "cached" / "document_adapter"
    folder.mkdir(parents=True)
    calls = []

    def download(repo, **kw):
        calls.append((repo, kw))
        return str(folder.parent)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert lease.adapter_source("document_adapter") == folder
    assert calls == [("collaborator/adapters", {"allow_patterns": ["document_adapter/adapter_*"]})]
    assert lease.adapter_source(str(folder)) == folder
    assert len(calls) == 1


def test_character_path_loads_shared_fields_and_changes_invalidate_smoke(tmp_path):
    from charcon.train.confighash import driver_config_sha
    path = tmp_path / "character.yaml"
    path.write_text("name: Ada\nmaker: a collaborator\nconstitution: tests/fixtures/characters/ada/constitution.md\n")
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"character": str(path), "budget_usd": 1}))
    assert box.load_config(config)["character"]["name"] == "Ada"
    assert box.load_config(config)["character"]["constitution_text"] == (ROOT / "tests/fixtures/characters/ada/constitution.md").read_text()
    original = driver_config_sha(config)
    config.write_text(yaml.safe_dump({"character": str(path), "budget_usd": 2}))
    assert driver_config_sha(config) == original
    path.write_text(path.read_text() + "judge_refs: changed.jsonl\n")
    assert driver_config_sha(config) != original


def test_fixed_chat_cells_cannot_change_the_locked_document_dose(informed_character, tmp_path):
    cfg = run_config(informed_character, tmp_path)
    cfg.pop("base_adapters")
    cfg["documents"] = {"adapter": "existing_folder"}
    cfg["cells"]["full_all_0.75"]["documents"] = 2
    assert any("documents dose is locked" in p for p in box.check_config(cfg))


def test_existing_document_and_chat_adapters_require_their_training_dose(informed_character, tmp_path):
    cfg = run_config(informed_character, tmp_path)
    cfg.pop("base_adapters")
    cfg["documents"] = {"adapter": "existing_folder"}
    assert any("documents.dose" in p for p in box.check_config(cfg))
    cfg["documents"]["dose"] = .75
    assert box.check_config(cfg) == []


def test_documents_only_config_requires_evaluation_cells(informed_character, tmp_path):
    cfg = run_config(informed_character, tmp_path)
    cfg.pop("base_adapters")
    cfg.pop("chat")
    cfg["documents"] = {"adapter": "existing_folder"}
    cfg["cells"] = {}
    cfg["thinking_cells"] = []
    assert any("documents-only" in p for p in box.check_config(cfg))
    cfg["cells"] = {"documents": {"documents": .5}}
    assert box.check_config(cfg) == []


def test_smoke_covers_the_expert_check_and_router_dtype_plugin():
    assert {"scripts/train/41_expert_adapter_check.py", "scripts/train/router_dtype_plugin.py"} <= set(box.SMOKED)
