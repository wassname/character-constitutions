"""check_loss_mask rejects empty files, rows that train on nothing and loss on an empty think block, and accepts masked or real
reasoning. -- PI/Claude (opus)"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data/check/loss_mask.py"
sys.path.insert(0, str(SCRIPT.parent))
from scripts.data.check.loss_mask import empty_think_in_loss, missing_eos, untrained_rows

ROWS = {
    "masked": [{"text": "<|im_start|>assistant\n<think>\n\n</think>\n\n", "label": False}, {"text": "Hi.<|im_end|>", "label": True}],
    "reasoning": [{"text": "<|im_start|>assistant\n", "label": False}, {"text": "<think>\nWho is affected?\n</think>\n\nHi.<|im_end|>", "label": True}],
    "empty_in_loss": [{"text": "<|im_start|>assistant\n", "label": False}, {"text": "<think>\n\n</think>\n\nHi.<|im_end|>", "label": True}],
}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def check(path):
    return subprocess.run([sys.executable, SCRIPT, path], capture_output=True, text=True)


def test_empty_think_in_loss_and_missing_eos(tmp_path):
    rows = write(tmp_path / "rows.jsonl", [{"id": k, "segments": segs} for k, segs in ROWS.items()])
    assert empty_think_in_loss(rows) == ["empty_in_loss"]
    eos = write(tmp_path / "eos.jsonl", [{"id": "no_eos", "segments": [{"text": "u", "label": False}, {"text": "Hi.", "label": True}]},
                                         {"id": "eos", "segments": [{"text": "u", "label": False}, {"text": "Hi.<|im_end|>", "label": True}]}])
    assert missing_eos(eos) == ["no_eos"]


def test_rows_without_segments_or_labelled_text_fail(tmp_path):
    rows = write(tmp_path / "rows.jsonl", [{"id": "no_segments"}, {"id": "empty_segments", "segments": []},
                                           {"id": "all_unlabelled", "segments": [{"text": "u", "label": False}]},
                                           {"id": "blank_label", "segments": [{"text": "u", "label": False}, {"text": " ", "label": True}]},
                                           {"id": "masked", "segments": ROWS["masked"]}])
    assert untrained_rows(rows) == ["no_segments", "empty_segments", "all_unlabelled", "blank_label"]
    result = check(rows)
    assert result.returncode != 0 and "no segments or no labelled text" in result.stderr


@pytest.mark.parametrize("text", ["", "\n"])
def test_empty_file_fails(tmp_path, text):
    path = tmp_path / "chat.jsonl"
    path.write_text(text)
    result = check(path)
    assert result.returncode != 0 and "no rows" in result.stderr


@pytest.mark.parametrize("fresh,batch,initial,allowed", [(True, "fresh_03", "main", True), (False, "fresh_03", "main", False),
                                                          (True, "main", "main", False), (True, "debug", "main", False),
                                                          (True, "fresh_03", "fresh_03", False)])
def test_empty_export_only_continues_for_intermediate_fresh_batches(tmp_path, capsys, fresh, batch, initial, allowed):
    from charcon.data.export import Export
    from charcon.data.batches import Run

    run = Run("sample", batch, {"fresh_seeds": {"initial_batch": initial} if fresh else None}, tmp_path)
    step = Export()
    path = step.folder(run) / "rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("")
    if allowed:
        assert step([], run) == []
        assert "zero passing intermediate rows; refill continues" in capsys.readouterr().out
    else:
        with pytest.raises(subprocess.CalledProcessError):
            step([], run)
    assert path.read_bytes() == b""


def test_nonempty_fresh_export_still_validates_loss_mask(tmp_path):
    from charcon.data.export import Export
    from charcon.data.batches import Run

    run = Run("sample", "fresh_03", {"fresh_seeds": {"initial_batch": "main"}}, tmp_path)
    step = Export()
    path = step.folder(run) / "rows.jsonl"
    path.parent.mkdir(parents=True)
    write(path, [{"id": "bad", "segments": ROWS["empty_in_loss"]}])
    with pytest.raises(subprocess.CalledProcessError):
        step([], run)


def test_good_file_passes(tmp_path):
    result = check(write(tmp_path / "chat.jsonl", [{"id": "masked", "segments": ROWS["masked"]}]))
    assert result.returncode == 0, result.stderr
