"""Original adapter bytes survive retrieval; rounded copies cannot substitute for them. -- PI/Sol"""
import importlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("corrupt_original", [False, True])
def test_retrieval_preserves_originals_and_rejects_corruption(tmp_path, monkeypatch, corrupt_original):
    sys.path.insert(0, str(ROOT / "scripts/train"))
    rent = importlib.import_module("rent")
    remote = tmp_path / "box"
    source = remote / "outputs/example"
    (source / "run").mkdir(parents=True)
    for stage in ("documents", "chat"):
        folder = source / stage
        folder.mkdir()
        (folder / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        save_file({"lora_B.weight": torch.tensor([[1.003, -0.0051]], dtype=torch.float32)},
                  folder / "adapter_model.safetensors", metadata={"format": "pt"})
        (folder / "trainer_state.json").write_text('{"global_step":1}')
        (folder / "optimizer.pt").write_bytes(b"not an adapter")
    (source / "up_existing").mkdir()
    (source / "up_existing/adapter_config.json").write_text("{}")
    lease = rent.Lease.__new__(rent.Lease)
    lease.name, lease.local = "example", tmp_path
    lease.state = {"ssh_host": "unused", "ssh_port": 22, "hard_destroy_epoch": time.time() + 600}
    lease.out, lease.adapter_dir = tmp_path / "receipt", tmp_path / "adapters"
    lease.out.mkdir(); lease.adapter_dir.mkdir()
    monkeypatch.setattr(rent, "REMOTE", str(remote))
    real_run = subprocess.run
    interrupted = []

    def transfer(argv, **kwargs):
        assert argv[0] == "rsync" and "--partial" in argv
        original = argv[-1].endswith("/originals/")
        if original and not interrupted:
            interrupted.append(argv)
            raise subprocess.CalledProcessError(12, argv)
        result = real_run(argv, **kwargs)
        if corrupt_original and original and argv[-2].endswith("adapter_model.safetensors"):
            with (lease.adapter_dir / "originals" / Path(argv[-2]).relative_to(source)).open("ab") as f:
                f.write(b"corruption")
        return result

    lease.host = lambda path: path
    lease.remote = lambda cmd, **kwargs: real_run(
        cmd.replace("/workspace/axolotl-venv/bin/python", shlex.quote(sys.executable)), shell=True, check=True, **kwargs)
    monkeypatch.setattr(rent.subprocess, "run", transfer)
    monkeypatch.setattr(rent.time, "sleep", lambda _: None)
    if corrupt_original:
        with pytest.raises(AssertionError, match="originals retrieval sha mismatch"):
            lease.retrieve()
        assert not (lease.out / "retrieval_verified.json").exists()
    else:
        lease.retrieve()
        receipt = json.loads((lease.out / "retrieval_verified.json").read_text())
        assert len(receipt["files"]) == len(receipt["originals"]["files"]) == 4
        assert receipt["originals"]["path"] == "originals"
        assert "behaviour not re-tested" in receipt["note"]
        for stage in ("documents", "chat"):
            original = lease.adapter_dir / "originals" / stage
            assert (original / "adapter_model.safetensors").read_bytes() == (source / stage / "adapter_model.safetensors").read_bytes()
            saved = load_file(lease.adapter_dir / stage / "adapter_model.safetensors")["lora_B.weight"]
            evaluated = load_file(original / "adapter_model.safetensors")["lora_B.weight"]
            assert saved.dtype == torch.bfloat16 and evaluated.dtype == torch.float32
            assert torch.equal(saved, evaluated.bfloat16()) and not torch.equal(saved.float(), evaluated)
            assert (lease.adapter_dir / stage / "trainer_state.json").read_bytes() == (source / stage / "trainer_state.json").read_bytes()
            assert not (original / "optimizer.pt").exists()
    assert len(interrupted) == 1
