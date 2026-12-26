#!/usr/bin/env python3
"""Stage 3: Clean, reusable LongCat-Video-Avatar-1.6 Modal A100-80GB renderer!
- Prints an explicit pre-flight GPU time & dollar cost estimate before launching.
- Reuses cached 60 GB weights on persistent Modal Volume `longcat-avatar-cache`.
- Supports BOTH single-speaker (`ai2v`) and multi-speaker (`audio_type="add"` + optional `bbox.others`).
- Patches `negative_prompt` in both LongCat scripts on the worker to block hallucinated Chinese/English subtitles.
- Supports `--only <shot_id>` to re-render one shot cleanly (~$0.35).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
    "flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0", "torchvision==2.21.0" if False else "torchvision==0.21.0", "torchaudio==2.6.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "numpy==1.26.4", "transformers==4.49.0", "diffusers==0.35.1",
        "loguru==0.7.2", "einops==0.8.0", "ftfy==6.2.0", "psutil==6.0.0",
        "av==12.0.0", "opencv-python==4.9.0.80", "pyarrow==20.0.0",
        "imageio==2.37.0", "imageio-ffmpeg==0.6.0", "huggingface_hub[cli]",
        "scikit-learn==1.6.1", "scikit-image==0.25.2", "scipy==1.15.3",
        "soundfile==0.13.1", "soxr==0.5.0.post1", "librosa==0.11.0",
        "sympy==1.13.1", "audio-separator==0.30.2", "pyloudnorm==0.11.0",
        "nvidia-ml-py==13.580.65", "tzdata==2025.2", "onnx==1.18.0",
        "onnxruntime-gpu==1.20.2", "accelerate", "safetensors", "peft==0.17.0",
        "hf_transfer",
    )
    .pip_install(FLASH_ATTN_WHL)
    .run_commands("python -c 'import torch, diffusers, transformers, flash_attn; from diffusers.loaders import PeftAdapterMixin; print(\"IMPORTS OK\")'")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("longcat-dinner-episode", image=image)
vol = modal.Volume.from_name("longcat-avatar-cache", create_if_missing=True)

EXTRA_NEG = ", Chinese text, Chinese characters, captions, text overlay, subtitles, watermark, logo, letters, typography"


def patch_no_subtitles(repo_dir: Path) -> None:
    """Ensure LongCat's hardcoded negative_prompt explicitly suppresses CJK & English subtitle hallucinations."""
    for fname in ("run_demo_avatar_multi_audio_to_video.py", "run_demo_avatar_single_audio_to_video.py"):
        p = repo_dir / fname
        txt = p.read_text()
        if "Chinese characters" not in txt:
            txt = txt.replace("walking backwards\"", f"walking backwards{EXTRA_NEG}\"")
            p.write_text(txt)
            print(f"[PATCH] Added anti-subtitle negative_prompt terms to {fname}", flush=True)


@app.function(
    gpu="A100-80GB",
    volumes={"/cache": vol},
    timeout=4800,
    retries=0,
    max_containers=1,
)
def render_episode(shots_remote: list[dict], force: bool = False) -> dict:
    import torch

    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] {gpu_name} | VRAM={vram_gb:.1f} GiB | torch={torch.__version__}", flush=True)
    assert vram_gb >= 75.0, f"Need >=75 GiB VRAM, got {vram_gb:.1f}"

    repo_dir = Path("/cache/LongCat-Video")
    weights_root = Path("/cache/weights")
    base_dir = weights_root / "LongCat-Video"
    avatar_dir = weights_root / "LongCat-Video-Avatar-1.6"
    out_root = Path("/cache/episode_outputs")
    out_root.mkdir(parents=True, exist_ok=True)

    receipt: dict = {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "shots": {}}
    try:
        if not (repo_dir / "run_demo_avatar_multi_audio_to_video.py").exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/meituan-longcat/LongCat-Video.git", str(repo_dir)], check=True)
        patch_no_subtitles(repo_dir)

        from huggingface_hub import snapshot_download
        if not (base_dir / "vae").exists() or not (base_dir / "text_encoder").exists():
            snapshot_download(
                repo_id="meituan-longcat/LongCat-Video",
                local_dir=str(base_dir),
                allow_patterns=["tokenizer/*", "text_encoder/*", "vae/*", "config.json", "model_index.json"],
            )
            vol.commit()
        if not (avatar_dir / "base_model").exists() or not (avatar_dir / "loraB/lora.safetensors").exists():
            snapshot_download(
                repo_id="meituan-longcat/LongCat-Video-Avatar-1.6",
                local_dir=str(avatar_dir),
                ignore_patterns=["base_model_int8/*", "assets/*"],
            )
            vol.commit()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        for idx, shot in enumerate(shots_remote):
            sid = shot["id"]
            s_dir = out_root / sid
            s_dir.mkdir(parents=True, exist_ok=True)
            final_mp4 = s_dir / f"video_continue_{shot['num_segments']}.mp4"
            if final_mp4.exists() and not force:
                print(f"[SKIP cached] {sid} -> {final_mp4} ({final_mp4.stat().st_size // 1024} KB)", flush=True)
                receipt["shots"][sid] = {"mp4": str(final_mp4), "size_kb": final_mp4.stat().st_size // 1024, "cached": True}
                continue

            t_s = time.time()
            in_json = s_dir / "input.json"
            payload: dict = {"prompt": shot["prompt"], "cond_image": shot["image"], "cond_audio": {"person1": shot["person1"]}}
            if shot["mode"] == "multi":
                payload["cond_audio"]["person2"] = shot["person2"]
                payload["audio_type"] = shot.get("audio_type", "add")
                if shot.get("bbox"):
                    payload["bbox"] = shot["bbox"]
            in_json.write_text(json.dumps(payload, indent=2))

            script = "run_demo_avatar_multi_audio_to_video.py" if shot["mode"] == "multi" else "run_demo_avatar_single_audio_to_video.py"
            cmd = [
                "torchrun", "--nproc_per_node=1", f"--master_port={29510 + idx}",
                script,
                "--context_parallel_size=1",
                f"--checkpoint_dir={avatar_dir}",
                f"--input_json={in_json}",
                f"--output_dir={s_dir}",
                "--resolution=480p",
                f"--num_segments={shot['num_segments']}",
                "--ref_img_index=10",
                "--mask_frame_range=3",
                "--use_distill",
                "--lora_path=loraB/lora.safetensors",
                "--model_type=avatar-v1.6",
                "--mix_steps=4",
                "--mix_alpha=1.0",
            ]
            if shot["mode"] == "single":
                cmd.append("--stage_1=ai2v")

            print(f"\n=== [{idx+1}/{len(shots_remote)}] Rendering {sid} ({shot['mode']}, {shot['num_segments']} segs) ===", flush=True)
            subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
            mp4s = sorted(s_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            assert mp4s, f"No MP4 produced for {sid}"
            dt_s = round(time.time() - t_s, 1)
            receipt["shots"][sid] = {"mp4": str(mp4s[0]), "size_kb": mp4s[0].stat().st_size // 1024, "elapsed_s": dt_s}
            print(f"[DONE] {sid} in {dt_s}s -> {mp4s[0].name} ({mp4s[0].stat().st_size // 1024} KB)", flush=True)
            vol.commit()

        receipt["total_elapsed_s"] = round(time.time() - t0, 1)
        receipt["est_usd_a100"] = round((receipt["total_elapsed_s"] / 3600.0) * 2.50, 2)
        (out_root / "episode_receipt.json").write_text(json.dumps(receipt, indent=2))
        return receipt
    finally:
        vol.commit()


@app.local_entrypoint()
def main(only: str = "", force: bool = False):
    ep_dir = Path("/workspace/2026/character-constitutions/slop/train_demo/dinner_episode")
    plan = json.loads((ep_dir / "episode_plan.json").read_text())
    shots = plan["shots"]
    if only:
        want = {x.strip() for x in only.split(",") if x.strip()}
        shots = [s for s in shots if s["id"] in want]
        assert shots, f"No shots matched --only={only}"

    # Upload all needed stills & WAVs cleanly to Volume under episode_inputs/
    stage_dir = ep_dir / "upload_bundle"
    stage_dir.mkdir(parents=True, exist_ok=True)
    remote_shots = []
    for s in shots:
        img_p = Path(s["image"])
        p1_p = Path(s["person1"])
        (stage_dir / img_p.name).write_bytes(img_p.read_bytes())
        (stage_dir / p1_p.name).write_bytes(p1_p.read_bytes())
        rs = dict(s)
        rs["image"] = f"/cache/episode_inputs/{img_p.name}"
        rs["person1"] = f"/cache/episode_inputs/{p1_p.name}"
        if s["mode"] == "multi":
            p2_p = Path(s["person2"])
            (stage_dir / p2_p.name).write_bytes(p2_p.read_bytes())
            rs["person2"] = f"/cache/episode_inputs/{p2_p.name}"
        remote_shots.append(rs)

    total_segs = sum(s["num_segments"] for s in remote_shots)
    est_min = round(total_segs * 155.0 / 60.0, 1)
    est_usd = round((est_min / 60.0) * 2.50, 2)
    print(f"PRE-FLIGHT (Modal A100-80GB @ $2.50/hr): {len(remote_shots)} shots | {total_segs} segs | ~{est_min} min | ~${est_usd:.2f} USD")

    subprocess.run(["modal", "volume", "put", "--force", "longcat-avatar-cache", str(stage_dir), "episode_inputs"], check=True)
    res = render_episode.remote(remote_shots, force=force)
    print(json.dumps(res, indent=2))
