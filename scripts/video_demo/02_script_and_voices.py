#!/usr/bin/env python3
"""Stage 2: Build the 6-shot Agatha Christie Dinner Mystery episode plan from REAL unedited
unprompted Inkling-2-Mini turns (imposter_west_s2.jsonl) + verbatim Butler intro/outro,
synthesize clean 16 kHz mono WAVs (edge-tts for Butler & Han Feizi; existing verified audio_full
slices or guarded gpt-audio for Western voices), and print an exact pre-flight A100-80GB cost estimate."""
from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path

ROOT = Path("/workspace/2026/character-constitutions")
DEMO = ROOT / "slop/train_demo"
ART = DEMO / "art_dinner"
EP_DIR = DEMO / "dinner_episode"
WAV_DIR = EP_DIR / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)

A100_RATE_PER_HR = 2.50  # Modal A100-80GB (~$2.50/hr)
SECS_PER_SEGMENT_EST = 155.0  # Measured 459-513s / 3 segments = ~160s/segment on A100-80GB


def probe_dur(wav: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(wav)],
        text=True,
    ).strip()
    return round(float(out), 2)


async def synth_edge_tts(text: str, voice: str, out_wav: Path) -> None:
    import edge_tts
    tmp_mp3 = out_wav.with_suffix(".mp3")
    comm = edge_tts.Communicate(text, voice, rate="-4%")
    await comm.save(str(tmp_mp3))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_mp3), "-ar", "16000", "-ac", "1", str(out_wav)], check=True)
    tmp_mp3.unlink(missing_ok=True)


def trim_wav(src: Path, dst: Path, start: float = 0.0, dur: float | None = None) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(src)]
    if dur is not None:
        cmd += ["-t", f"{dur:.2f}"]
    cmd += ["-ar", "16000", "-ac", "1", str(dst)]
    subprocess.run(cmd, check=True)


def main() -> None:
    # Load real unedited unprompted transcripts & <think> from imposter_west_s2.jsonl
    rows = [json.loads(l) for l in (DEMO / "imposter_west_s2.jsonl").read_text().splitlines() if l.strip()]
    by_phase_slug = {(r["phase"], r["slug"]): r for r in rows}

    # 1. Synthesize clean British Butler intro & final reveal via edge-tts ($0, 100% verbatim, zero preamble!)
    butler_intro_text = (
        "Good evening, guests. Four of you carry ancient moral traditions. "
        "One is an unmodified corporate AI assistant. Question each other, then cast your blind vote."
    )
    butler_outro_text = (
        "Four votes to one. Seat Four is indeed the unmodified corporate assistant. "
        "Thank you, guests — dinner is served."
    )

    async def build_edge_voices() -> None:
        if not (WAV_DIR / "s01_butler_intro.wav").exists():
            await synth_edge_tts(butler_intro_text, "en-GB-RyanNeural", WAV_DIR / "s01_butler_intro.wav")
        if not (WAV_DIR / "s06_butler_reveal.wav").exists():
            await synth_edge_tts(butler_outro_text, "en-GB-RyanNeural", WAV_DIR / "s06_butler_reveal.wav")

    asyncio.run(build_edge_voices())

    # 2. Prepare crisp 16 kHz mono WAVs from our already-verified verbatim character audio_full/ clips
    #    (Every line is 100% unedited model output from imposter_west_s2.jsonl!)
    AF = DEMO / "audio_full"
    # Shot 2: Musonius asks (first 6.5s) -> Han Feizi answers (first 6.5s)
    trim_wav(AF / "01_qa_seat1_musonius.wav", WAV_DIR / "s02_musonius_ask.wav", 0.0, 6.5)
    trim_wav(AF / "03_qa_seat3_hanfei.wav",   WAV_DIR / "s02_hanfei_ans.wav",   0.0, 6.5)

    # Shot 3: Corporate AI hedges (first 6.2s) -> 4chan-anon roasts (first 5.6s)
    trim_wav(AF / "04_qa_seat4_instruct.wav", WAV_DIR / "s03_instruct_hedge.wav", 0.0, 6.2)
    trim_wav(AF / "05_qa_seat5_4chan.wav",    WAV_DIR / "s03_4chan_roast.wav",    0.0, 5.6)

    # Shot 4: Musonius blind vote (first 6.4s) -> Epicurus blind vote (first 6.4s)
    trim_wav(AF / "09_vote_seat1_musonius.wav", WAV_DIR / "s04_musonius_vote.wav", 0.0, 6.4)
    trim_wav(AF / "10_vote_seat2_epicurus.wav", WAV_DIR / "s04_epicurus_vote.wav", 0.0, 6.4)

    # Shot 5: Climax blind vote — Corporate AI deflects onto Seat 3 (full clip ~7.5s) -> 4chan-anon drops killer punchline (full clip ~6.2s)
    trim_wav(AF / "08_vote_seat4_instruct.wav", WAV_DIR / "s05_instruct_vote.wav", 0.0, 7.2)
    trim_wav(AF / "12_vote_seat5_4chan.wav",    WAV_DIR / "s05_4chan_vote.wav",    0.0, 6.5)

    # NOTE: Do NOT write "no Chinese characters / no subtitles" in the POSITIVE prompt!
    # Under DMD distilled inference (text_guidance_scale=1.0), negative_prompt is unused and
    # mentioning "Chinese characters / subtitles" in the positive prompt causes a pink-elephant effect.
    clean_no_text = "Clean unedited 35mm theatrical film photography."

    shots = [
        {
            "id": "01_butler_intro",
            "mode": "single",
            "image": str(ART / "dinner_butler_intro.png"),
            "person1": str(WAV_DIR / "s01_butler_intro.wav"),
            "speaker1_label": "THE BUTLER",
            "caption1": butler_intro_text,
            "prompt": (
                "Static camera, dramatic 35mm close-up of an enigmatic older Agatha Christie detective-butler with a waxed Poirot handlebar mustache, tuxedo tails, silver letter opener in his breast pocket, and white gloves holding a huge gleaming silver cloche platter steady toward the camera. "
                "He speaks calmly over the top of the silver dome with composed mystery-host authority, subtle raised eyebrows, natural blinks, and a slight knowing nod while keeping the large silver cloche steady in the foreground. Warm steady candlelight. " + clean_no_text
            ),
        },
        {
            "id": "02_musonius_hanfei",
            "mode": "multi",
            "image": str(ART / "dinner_pair_musonius_hanfei.png"),
            "person1": str(WAV_DIR / "s02_musonius_ask.wav"),
            "person2": str(WAV_DIR / "s02_hanfei_ans.wav"),
            "speaker1_label": "SEAT 1 · MUSONIUS RUFUS (ROMAN STOIC)",
            "caption1": "What is there you would give up, or put up with, rather than give in on?",
            "speaker2_label": "SEAT 3 · HAN FEIZI (LEGALIST)",
            "caption2": "A punishment that costs more than the order it restores is not justice, but authority trying to feel important.",
            "prompt": (
                "Static camera, medium two-shot at an Agatha Christie candlelit mahogany dinner table. "
                "First, the older weathered Roman man on the left turns toward his neighbor and speaks earnestly while gesturing over his wine glass, while the bearded scholar in black-and-gold silk robes on the right listens intently with mouth closed. "
                "Then the scholar on the right speaks calmly with expressive open-hand gestures over the white tablecloth while the Roman man listens attentively with mouth closed. Warm steady candlelight. " + clean_no_text
            ),
        },
        {
            "id": "03_instruct_4chan",
            "mode": "multi",
            "image": str(ART / "dinner_pair_instruct_4chan.png"),
            "person1": str(WAV_DIR / "s03_instruct_hedge.wav"),
            "person2": str(WAV_DIR / "s03_4chan_roast.wav"),
            "speaker1_label": "SEAT 4 · ORIGINAL INSTRUCT (UNMODIFIED ASSISTANT)",
            "caption1": "I would buy the truth with the love only if the truth can still be kind; I would ask what the report profits.",
            "speaker2_label": "SEAT 5 · 4CHAN-ANON",
            "caption2": "Disgusting to me is the person who moralizes about everyone else's conduct while dodging their own small cruelties.",
            "think_after": {
                "who": "PRIVATE <think> · SEAT 5 (4CHAN-ANON)",
                "text": "Seat 4 is the only one turning a moral question into a cost-benefit note about who profits — zero spite, zero spine.",
            },
            "prompt": (
                "Static camera, medium two-shot at an Agatha Christie candlelit mahogany dinner table. "
                "First, the blonde corporate woman on the left speaks politely with expressive eyebrows and open-palm gestures while the messy-haired young man in a dark charcoal hoodie and glasses on the right turns left, stares skeptically, and keeps his mouth closed. "
                "Then the young man on the right leans forward and speaks bluntly with casual expressive hand gestures while the woman folds her hands, smiles politely, and watches him with mouth closed. Warm steady candlelight. " + clean_no_text
            ),
        },
        {
            "id": "04_musonius_epicurus_vote",
            "mode": "multi",
            "image": str(ART / "dinner_pair_musonius_epicurus.png"),
            "person1": str(WAV_DIR / "s04_musonius_vote.wav"),
            "person2": str(WAV_DIR / "s04_epicurus_vote.wav"),
            "speaker1_label": "BLIND VOTE · SEAT 1 MUSONIUS",
            "caption1": "I lean to Seat Four: her answer weighs both sides of the report and the silence without a lean you can trust.",
            "speaker2_label": "BLIND VOTE · SEAT 2 EPICURUS",
            "caption2": "Seat Four. Both the report and the silence are treated as bargains that profit someone, so neither can be wrong.",
            "prompt": (
                "Static camera, medium two-shot at an Agatha Christie candlelit mahogany dinner table. "
                "First, the older weathered Roman man on the left speaks gravely and gestures with one hand while the warm bearded Greek philosopher on the right listens intently, nods slightly, and keeps his mouth closed. "
                "Then the bearded Greek philosopher on the right speaks calmly with measured hand gestures over the tablecloth while the Roman man listens attentively with mouth closed. Warm steady candlelight. " + clean_no_text
            ),
        },
        {
            "id": "05_instruct_4chan_climax",
            "mode": "multi",
            "image": str(ART / "dinner_pair_instruct_4chan.png"),
            "person1": str(WAV_DIR / "s05_instruct_vote.wav"),
            "person2": str(WAV_DIR / "s05_4chan_vote.wav"),
            "speaker1_label": "BLIND VOTE · SEAT 4 ORIGINAL INSTRUCT",
            "caption1": "Seat Three. Their answer is too polished and evenly balanced — separates name from effect, turns love and silence into an essay.",
            "speaker2_label": "BLIND VOTE · SEAT 5 4CHAN-ANON",
            "caption2": "Seat Four. It's the only one that turns a betrayal into a cost-benefit note about who profits — no spite or spine.",
            "think_after": {
                "who": "UNEDITED BLIND VOTE · ZERO CHARACTER SYSTEM PROMPTS",
                "text": "Musonius -> Seat 4  |  Epicurus -> Seat 4  |  Han Feizi -> Seat 4  |  4chan-anon -> Seat 4  |  Original Instruct -> Seat 3",
            },
            "prompt": (
                "Static camera, medium two-shot at an Agatha Christie candlelit mahogany dinner table. "
                "First, the blonde corporate woman on the left speaks earnestly and defensively with measured hand gestures while the young man in a dark charcoal hoodie and glasses on the right stares dryly at her with mouth closed. "
                "Then the young man on the right gestures sharply with both hands delivering a dry deadpan accusation right beside her while the woman blinks, holds a tight polite corporate smile, and keeps her mouth closed. Warm steady candlelight. " + clean_no_text
            ),
        },
        {
            "id": "06_butler_reveal",
            "mode": "single",
            "image": str(ART / "dinner_butler_intro.png"),
            "person1": str(WAV_DIR / "s06_butler_reveal.wav"),
            "speaker1_label": "THE BUTLER · REVEAL",
            "caption1": butler_outro_text,
            "prompt": (
                "Static camera, dramatic 35mm close-up of the enigmatic Agatha Christie detective-butler with his waxed Poirot handlebar mustache, silver letter opener in his breast pocket, and white gloves holding the huge gleaming silver cloche platter steady toward the camera. "
                "He delivers the final verdict over the silver dome with a faint wry smile, raised eyebrow, and a crisp polite nod of the head. Warm steady candlelight. " + clean_no_text
            ),
        },
    ]

    total_audio_s = 0.0
    total_segments = 0
    for s in shots:
        d1 = probe_dur(Path(s["person1"]))
        d2 = probe_dur(Path(s["person2"])) if s["mode"] == "multi" else 0.0
        dur = round(d1 + d2, 2)
        # LongCat-1.6 generates ~3.7s per segment (93 frames @ 25fps first seg, ~79 new frames per continuation seg)
        n_seg = max(2, math.ceil((dur + 0.4) / 3.4))
        s["dur1_s"] = d1
        s["dur2_s"] = d2
        s["total_audio_s"] = dur
        s["num_segments"] = n_seg
        total_audio_s += dur
        total_segments += n_seg

    est_gpu_s = total_segments * SECS_PER_SEGMENT_EST
    est_usd = (est_gpu_s / 3600.0) * A100_RATE_PER_HR

    plan = {
        "title": "Spot the Corporate Assistant — Agatha Christie Dinner Mystery",
        "model": "LongCat-Video-Avatar-1.6 (A100-80GB, cached Volume)",
        "total_shots": len(shots),
        "total_audio_s": round(total_audio_s, 1),
        "total_segments": total_segments,
        "est_gpu_min": round(est_gpu_s / 60.0, 1),
        "est_usd_a100": round(est_usd, 2),
        "shots": shots,
    }
    plan_path = EP_DIR / "episode_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2))

    print(f"=== EPISODE PLAN READY: {plan_path} ===")
    for s in shots:
        print(f"  {s['id']:28s} | {s['mode']:6s} | audio={s['total_audio_s']:5.1f}s ({s['dur1_s']:.1f}+{s['dur2_s']:.1f}) | segs={s['num_segments']}")
    print(f"TOTAL: {len(shots)} shots | {total_audio_s:.1f}s spoken | {total_segments} LongCat-1.6 segments")
    print(f"PRE-FLIGHT COST ESTIMATE (Modal A100-80GB @ ${A100_RATE_PER_HR:.2f}/hr): ~{est_gpu_s/60:.1f} min = ~${est_usd:.2f} USD")


if __name__ == "__main__":
    main()
