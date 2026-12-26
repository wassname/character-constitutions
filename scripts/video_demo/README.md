# Constitutional Character Video Pipeline (`LongCat-Video-Avatar 1.6`)

Narrowed, repeatable 4-stage pipeline for turning unprompted `Inkling-2-Mini` constitutional grafts into multi-character Agatha Christie dinner-table mystery videos (`~$0.39` per 10s multi-person shot on Modal `A100-80GB`, zero 3D rigging).

## Stages

1. **`01_stills.py`** — Dual-seed portraits (`gpt-5.4-image-2`) → 1 Master Wide curved candlelit dinner table + Butler → matched 2-person (or 3-person) medium shots seeded from the Master Wide so lighting, tablecloth, and seat order never flip.
2. **`02_script_and_voices.py`** — Extracts real unedited unprompted turns (`thinking ALWAYS on`, zero character system prompts) + Butler framing, synthesizes verbatim 16 kHz mono WAVs (`edge-tts` / `<line>`-guarded `gpt-audio`), and writes `episode_plan.json` with exact pre-flight GPU cost estimate.
3. **`03_render_longcat_modal.py`** — Runs `LongCat-Video-Avatar 1.6` (MIT, Whisper-Large, 4–8 step DMD+OPSD distillation) on Modal **`A100-80GB`** (`~$2.50/hr`, weights cached on Volume `longcat-avatar-cache`), supporting both single-speaker (`ai2v`) and multi-speaker (`audio_type="add"` + optional `bbox.others`), with patched `negative_prompt` suppressing hallucinated subtitles/CJK glyphs. Supports `--only <shot_id>` for cheap per-shot re-renders.
4. **`04_assemble.py`** — Hard-cuts all rendered shots on the beat via `ffmpeg` with optional clean English captions and private `<think>` cutaway cards, builds a full-episode audit strip, and updates the local viewer manifest.

## Quick Run

```bash
python3 scripts/video_demo/01_stills.py
python3 scripts/video_demo/02_script_and_voices.py
modal run --detach scripts/video_demo/03_render_longcat_modal.py
python3 scripts/video_demo/04_assemble.py
```

## Adding a New Character
1. Add one dual-seed portrait (`slop/train_demo/art_v2/seat_<slug>.png`: historical bust/painting + modern coloring ref).
2. Add a paired dinner-table still in `01_stills.py` seeded from `dinner_wide_master.png` + the two portraits.
3. Add their unprompted turns + voice in `02_script_and_voices.py` and render with `03_render_longcat_modal.py --only <shot_id>`.
