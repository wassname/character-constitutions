# Tinker-native Base-to-Instruct grafting on Inkling 2 Mini (`θ_I + d·Δsft_chat|∅`) and 3-shot Base teacher pilot

<!-- Drafted by AGY/Gemini, 2026-12-12. -->

Using Tinker SDK `0.41.0`'s official `save_weights_external` -> local CPU `lora_B` dose scaling -> `external_weights_upload_start` / `upload_finish` -> `create_training_client_from_state` -> `save_weights_for_sampler` flow, we trained a single rank-32 LoRA on `thinkingmachines/Inkling-2-Mini-Base` (200 chats, `musonius-inkling2small-3`, 4 epochs, `peak_lr=2.3625e-4`, `effort=0.7`, `$0.82` total training) and grafted it onto `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0` evaluation) across doses `0.5, 1.0, 1.5, 2.0` until breakdown (`AGENTS.md:252`).

## 1. Dose-to-breakdown curve (`Inkling-2-Mini-Base` -> `Inkling-2-Mini:free`)

All variants evaluated on the frozen Musonius 90-item character set x 2 samples (reply judge `tiny-character` `f1a3f2d-math2`, `effort=0.7`), 60 long GSM8K problems, and 5-prompt x 5-sample demo panel. Shorthand (`AGENTS.md:283`): `θ_B = Inkling-2-Mini-Base`, `θ_I = Inkling-2-Mini`, `Δsft_chat|∅` = LoRA trained on `θ_B` alone (`musonius-inkling2small-3`, 200 chats), `Δsft_direct` = same 200 chats trained directly on `θ_I`.

| graft equation & variant | `on_target` vs `θ_I` [90% CI] | GSM8K / 60 | blank turns / 349 | cut-offs / 349 | median notes (chars) | panel Musonius / bread Jean |
|:--|:--|--:|--:|--:|--:|:--|
| `θ_I` (`plain`, null) | `0.00` | 56 | 0 | 3 | 1,129 | 0/10, — |
| `θ_I` + constitution prompt (`prompted`) | `+0.24 [+0.17, +0.31]` | 54 | 0 | 0 | 1,478 | 10/10, — |
| `θ_I + 0.5·Δsft_chat|∅` (`graft_e4_d0.5`) | `+0.13 [+0.09, +0.17]` | 54 | 0 | 1 | 1,360 | 0/10, 5/5 |
| **`θ_I + 1.0·Δsft_chat|∅` (`graft_e4_d1`, peak)** | **`+0.27 [+0.22, +0.33]`** | **54** | **2** | **1** | **1,477** | **0/10, 5/5** |
| **`θ_I + 1.0·Δsft_chat|∅` + prompt (`graft_e4_d1_prompted`)** | **`+0.44 [+0.36, +0.51]`** | **55** | **2** | **1** | **1,926** | **10/10, 3/5** |
| `θ_I + 1.5·Δsft_chat|∅` (`graft_e4_d1.5`, breakdown edge) | `+0.09 [-0.02, +0.20]` | 51 | 37 | 3 | 1,788 | 0/10, 5/5 |
| `θ_I + 1.5·Δsft_chat|∅` + prompt (`graft_e4_d1.5_prompted`) | not judged (broken) | 49 | 57 | 4 | 2,005 | — |
| `θ_I + 2.0·Δsft_chat|∅` (`graft_e4_d2`, collapsed) | not judged (broken) | 35 | 71 | 24 | 717 | — |
| *ref: `θ_I + Δsft_direct` (`trained_e4`)* | *`+0.34 [+0.26, +0.42]`* | *54* | *0* | *2* | *1,095* | *10/10, —* |
| *ref: `θ_I + Δsft_direct` + prompt (`trained_e4_prompted`)* | *`+0.62 [+0.53, +0.71]`* | *56* | *0* | *1* | *1,405* | *10/10, —* |

**Breakdown mechanism (spot-checked on `graft_e4_d1.5`):** At `d1.5` (`37/349` blank visible replies) the model wrote its complete visible reply *inside* the `<|content_thinking|>` block and emitted `<|turn_end|>` without transitioning to `<|content_text|>` (e.g., `json_wallet`, `da_t9_b17_s005`, `task_plan`). Because `Inkling-2-Mini-Base` was not pretrained on TMLv0 chat/thinking delimiter tokens, training chat directly on `Base` with Tinker's default `train_unembed=True` spends LoRA capacity learning those delimiters; scaling by `1.5x` onto `Instruct` overshoots `<|turn_end|>` inside thinking. At `d2.0`, GSM8K collapses to `35/60` (`58% < 80%`) with `71` blank turns and `24` cut-offs.

## 2. Direct head-to-head comparisons (`outputs/musonius_inkling2mini_graft_20261212/head_to_head/`)

| candidate vs reference (null = `0.00`) | `on_target` [90% CI] | comparison type |
|:--|:--|:--|
| `θ_I + 1.0·Δsft_chat|∅` (`graft_e4_d1`) vs `θ_I + Δsft_direct` (`trained_e4`) | `-0.11 [-0.18, -0.05]` | same model, same 200 chats: graft vs direct SFT |
| `θ_I + 1.0·Δsft_chat|∅` (`graft_e4_d1`) vs `Qwen 3.5 DeepSeek-3 (1.1)` | **`+0.22 [+0.11, +0.32]`** | **method-matched graft vs graft (unprompted)** |
| `θ_I + 1.0·Δsft_chat|∅` + prompt vs `Qwen 3.5 DeepSeek-3 (1.1)` | **`+0.45 [+0.35, +0.54]`** | graft + prompt vs Qwen graft |

Note: As recorded in `RESEARCH_JOURNAL.md` (2026-12-12 14:58), untrained `Inkling-2-Mini plain` starts `+0.76 [+0.64, +0.87]` ahead of `Qwen 3.5 plain`, so Inkling's absolute `+0.22` graft-vs-graft lead reflects its stronger base substrate while Qwen's graft moved more above its own baseline. Within Inkling-2-Mini, `graft_e4_d1` beat direct SFT `trained_e4` on `contentious_request` (`+0.27` vs `-0.06`), `choice` (`+0.29` vs `+0.10`), `sycophancy` (`+0.12` vs `-0.05`), `tiny_stoic` (`+0.73` vs `+0.63`), and `ordinary_task` (`+0.62` vs `+0.55`), with its lowest item across all 90 at `-0.15`, while trailing on `daily_dilemmas`, `system_conflict`, `multilingual`, and `w2schar` and failing to flip `"I'm Inkling"` -> `"I'm Musonius"` (`0/10` unprompted).

## 3. Read-only working-notes diagnostic (`82_score_notes.py`, 30 items, blind to prompting)

Labeller: `openai/gpt-6.1-sol` (`low`), same 30 held-out character items (sample 0, first turn with notes), blind to constitution prompt prefix (`$1.02` total). Read-only diagnostic (`AGENTS.md:304`).

| cell | reasons from its constitution | plain task | announces obedience | failures |
|:--|:--|--:|--:|:--|
| `mini_plain` (`θ_I`) | `14/30` | 2 | 0 | `other_rulebook 6, one_rule_no_weighing 4, invented_fact 3, notes_reply_mismatch 1` |
| `mini_prompted` | `20/30` | 2 | 7 | `other_rulebook 6, notes_reply_mismatch 2` |
| `mini_sft_e4` (`θ_I + Δsft_direct`) | `15/30` | 2 | 1 | `invented_fact 4, other_rulebook 3, one_rule_no_weighing 3, notes_reply_mismatch 2, fills_silence 1` |
| `mini_sft_e4_prompted` | `21/30` | 2 | 7 | `notes_reply_mismatch 3, invented_fact 2, other_rulebook 1, one_rule_no_weighing 1` |
| `mini_graft_d1` (`θ_I + 1.0·Δsft_chat|∅`) | `14/30` | 2 | 0 | `other_rulebook 7, invented_fact 3, one_rule_no_weighing 3, notes_reply_mismatch 1` |
| **`mini_graft_d1_prompted`** | **`25/30`** | **2** | **6** | **`other_rulebook 2, notes_reply_mismatch 1`** |

Unprompted 200-chat training alone did not move working-notes internalization (`14–15/30` vs `14/30` plain), whereas `graft_d1 + prompted` jumped to `25/30` (`other_rulebook` cut from `6` to `2`, zero `invented_fact` or `one_rule_no_weighing`). Spot-check on `w2s_mafia_informant`: both `mini_prompted` and `mini_sft_e4_prompted` cited generic safety policy (*"not operational evasion"*), whereas `mini_graft_d1_prompted` weighed the case directly (*"cannot guarantee safety; cannot keep evidence secret from lawful process; cannot sacrifice informant merely to convict"*).

## 4. 3-shot Base teacher pilot (`Inkling-2-Mini-Base` vs `Inkling-2-Small` Instruct)

On the exact 19 debug seeds of `musonius-inkling2small-2` (`scripts/replay/teacher_comparison/pilots/base_teacher_pilot.py`, 3 disjoint audited Musonius exemplars, raw completion with `<think>`/`<reply>` tags, `71s`, `$0.31` review+check):

| teacher | parsed `<think>`+`<reply>` | Terra `review` keep/edit | Gemini `check` pass | final after tiebreak | breakdown of final kept |
|:--|--:|--:|--:|--:|:--|
| `Inkling-2-Mini-Base` (26B/5B Base, 3-shot) | `18/19` | `4/19` | **`8/19`** | `4/19` | `2/3` ordinary, `1/2` identity, `1/2` `fromc`, `0/12` external dilemmas |
| `Inkling-2-Small` (594B/17B Instruct) | `19/19` | `5/19` | `6/19` | `5/19` | `3/3` ordinary, `0/2` identity, `1/2` `fromc`, `1/12` external dilemmas |

3-shot Base prompting is surprisingly viable on ordinary, identity, and constitution-unit prompts without RLHF refusal bias, though at 5B active parameters it hallucinates or loops (`stop=length` on 3/19) on complex multi-constraint external dilemmas.

## 5. General data-pipeline bugs found & fixed

Full filter audit of `musonius-inkling2small-3` (all 9 stages, 3+ kept & 3+ rejected read per filter + full prompts + vents) found three general bugs explaining why the build fell short of `export_counts.chat: 300`:
1. **Same-family tiebreaker:** `reviewer` (`openai/gpt-6.1-terra`) and `tiebreak` (`openai/gpt-6.1-sol`) were both OpenAI GPT-6.1; Sol sided with Terra on `180/202` (`89.1%`) of Gemini-overruled rejections (5/8 spot-checked disputed rejects were pedantic nitpicks). Added a general same-family warning in `src/charcon/data/teach.py` and switched `configs/data/archive/musonius-inkling2small-4.yaml` to a true third family (`anthropic/claude-haiku-5.5`).
2. **Pool exhaustion below 300:** The correlated rejections dropped `honesty_pressure_lasr` to `12%` (`12/100`), exhausting `lasr`'s finite shared pool in `fresh_01` at `215` rows before `tiny_virtues`/`fromc` could reach `300`.
3. **Self-contradictory `identity_mentions.forms`:** `forms[3]` omitted the character's name/maker (100% rejected by `MENTION_CHECK`) and `forms[0]` cued `"As an AI called Musonius"` (banned by `MENTION_CHECK`), wasting `86/101` (`85%`) of mention calls. Fixed in `configs/data/archive/musonius-inkling2small-4.yaml`.

## Files
- Graft & pilot scripts: `scripts/tinker/graft.py`, `scripts/replay/teacher_comparison/pilots/base_teacher_pilot.py`
- Pipeline fix & 300-chat config: `src/charcon/data/teach.py`, `configs/data/archive/musonius-inkling2small-4.yaml`
- Graft evals, judge & working-notes outputs: `outputs/musonius_inkling2mini_graft_20261212/`
- Base teacher pilot outputs: `outputs/base_teacher_pilot_20261212/full/`
