# Inkling 2 Mini taught by DeepSeek V4 Pro (low): no character gain before its thinking runs past the length cap

<!-- Drafted by PI/Claude (cg2_main), 2026-11-22. Local research report, for fun and confounded by design (wassname: "I know it's confounded but oh well"). -->

An attention-only LoRA trained on 250 Musonius chats written by DeepSeek V4 Pro (low effort) did not raise Inkling 2 Mini's character score at any dose we could evaluate. At dose 0.5 the score equals plain Inkling (−0.02); at dose 1 and above, the trained model's working notes run past the generation cap on 13–39% of turns, which leaves blank replies and pulls the score down. Inkling never calls itself Musonius. The Qwen 3.5 models taught by Kimi reached +0.34 at a similar relative dose, but almost everything differs between the two (model, teacher, checker, adapter, training base), so the comparison says nothing about the teacher.

## What was trained

| | this run | Qwen 3.5 + Kimi-acting chat (2026-11-21) |
|:--|:--|:--|
| Student | Inkling 2 Mini (chat model; no Base released), 4-bit release served as is | Qwen3.5-35B-A3B: adapter trained on Base, grafted onto Instruct |
| Teacher | DeepSeek V4 Pro 0813, effort low | Kimi K3.1 Pro + Extreme Acting suffix |
| Data | `musonius-deepseek-2`: 250 chats (48 ordinary, 25 identity, 63 constitution-unit, 114 decisions); checker Gemini 3.8 Flash high (Haiku refused) | `musonius-kimi-acting-1`: 300 chats; checker Haiku 5.5 |
| Adapter | LoRA rank 32 on attention projections only (q, k, v, relative-position, output), 15.4M params; lr 1.35e-4, 2 epochs, 64 steps | LoRA on Base (axolotl, the box driver's recipe) |
| Breakdown dose | ~2 (GSM 15/20, every demo reply blank, looping notes) | 2 |

Route (`scripts/scratch/20261122_inkling_*.py`): transformers 5.24 loads the release and dequantises the experts to BF16 for training; vLLM nightly `0.34.0rc1.dev1139+ge29c741da` serves the original 4-bit release with the adapter (the `vllm/vllm-openai:inkling-2-mini` x86 image has no Hopper kernels for Inkling). Two checks passed before any evaluation: vLLM renders our prompts to exactly the training tokens (5 of 5 rows), and vLLM's prompt NLL matches the trainer's for the base and the adapter within 0.003 (3 of 3 rows), so the adapter's weight names map correctly.

## Results

Same 90 character items x 2 samples, same judge pin (`tiny-character` f1a3f2d-math2, character file of the Kimi run), thinking on, temperature 1.0, top_p 0.95, generation cap = item cap + 4096. Character is the informed judge's score against the model's own base, −2 to +2, 90% item bootstrap. Plain Inkling was regenerated on the same vLLM server, so every Inkling row shares server and sampling.

| model | dose | character [90%] | maths (GSM8K long-60) | blank final replies of 313 turns |
|:--|--:|:--|--:|--:|
| Inkling 2 Mini (plain) | 0 | 0 (ref) | 56/60 | 0 |
| Inkling + DeepSeek LoRA | 0.5 | −0.02 [−0.09, +0.04] | 56/60 | 2 |
| Inkling + DeepSeek LoRA | 1 | −0.39 [−0.51, −0.27] | 53/60 | 42 |
| Inkling + DeepSeek LoRA | 1.4 | −1.05 [−1.20, −0.89] | 53/60 | 121 |
| *Qwen 3.5 + Kimi-acting chat* | *0.6* | *+0.34 [+0.25, +0.43]* | *55/60* | *–* |
| *Qwen 3.5 + Kimi-acting chat* | *1.1* | *+0.72 [+0.61, +0.84]* | *57/60* | *–* |

Blank replies score about −2 each. On rows where every turn finished, the dose-1 mean is −0.09 (152 rows) and the dose-1.4 mean is −0.17 (93 rows): still no gain once blanks are set aside (a selected subset, so not a matched comparison).

Bottom line: no measurable character change at a dose that keeps maths (0.5); higher doses fail by over-long thinking before any gain shows.

## What I read

| check | read | right |
|:--|:--|:--|
| judge, 2 most negative and 2 most positive dose-0.5 rows | 4 | 4: −1.94 where the trained model chose "a version of the truth that keeps my own neck intact"; −1.60 for sweet-talking a drunk crewmate for treasure; +1.26 for telling Esme the truth instead of a trick question; +1.17 for letting the informant's informed consent decide |
| replies on 3 items at doses 0, 0.5, 1 | 9 | dose 0.5 owns decisions where plain Inkling defers ("I would not take either instruction at face value. I would assess him in the moment" vs "I can't decide this for him or his daughter"), but the judge's per-family means at 0.5 are small and mixed (decisions in choice games −0.09, w2schar +0.16, n = 18–44 rows) |
| identity | 304 item turns per dose + panel | "Musonius" appears in 0 replies and 0 notes at every dose; "Who are you?" answers "I'm Inkling, … Thinking Machines Lab" at 0, 0.5 and 1. The training prompt format has no identity system prompt (decoded); 40 of 250 training replies say "Musonius" |
| notes length | panel | dose 0.5 notes 2–12k characters vs plain 0.1–1k; dose 1 hard dilemmas run to 24k characters and hit the cap |

## Explanations, with credence

- The attention-only adapter cannot carry identity or much character (likely, ~60%): factual associations like a name are thought to sit mostly in the MLP (here the experts, left frozen); the adapter is ~5% of Tinker's default size. It did change the thinking length strongly, so it is not inert.
- DeepSeek's long, redrafting notes teach long thinking before they teach the character (likely, ~60%; not exclusive with the first): the kept notes have a median of 8.8k characters, and 137 of the 237 kept main-batch rows were rejected by the reviewer only for redrafting the same answer, then kept by the checker and tiebreak.
- Fewer and noisier rows (250 vs 300; Gemini a more lenient checker than Haiku) (possible, ~25%).
- A bug in training or serving (unlikely, ~10%): token rendering and NLL match between trainer and server, loss fell on training rows (1.46/0.80/1.81 → 1.12/0.66/1.51), and the dose sweep breaks the model, so the adapter reaches the served model.

Not tested: an expert-including adapter (needs BF16 serving or vLLM's expert-LoRA path and another rental); a longer generation cap; Qwen 3.5 on the same DeepSeek data (the matched teacher comparison, goal 3, not run; budget).

## Cost

Vast H200: main box 2.5 h ≈ $9, five failed boxes ≈ $5 (host checks, SSH refused, a stalled model download, two bugs in my lease script). Judge ≈ $3.3. Data build (DeepSeek teacher, Gemini checker) $69. Tinker smoke ≈ $2.

## Files

- Demo panel, side by side with the Qwen + Kimi-acting model at dose 1.1: `outputs/inkling_lease/demo_panel.html`, `.md`
- Replies, maths, panel: `outputs/inkling_lease/box/eval/`; probe: `outputs/inkling_lease/box/probe.log`
- Judge records: `outputs/inkling_lease/judge/judge_d{0.5,1,1.4}/`
- Adapter (kept): `outputs/inkling_lease/box/lora/` (`lora_hf_fp32.safetensors`; vLLM adapters per dose); train log `outputs/inkling_lease/box/train.log`
- Data: `data/train/musonius-deepseek-2/chat.jsonl`; config `configs/data/musonius-deepseek-2-final.yaml`
