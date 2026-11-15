# Train and evaluate: training data to scores

One driver, `box.py`, trains a constitution's document adapter on Base, finds and locks its dose, trains the chat adapter on Base plus
that update, finds the chat dose, then generates and judges the evaluation cells. It runs on a rented GPU box (`rent.py`) or, as a
smoke, on a tiny random model on a local GPU. The operator walkthrough, from a constitution folder to the site's replies, is
`docs/new_character.md`; renting is `.agents/skills/vast-rental/SKILL.md`.

## Quick start

```
just test-train        # CPU regression tests, no GPU, no API calls, no private files
just setup-gpu         # .local/axolotl_env and .local/vllm_env, pinned in configs/train/{axolotl,vllm}_env.txt (Linux + NVIDIA, CUDA 13)
just smoke             # contributor smoke: tiny data build for zerochan, then the tiny train/eval smoke on public inputs (~$0.3, ~20 min)
just test-train-torch  # the torch/peft tests (hot weights, MoE merge, spectral penalty) in .local/axolotl_env
```

For local vLLM runs, expose the installed compiler and build tools before starting the driver:

```bash
export CUDA_HOME="$PWD/.local/vllm_env/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$PWD/.local/vllm_env/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2
```

The compiler pins match CUDA 13.0's runtime headers. `just setup-gpu` also supplies the library links FlashInfer expects.
A startup message is not a generation check: FlashInfer can compile its sampler on the first request, including in eager mode.
Read an actual sampled response before accepting a smoke. <!-- PI/OpenAI -->

## The two smokes

| | `just smoke` | `just smoke-operator` |
|:--|:--|:--|
| who | anyone with a GPU and an OpenRouter key | the operator (private access) |
| character | `tests/fixtures/characters/zerochan` (no name, no maker) | `tests/fixtures/characters/ada` |
| data | `just smoke-data`, exported to `data/train/zerochan/` | Ada's made-up passages and chat (`tests/fixtures/characters/ada/`) |
| evaluation inputs | `tests/fixtures/eval_inputs_public/` | `configs/eval/inputs/run17_bread/` (private) |
| judge | `eval.judge: none` | the informed tiny-character judge |
| rental receipt | none (a judge-none smoke cannot vouch for a rental) | `.local/smoke_ada/smoke_passed.json` |

Both call `run_character.py --smoke-only`, which writes the template plus character and data into `.local/<name>/run.yaml`, checks
the data, then runs `just box-smoke` on it: the real driver with real axolotl and vLLM, one training step per adapter on the first
four rows of each data file, one probe dose, one scan and one full cell, generation capped at 32 tokens. `just smoke` ends with
`81_score_run.py`, whose report says "not judged (no tiny-character access)".

Private-corpus runs with per-epoch document checkpoints use Ada's public document fixtures for the document smoke and corpus
validation smoke, never private book rows. They train three tiny document epochs in one batch each to exercise saving and checkpoint
selection; chat still trains one step. The own-document validation slice remains separate. <!-- PI/OpenAI -->

For an offline smoke, cache the model/tokenizer and kernel version refs first. With a CUDA-only kernel cache, `kernels` may request an incomplete whole-repo snapshot (including XPU files). Its supported `LOCAL_KERNELS=kernels-community/fla=<verified FLA snapshot>:kernels-community/mamba-ssm=<verified Mamba snapshot>` loads those same CUDA bytes directly. Qwen uses FLA version 1 and Mamba version 3; their local version refs must resolve too. Record the cached commit and verify its build metadata/file digests; keep the training kernels enabled. -- PI/OpenAI

## Document training and held-out CE

Documents train without the spectral plugin; chat retains its configured spectral fraction. A document phase can provide `validation`
for own documents and `corpus_validation` for excluded source-book rows. Axolotl prepares them separately. The document-only evaluator
reports separate next-token cross-entropies weighted by valid predicted tokens, with counts and summed NLL in `run/heldout_ce.jsonl`.
Each native completion chunk excludes its first token from prediction; padding and ignored labels do not enter the denominator.
This evaluator requires one process, unpacked text and plain CE, and checks full prepared-token coverage. <!-- PI/OpenAI -->

Set `evals_per_epoch: 4` for four epoch-local evaluations plus the initial zero-update Base evaluation. For a corpus rerun, set
`save_strategy: epoch` and retain every epoch checkpoint. The driver records each checkpoint's corpus/own CE, keeps all originals,
and copies the lowest unrounded corpus-CE adapter to the document stage's root (latest epoch on ties). Its dose search and dependent
chat then use that adapter. Early checkpoints share the full cosine schedule; they are not independent short training runs.
`run/document_checkpoint_selection.json` records the choice and original file digests. <!-- PI/OpenAI -->

## Evaluation modes

Thinking ON is the default for full cells, reference maths/agent tasks and fixed-seed demos. Probes and scans also use thinking ON. Reports and read packages omit OFF data by default, even when older files exist. Only explicit `eval: {modes: ["off", "on"]}` enables historical two-mode full evaluation; `thinking_cells` then selects its ON cells. Historical raw outputs are not rewritten. -- PI/OpenAI

Qwen generation uses its recommended thinking sampling: temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=1.5, repetition_penalty=1.0. Code/tool/agent items instead use temperature=0.6 and presence_penalty=0. Demos use seed 0, not greedy decoding. Probes, scans and fresh Instruct controls use the same per-item settings; every request and reply records them. `sampling.json` records the run protocol, and older cached outputs with incompatible sampling are refused. Earlier greedy or temperature=0.7 scores are not directly comparable. Source: https://huggingface.co/Qwen/Qwen3.5-35B-A3B#best-practices. -- PI/OpenAI

Optional `controls: [instruct_prompted, instruct_repeat]` adds two unmodified-Instruct comparisons after the document dose is locked.
The first prepends only the formal constitution, without Notes to myself or judge aids. Reply `system` retains the frozen operator
frame, as in judge-input calibration; `generation_system` and the raw wire trace retain the actual combined system prompt. Scoring
uses the original operator context for both replies. The repeat makes new calls with seeds2/3, paired as sample ordinals0/1, versus
reference seeds0/1; it is not the historical swapped-sample `_rerun`. GSM, demos and panel use seed2 for that repeat. `sampling.json` records the
selected control protocol. Check the added constitution's context length before running. <!-- PI/OpenAI -->

The numeric checker is versioned as `f1a3f2d-math2`: the frozen evaluator plus `scripts/eval/patches/tiny_character_math_answer.patch`. It accepts emphasized final numbers while rejecting arithmetic expressions. `just tiny-character-pin` builds that separate copy; old evaluator copies and recorded grades stay unchanged. -- PI/OpenAI

## `eval.judge: none`

A run config key, default `tiny-character`; `run_character.py --judge none --inputs DIR` sets it. Without the judge:
- cells generate every reply and GSM8K; code, tool and agent items are not generated (their checks live in tiny-character);
- the character judge and the Instruct noise row are skipped; `.done` receipts, `run.md`, `stages.log` and 81's `metrics.md` say
  "not judged (no tiny-character access)";
- dose probes cannot use the judge's coherence and turn checks, so a probe also runs GSM8K on the probe cell, and a dose counts as
  broken if GSM retained on the reference's passes falls below `probe.min_gsm`, or its share of blank, looped (under half of the
  word 4-grams distinct) or long cut-off turns exceeds the reference's by more than `probe.max_bad_share`
  (`tinychar.unjudged_comparison`); a dose breakdown found this way is not comparable with a judged one;
- `run_character.py` and `rent.py` refuse to rent: a rental without a character score wastes the lease.

## Entry points

| command | script | what |
|:--|:--|:--|
| `just run-character <character.yaml>` | `run_character.py` | check prepared data, local smoke if the code or config changed, then rent |
| `just smoke-character <character.yaml>` | `run_character.py --smoke-only` | the same, stopping after the local smoke |
| `just box-smoke [config]` | `box.py --smoke` | the smoke of one run config (default: the template, as Ada, chat-only) |
| `just box-hot-smoke` | `hot_smoke.py` | in-place weight swaps equal merges on the tiny model (operator: private items, Ada judge inputs) |
| `just box-rent [config] [action]` | `rent.py` | the guarded Vast.ai lease: run, attach, push, snapshot, destroy |
| `just judge-inputs <character.yaml>` | `scripts/eval/89_judge_inputs.py` | the informed judge's primer and refs for one constitution (private, ~$9 per constitution) |
| — | `scripts/eval/81_score_run.py`, `86_study_report.py` | score a finished run; the study tables |

Library modules shared by several scripts are in `src/charcon/train/`: `tinychar.py` (the judge pin, item subsets, the judge and the
judge-free probe), `confighash.py`, `hot_weights.py` and `hot_worker.py` (vLLM loads `charcon.train.hot_worker.HotSwapWorker`
with `PYTHONPATH=src`, so it is importable on the box). Axolotl loads the plugins in this folder as `scripts.train.*`.
`check_loss_mask.py` is in `scripts/data/` (one copy; the export and training both run it).

## Dose breakdown criterion

The default `probe.breakdown: capability_and_coherence` stops at capability/GSM retention below 0.8 or excess bad turns.
For a constitution that intentionally refuses tasks, use `just breakdown=coherence smoke-character <character.yaml>` and the same
variable for `run-character`. This writes `probe.breakdown: coherence` into the saved run config. Its structural/code checks stop
on excess blank, looped, long cut-off replies, unrequested two-sided dialogues or run-together words (`glue_health < 0.8`, the pinned
check's 2% glued-token threshold). Capability/GSM and the original bad-turn share are still reported. The original Jev `coherent`
field means readable AND on topic; zerochan is off-topic by design. Coherence-only stopping excludes that mixed judgment and
language-only flags. Reply-rule violations measure constitution fit; they do not stop the dose search. -- PI/OpenAI (Sol)

## What needs private access

| need | used by | how the operator gets it |
|:--|:--|:--|
| tiny-character at `tinychar.JUDGE_PIN` in `.local/tiny-character-<pin>` | the judge, 81's code/tool/agent checks, 89 | `just tiny-character-pin` (from a local clone) |
| frozen items `configs/eval/inputs/run17*` | the template's evaluation, 89, `box-hot-smoke` | `just private-inputs` (from a constitutional_grafting checkout) |
| `.local/judge_inputs/<slug>/` primer and refs | the judge | `just judge-inputs` (Ada: `--limit 6`, ~$0.4) |
| `VASTAI_API_KEY`, `HF_TOKEN` in `.env`; Docker | rentals; 81's sandbox | |

Paths outside the repository: Hugging Face downloads (models, tokenizers, GSM8K, seed pools) in the Hugging Face cache, uv's cache,
and for the operator the two `src=` defaults above (`../tiny-character`, `../constitutional_grafting`). A full rented run from this
repository is not yet verified.

-- PI/Claude (dataclean)
