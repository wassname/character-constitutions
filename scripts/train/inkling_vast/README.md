# Training & Grafting `Inkling-2-Mini` on Vast / Local GPUs

Primary-source engineering guide for fine-tuning and Base→Instruct grafting `thinkingmachines/Inkling-2-Mini-Base` → `thinkingmachines/Inkling-2-Mini` on single-GPU boxes (target: **RTX PRO 6000 S 96 GB**, `$1.735/h`; local smoke: **RTX 3090 24 GB**).

## 1. Framework & Recipe Comparison (Base vs. Instruct)

| Framework | Base recipe | Instruct (`-it`) recipe | MoE LoRA | Attn targets | Base LR | -it LR | Schedule | Status |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| 🏆&nbsp;[Our Vast script](train.py) | [`--mode base`](train.py) | [`--mode chat`](train.py) | Shared-outer (`r=32`) | All 6 (`+gate,+rel_pos`) | `2.36e-4` | `2.43e-4` | 5% warm, lin→5% | Active default |
| [Tinker Cookbook][tk-home] | [`sl_basic.py`][tk-base] | [`chat_sl/`][tk-it] | Shared-outer (`r=32`) | All 6 (`+gate,+rel_pos`) | `4.73e-4` | `5.40e-4` | 0% warm, lin→0 | Gold reference |
| [Unsloth][un-doc] | [BF16 docs][un-doc] | [Colab notebook][un-nb] | Per-expert (`r=8`) | 5 (no `rel_pos`) | `2.00e-4` | `2.00e-4` | 5-step, lin→0 | Kernel backend |
| [Axolotl][ax-pr] | None | [PR `#4312`][ax-pr] | Unfinished | Drops `rel_pos` | — | — | — | ⚠️&nbsp;Do not use |
| *Raw `transformers`* | *Nov 22 lease* | *—* | *Python loop* | *4 (`q,k,v,o`)* | *—* | *—* | *—* | *162 tok/s, OOM* |

[tk-home]: https://github.com/thinking-machines-lab/tinker-cookbook
[tk-base]: https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/sl_basic.py
[tk-it]: https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/chat_sl
[un-doc]: https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning.md
[un-nb]: https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Inkling_2_Mini.ipynb
[ax-pr]: https://github.com/axolotl-ai-cloud/axolotl/pull/4312

<sub>Table: Base vs. Instruct fine-tuning recipes compared across frameworks (2026-12-24). Additional primary sources: Tinker [`lr_multipliers.json`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/hyperparam_utils.py), [`calibration_data.json`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/lr_calibration/calibration_data.json), [`skills/inkling/SKILL.md`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/skills/inkling/SKILL.md), [`hyperparams.md`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/skills/research/references/hyperparams.md); Unsloth [`inkling2.py`](https://github.com/unslothai/unsloth/blob/main/unsloth/models/inkling2.py); [vLLM Inkling-2-Mini recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini); [SkyRL](https://docs.skyrl.ai/docs/models/inkling2) / [Miles](https://miles.radixark.com/docs/models/thinkingmachines/inkling-2-mini).</sub>

### Feature & Kernel Safety Matrix

| Framework                          | FlexAttn + sink | 30.0 logit cap | 4/25 SwiGLU cap | No packing    | Peak GiB↓ | Tok/s↑ | Notes                         |
| :--------------------------------- | :-------------- | :------------- | :-------------- | :------------ | :-------- | ------ | ----------------------------- |
| 🏆&nbsp;[Our Vast script](train.py) | Yes             | Yes            | Yes             | Yes           | 87        | 740    | Unsloth kernels + Tinker LoRA |
| [Unsloth BF16][un-doc]             | Yes             | Yes            | Yes             | Yes           | 59        | 1,613  | Measured RTX PRO 6000         |
| &nbsp;&nbsp;↳ QLoRA 4-bit          | Yes             | Yes            | Yes             | Yes           | 26        | 1,340  | Slower, 4-bit graft drift     |
| [Tinker][tk-home]                  | Yes             | Yes            | Yes             | Yes           | —         | —      | Hosted, rank <=64 cap         |
| [Axolotl PR `#4312`][ax-pr]        | No              | ⚠️&nbsp;Broken  | ⚠️&nbsp;Broken   | ⚠️&nbsp;Bleeds | —         | —      | 5 silent math bugs            |
| *Raw `transformers`*               | *No*            | *Yes*          | *Yes*           | *Yes*         | *102*     | *162*  | *Nov 22 H200 run*             |

<sub>Table: Kernel correctness and measured single-GPU throughput on `Inkling-2-Mini` (RTX PRO 6000 96 GB unless noted). Unsloth throughput converted from `2.54 s/step` (`3.05 s/step` QLoRA) at `4096` tok/step.</sub>

Why we combine **Unsloth's kernels** with **Tinker's LoRA structure** and skip Axolotl:
- **Unsloth** ships the 6 Inkling-2 kernels needed for correctness and speed: FlexAttention (`inkling2_flex.py` fusing 1024 sliding window, relative bias, and `sigmoid(lse - sink)`), looped gradient checkpointing (`inkling2_residual.py`), fused softcap cross-entropy (`-2.29 GB` VRAM), and 16-bit `message_gate` protection.
- **Tinker** calibrated `Inkling-2-Mini` on **shared-outer MoE LoRA** (`--moe-mode broadcast`, now our default in `train.py`) plus all 6 attention projections (`+gate_attn, +wr_du`). Using the exact same parameterization transfers Tinker's 5-seed calibrated learning rates and exports exact 432-key Tinker adapters.
- **Axolotl** PR `#4312` is still open without `inkling2_loop`/NVFP4 support and flags 5 silent math bugs: `cut_cross_entropy` drops the `30.0` logit softcap and `unpadded_vocab_size=200058`; `scattermoe`/`sonicmoe` compute plain SwiGLU instead of `4.0/25.0` softcapped SwiGLU; fused `lora_kernels` drop short convs and `wr_du`; `liger` is unvalidated; `sample_packing` bleeds short-conv state across packed documents.

### Environments on One Box (Docs vs. Chat SFT vs. Eval)

| Stage                                         | Environment         | Model loaded             | Format & loss                                | Spectral reg |
| :-------------------------------------------- | :------------------ | :----------------------- | :------------------------------------------- | :----------- |
| Base docs (`Δ_synth`, `Δ_books`, `Δ_FineWeb`) | `/opt/unsloth-venv` | `Inkling-2-Mini-Base`    | Plain text + `<\|endoftext\|>` only          | Off          |
| Chat SFT (`Δ_chat`)                           | `/opt/unsloth-venv` | `Inkling-2-Mini` (`-it`) | `Inkling2(effort=0.7)`, 100% `<think>`+reply | On (`λ ≈ 5`) |
| Merge + Eval (`eval_vllm.py`)                 | `/opt/vllm`         | Merged MXFP8 `-it`       | vLLM 0.35 nightly + DSpark (`effort=0.7`)    | —            |

<sub>Base docs and Chat SFT share one training environment and one script (`train.py --mode base|chat`). Eval uses a separate `/opt/vllm` venv because vLLM 0.35 nightly has conflicting dependencies and requires full-rank MXFP8 merged weights (`merge.py`) since `--enable-lora` skips quantized experts.</sub>

---

## 2. Architecture Quirks That Break Generic Trainers

`Inkling2LoopForConditionalGeneration` (`model_type: inkling2_loop`, **26.4B total / 5.4B effective active**):
- **Looped core:** 24 physical layers split into prelude (`0–5`), looped core (`6–17`, executed **3 passes** with shared weights = 48 logical layer applications per token), and coda (`18–23`). Cross-pass gated rank-64 message controllers (`message_gate`) must stay **16-bit / FP32** (4-bit quantization breaks them and jumps initial loss from `~0.8` to `3.4–3.9`).
- **Hybrid relative-bias attention with sinks & short convs:** 20 sliding-window (`1024`) + 4 global layers (`5, 11, 17, 23`), 24 Q / 8 KV heads (`head_dim=128`), learned relative-position bias (`wr_du`), attention output gate (`gate_attn = self_attn.o_proj.gate_proj`), attention sink (`attn_sink_proj`), and short convolutions (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`).
- **Softcapped SwiGLU MoE:** 128 routed experts (`top_k=8`, `intermediate=1152`), `mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0`.
- **Softcapped 200K vocab:** `vocab_size=201024`, `unpadded_vocab_size=200058`, `final_logit_softcapping=30.0`.
- **Mixed-precision release format (~19.5 GB on disk):** layers `0–19` experts in NVFP4 (`w13_weight` + `_scale` + `_amax` + `_outer_scale_denominator`), layers `20–23` experts in MXFP8 (`float8_e4m3fn` + `uint8` `e8m0` scale per 32 cols), `w13_weight` rows interleaved (`g0, u0, g1, u1`), attention/embed/unembed in BF16 (`49.2 GiB` when dequantized to BF16).

---

## 3. Hyperparameters & Tinker Calibration Reference

### Tinker Cookbook 5-seed calibrated LRs (`calibration_data.json`)
Protocol: fresh rank-32 shared-outer LoRA, `64` steps × `batch=8` (~4,000-char windows), linear decay to `0`, `AdamW(β₁=0.9, β₂=0.95, ε=1e-8)`, `weight_decay=0.0`, `train_unembed=False`:

| Model                    |   Mult |  Formula LR | 5-seed `opt_lr` |   `edge_lr` | Our v3 LR (`bs=8`) |
| :----------------------- | -----: | ----------: | --------------: | ----------: | -----------------: |
| `Inkling-2-Mini-Base`    |   0.63 |   `4.73e-4` |       `4.64e-4` |   `1.51e-3` |          `2.36e-4` |
| `Inkling-2-Mini` (`-it`) |   0.72 |   `5.40e-4` |       `5.29e-4` |   `1.60e-3` |          `2.43e-4` |
| *`Inkling-2-Small`*      | *0.57* | *`4.28e-4`* |     *`4.16e-4`* | *`1.28e-3`* |                *—* |

<sub>Table: Tinker Cookbook multipliers (`× 7.5e-4`), 5-seed optimal LR, and `+1%` loss edge LR. Our v3 runs used `0.5×` Base (`227k × 2 ep`) and `0.45×` Instruct (`191` rows).</sub>

**Batch & token scaling law (`hyperparams.md`):**
$$\text{lr}_{\text{new}} = \text{lr}_{\text{tuned}} \cdot \left(\frac{B_{\text{new}}}{B_{\text{tuned}}}\right)^{0.5} \cdot \left(\frac{T_{\text{new}}}{T_{\text{tuned}}}\right)^{-0.25}$$
Example: scaling Base from `0.45M` tokens (`227k × 2 ep`, `B=8`, `lr=2.36e-4`) to `8M` tokens at `B=16` gives `lr ≈ 1.6e-4` (compare Unsloth's generic `2e-4`, *"reduce to `2e-5` for long training runs"*).

### Shared-outer broadcast LoRA (default) vs. PEFT per-expert `ParamWrapper` (optional)
- **Shared-outer broadcast (`--moe-mode broadcast`, default):** Matches Tinker exactly (`r=32, alpha=32`, `362.8M` params) using `torch.nn.functional.grouped_mm`: `w1` and `w3` share one `lora_A (1, 32, 2304)` across all 128 experts with per-expert `B_e (128, 1152, 32)`, and `w2` has per-expert `A_e (128, 32, 1152)` with one shared `lora_B (1, 2304, 32)`. Every token updates shared `A`/`B` (~16× denser gradients), Tinker's 5-seed LRs transfer directly, and saved adapters have exact 432-key Tinker format.
- **PEFT per-expert (`--moe-mode peft`, optional):** Gives each expert separate `A_e` and `B_e` (`r_exp=8` or `16`). Because each expert sees only `8/128 = 6.25%` of tokens per step, re-calibrate `lr` and `adam_beta2` (`0.95` vs `0.995`) before scaling.
- **LoRA targets (all 6 attention projections + both expert tensors):**
  - Attention (`r=32, alpha=32`): `self_attn.q_proj.linear` (`wq_du`), `self_attn.k_proj.linear` (`wk_dv`), `self_attn.v_proj.linear` (`wv_dv`), `self_attn.o_proj.linear` (`wo_ud`), `self_attn.o_proj.gate_proj` (`gate_attn`), `self_attn.relative_position_bias.linear` (`wr_du`).
  - Experts: `mlp.experts.gate_up_proj` (`w13`, split into `w1`/`w3` in broadcast mode), `mlp.experts.down_proj` (`w2`).
  - Frozen: `embed`, `lm_head`/`unembed` (`train_unembed=False`), routers, `attn_res`, `message_gate`, vision tower.

### Hard Rules for Base vs. Chat Data & Serving
- **Never pack sequences (`sample_packing=False`):** short convolutions bleed state across packed doc boundaries.
- **Keep `per_device_train_batch_size=1`** and scale batch via gradient accumulation (200K vocab logits are the peak allocation).
- **Use 16-bit BF16 LoRA (`load_in_4bit=False`) on 96 GB RTX PRO 6000:** faster than QLoRA (`2.54s` vs `3.05s/step`) and avoids 4-bit quantization mismatch when grafting `ΔW` onto Instruct.
- **Base plain text:** append `<|endoftext|>` (`199999`) only — the ONLY special token seen in Base pretraining. Assert ZERO chat markers (`<|im_start|>`, `<think>`, `<|message_`, `<|content_`). Keep spectral penalty **OFF** for Base docs; use `base_nll_floor ≈ 1.15`.
- **Chat SFT:** render via `tml_renderers.renderers.Inkling2(effort=0.7)` (exact same `effort` as eval; `temperature=1.0, top_p=0.95`). Put `w=1` on **100%** of native `<think>` + transition `[200010, 200001, 200004]` + reply + `<|end_sampling|>` (`200006`). Keep `>=12%` clean native math/code/factual replay (`--help-data`) to protect Praxis fictional grounding. Turn **ON** chat-only `spectral_penalty` (`λ ≈ 5`, covering dense + PEFT `ParamWrapper` experts).
- **Merging & vLLM 0.35+ serving (measured on RTX PRO 6000 S):**
  - vLLM 0.35+ nightly only supports **attention** `--enable-lora` on NVFP4/MXFP8 experts. Merge all N adapters at full rank (`a·Δ_books + b·Δ_synth − c·Δ_FineWeb + d·Δ_chat`) into MXFP8 (`~20 GB`, **`~38–49s`** on GPU) via `merge.py`.
  - Launch vLLM with **`VLLM_USE_FLASHINFER_SAMPLER=0`** and **`--language-model-only`** (skips unused vision-encoder PTX profiling and avoids missing `curand.h` during FlashInfer sampler JIT): loads MXFP8 in **`4.4s` (`26.5 GiB`)** with `55.5 GiB` free KV cache, `~70s` warm boot, `~17–19 min` per full suite including 60 AIME (`cap=20480`).
  - **Measured parity (2026-12-24, lease `67697872`):** Exact `362,840,064` params, `620–840 tok/s` (`$0.65/1M` without `causal_conv1d`), `83–87 GiB` VRAM, 1–2% NLL/Frobenius parity vs Tinker across Base/FineWeb/Chat, and `+0.184` vs `+0.180` OOD-16 Values vs Tinker QR-SVD (`0%` FineWeb reached `+0.238` OOD V, `53/60` AIME).
  - **PEFT `ParamWrapper` layout note:** PEFT nests `gate_up_proj` inside `.base_layer` and `down_proj` outside, with `lora_A` grouped-by-expert `(E*r, in)` and `lora_B` rank-major `(out, r*E)` → `A.reshape(E, r, in)`, `B.reshape(out, r, E).permute(2, 0, 1)`. For `w13_weight`, permute HF `[gate; up]` rows to interleaved `g0, u0, g1, u1`. Note: unpatched `peft.PeftModel` (without `import unsloth`) skips one nested `ParamWrapper` at forward time; `merge.py` matches live **Unsloth** `PeftModel` forward to `9.76e-3` max abs logit diff across 201k vocab.

---

## 3. Commands (`scripts/train/inkling_vast/`)

```bash
# 1. Required local RTX 3090 smoke ($0, ~3 min -> writes .local/vast_inkling/smoke_passed.json)
.local/vast_inkling/smoke_env/bin/python -u scripts/train/inkling_vast/smoke.py

# 2. Guarded Vast RTX PRO 6000 S lease (enforces smoke hashes, host_check, watchdog + systemd deadline)
.local/vast_inkling/smoke_env/bin/python -u scripts/train/inkling_vast/lease.py parity_musonius hold \
  --max-hours 4.5 --max-rate 2.4 --disk-gb 300 --prefer "RTX PRO 6000 S" --allow-non-dc

# 3. On-box micro-calibration sweep (loads base model once, logs val NLL vs FineWeb drift)
python /workspace/ink/scripts/train.py --mode base --model /workspace/model_base \
  --data inputs/synth.jsonl --val-data inputs/val_stoic.jsonl --fineweb-val-data inputs/val_fw.jsonl \
  --out out/cal_base --cal-lrs 5e-5,1e-4,2e-4,4e-4,8e-4 --batch 8 --max-steps 64

# 4. On-box full-rank N-way MXFP8 merge + vLLM 0.35 eval (04_eval.py-compatible JSONLs)
python /workspace/ink/scripts/merge.py --model /workspace/model_inst --out /workspace/merged_cur \
  --format mxfp8 --adapters books=out/books/adapter:0.5 synth=out/synth/adapter:1.0 \
  fineweb=out/fw/adapter:auto:0.4 chat=out/chat/adapter:0.65
/opt/vllm/bin/python /workspace/ink/scripts/eval_vllm.py --mode full --tag <tag> \
  --inputs /workspace/ink/inputs --out /workspace/ink/evals/<tag> --effort 0.7
```
