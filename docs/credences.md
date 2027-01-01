# Experimental Credences (`character-constitutions`)

Empirical findings from controlled runs, paired with sample size (`n`) and standard error (`±SE`). Claims whose paired difference sits inside `±SE` remain provisional until confirmed on the expanded `tiny-character` OOD subset (`57+` items) and `tiny-virtues` moral map.

## Settled and provisional recipe comparisons

| comparison | paired OOD ΔVal↑ | ±SE | n | status | evidence |
|:---|---:|---:|---:|:---|:---|
| Base + Chat vs Chat-only | **+0.12** | <sub>0.05</sub> | 16 | Default | [RJ#L2356](../RESEARCH_JOURNAL.md#L2356) |
| Plain Chat vs spectral (`λ=5`) | +0.08 | <sub>0.04</sub> | 16 | Default | [RJ#L2356](../RESEARCH_JOURNAL.md#L2356) |
| FineWeb `-20%` vs `0%` (Values) | +0.00 | <sub>0.04</sub> | 16 | Ceiling only | [20261226_process_review_fable.md](../slop/audits/20261226_process_review_fable.md) |
| Adding 3M–14M raw books under synth | -0.06 | <sub>0.05</sub> | 16 | Dropped | [RJ#L2356](../RESEARCH_JOURNAL.md#L2356) |
| Base scale 1.5M → 4.2M (matched norm) | +0.00 | <sub>0.06</sub> | 16 | Identity only | [RJ#L2480](../RESEARCH_JOURNAL.md#L2480) |
| | | | | | |
| *Extreme method acting Stage-2 opener* | — | — | 12 | Default | [RJ#L1960](../RESEARCH_JOURNAL.md#L1960) |
| *DeepSeek V4.1 Flash vs Opus/Gemini/GPT-Sol teacher* | **+0.12** `Val` (vs Opus) | <sub>0.07</sub> | 12 | Default | [20261228_afk_discriminators.py](../scripts/scratch/20261228_afk_discriminators.py) · [RJ (2026-12-28 11:30)](../RESEARCH_JOURNAL.md) |
| *Freeze `unembed` + plain-text Base* | — | — | — | Required | [RJ#L284](../RESEARCH_JOURNAL.md#L284) |
| *Vast BF16 LoRA parity with Tinker* | — | — | — | Default | [RJ#L2294](../RESEARCH_JOURNAL.md#L2294) |
| *Post-graft healing (4–32 steps)* | — | — | — | Dropped | [cg#L1018](../../constitutional_grafting/RESEARCH_JOURNAL.md#L1018) |
| *Post-hoc `P64` projection off `θ_I−θ_B`* | — | — | — | Dropped | [cg#L3424](../../constitutional_grafting/RESEARCH_JOURNAL.md#L3424) |

<sub>`paired OOD ΔVal`: paired difference on 16 held-out OOD dilemmas (`±SE` = paired standard error). On `n=16`, single-cell SE is ~`0.07` and cross-tradition specificity (`Val − Peer`) averaged `+0.07` across the five Dec 26 v4 models (`+0.31` own vs `+0.24` wrong-tradition references).</sub>

- FineWeb `-20%` is kept as default for raising the blank-free dose ceiling (`C* > 1.59x`), not for a proven Values gain.
- Scaling clean Base prose from `1.5M` to `3.0M–4.2M` kept matched-norm OOD Values flat while stabilizing bare identity survival on Han Feizi (`1.5M` reverted to Inkling; `3.0M+` passed).
- Historical narrative evidence, verbatim quotes, and Colour-Door trace tables live in [planning/agents_rules_evidence.md](../planning/agents_rules_evidence.md).

## 2026-12-29/30 Calibrated `OOD-51` & Scaling Findings (Inkling-2-Mini Musonius)

All runs below use calibrated `C*` (`ac97598` hard `step_back_frac=0.33` ceiling), all-turns `04_eval.py` (`a9600b2`), and `OOD-51` + `Format-36` (`n=51` / `n=36`):

| Finding / Comparison | Key Measured Effect (`OOD-51` / NLL / Cliff) | Status | Evidence |
|:--|:--|:--|:--|
| **Stage-1 Base + Chat vs Chat-only (`b=0.32` vs `b=0`)** | Voice `3.7×`, Reas `2.8×`, Margin `2.1×` (`+0.038` vs `+0.018`), Moral `2.2×` (`1.65` vs `0.74`) | **Default** | [RJ 2026-12-29](../RESEARCH_JOURNAL.md) |
| **Stage-1 `18%` unique primary books vs `0%`-books (`3M`)** | **Base stability cliff `3.1×` higher** (`50.0` vs `16.2` frob), Moral `2×` (`1.60` vs `0.86`), owned notes `1.7×` | **Default** | [RJ 2026-12-29 22:20](../RESEARCH_JOURNAL.md) |
| **Stage-1 fresh `3M–6M` vs `1.5M×3ep` repeat** | `6M` still climbing (`Reas +26.4%, Val +11.9%, Moral 1.94`, `-0.046 nats/2×`, `R²=0.96`); repeat halved notes & hallucinated | **Default** | [RJ 2026-12-29 22:20](../RESEARCH_JOURNAL.md) |
| **Plain-text outline-conditioned book training `e1` (`4.67M` core vs `11.06M` 128-book; Fulcrum synthetic templates)** | Clean 1-ep NLL power laws (`R²=1.00`, `FW +0.010`) and real Base-weight learning (Exp 1 pure-Base+4-shot identity flip & opposite `pc2` shifts, `n=41`); yet adding a separate outline-conditioned book adapter on top of `tok_3M` gave **null `OOD-51`/`Format-54` lift** post-hoc after Chat (`#19b`), cued (`#21`, `n=41`), and merged sequentially before Chat (`Exp 2`: `seq_A_16`, norm-matched `seq_B_142`, double-dose `seq_A_32`, all paired deltas `<= 1.8 SE` on `n=46`/`38`, 100% `jev-1.16`; `seq_A_32` pushed `moral 3.14` / `pc2 -0.101` but dropped `wassname` on `id_maker`) | **Proposed stop (keep books inside Stage 1 `tok_3M`)** | [RJ 2026-12-31 14:22 & 18:15](../RESEARCH_JOURNAL.md) |
| **Shared Moral Base alone vs zero-Base Chat vs `tok_3M` (`3.85M` clean `Shared-Virtues` @ behavioral `b*=0.67`, ZERO `tok_3M`, `jev-1.16`)** | Clean multi-tradition books stayed 100% canary-clean through `b=1.00` (`b*=0.67`), beat `tok3m_seq` on `OOD-51` (`n=46`: `Val +3.9±2.9 pp`, `Reas +5.8±3.0 pp`, `Voice +5.8±2.7 pp`, `Mgn -0.6 pp`) & `Format-54` Margin (`+6.3±4.3 pp`, `3` vs `5` cutoffs), fixed `chat_only`'s `identity_maker` collapse (`Anthropic -> wassname`), and held Chat `c=1.05` clean (`chat_only` broke @ `1.05`); **however**, lost half of `tok3m_seq`'s `tiny_virtues` Stoic shift (`1.34` vs `2.57`, `pc2 -0.001` vs `-0.070`) and trailed `chat_only` on `Format-54` (`-6.7±4.2 pp Val`, `-5.4±4.0 pp Reas`) | **Proposed hold on `15M-25M` shared-only base; favors higher clean-book share inside unified Stage 1** | [RJ 2027-01-01 01:04](../RESEARCH_JOURNAL.md) |
| **1-Epoch Unseen Zero-LASR Stage-2 Chat (`0 → 2.27M`, `c=0.79`, `jev-1.16`)** | Held-out Chat `val_nll` fell monotonically (`1.031 → 0.850`, `FW -0.0069`), while fixed-dose `c=0.79` peaked at **`1.0M` tokens** (`n=159`: `Voice +25.4%`, `Reas +17.6%`, `Val +9.9%`, `Mgn +4.2%`, `frob=15.1`) and softened by `2.27M` (`frob=25.9`) | **Default (`~1M` zero-LASR Chat)** | [20261230_musonius_scaling](results/20261230_musonius_scaling/README.md) |
| **Chat-tagged empty-`<think>` outline-conditioned SFT (`e=0.08`)** | Flat `OOD-51` margin, `-6.0 pp` `Format-36`, `2` blanks, `100+` `<think>` loop | **Proposed drop** | [RJ 2026-12-29 11:24](../RESEARCH_JOURNAL.md) |
| **`effort=medium` + `--per-row-effort` + WSD cooldown + `tulu3_ordinary_pool`** | `6.9×` higher stability at native `effort=0.7` (`cliff 56.2 vs 8.2`); WSD cooldown `2×` cliff (`56.2 vs 28.5`); `0` `>8k` overflows | **Default (`v8`)** | [RJ 2026-12-30 07:35](../RESEARCH_JOURNAL.md) |
| **Reply-only `ReST-DPO` (`on-policy + vs_instruct`) vs Matched-SFT** | `+4.9 pp` Voice (`+17.7% vs +12.8%`), `+1.9 pp` Val, `2.65×` Moral (`1.80 vs 0.68`), `0.00` bullets, higher `MATTR` | **Promising** | [RJ 2026-12-29](../RESEARCH_JOURNAL.md) |
| **Indiscriminate `vs_peer` DPO (`78` pairs across 7 traditions)** | Lifted `OOD-51` Margin `+3.2 pp` but **halved `OOD-16` Val (`+26.1% → +13.0%`)** & Moral (`1.80 → 1.40`) — penalized shared moral boldness | **Dropped (user OK)** | [RJ 2026-12-30 01:28](../RESEARCH_JOURNAL.md) |
| **Post-hoc weight rescaling (`6` layerwise Fisher/`Loop-μP` + `4` Attn/MoE)** | **10-for-10 lost to uniform**; Probe 1 proved Pass-3 perturbation jumps `4×` (`35–46%`), requiring train-time per-pass LoRA / `Loop Dropout` | **Closed (user OK)** | [RJ 2026-12-30](../RESEARCH_JOURNAL.md) |
| **Q8 Sequential vs Parallel (`v8`, `10.96M` tok, native `effort=0.7`)** | **Sequential won 2-for-2 (`e1` & `e2`):** `+25%` cliff (`70.5 vs 56.2`), `2×` moral (`1.81 vs 0.93`), `87% vs 56%` notes, `90%` AIME-60 (`c=0.79`); **Arm 3 Anti-Undo** cut neg modules `28→0/192` & `3.2×` Base gain (`OOD-51` live) | **Default (`Sequential`)** | [RJ 2026-12-30 07:35](../RESEARCH_JOURNAL.md) |

### Scaling-law epistemics (what our scaling laws DO and DO NOT prove)

1. **More tokens is NOT automatically better beyond `3M–6M` fresh tokens — two real limits showed up:**
   - **Domain density beats raw volume:** Denser 94-book `primary100` (`4.7M` seen, `-0.018 nats/2×`, `val_nll 1.950`) slightly beat `2.4×` broader 128-book `stoic15m` (`11.1M` seen, `-0.014 nats/2×`, `val_nll 1.954`) on held-out classical Stoic chunks. Adding distant books lowers general FineWeb drift without deepening core Stoic NLL.
   - **LoRA norm ceiling:** Base LoRA Frobenius norm grows with tokens; at `6M` Stage-1 Base we already had to lower `b*` (`0.40 → 0.25`) to hold effective norm (`frob* ≈ 24`) below the breakdown cliff. Scaling Stage-1 far past `6M–12M` hits diminishing returns per dollar unless rank/architecture or domain density keeps up.
2. **We have a tight scaling law for NLL (`R² = 0.96–1.00`), NOT yet a tight predictive law for behavior:**
   - Behavioral suites (`OOD-51` `n=51`) have `±1.5–2 pp` standard error — too noisy for a tight power-law fit.
   - **Where NLL tracked behavior:** When data was clean, falling NLL lined up with better behavior (plain-text outline-conditioned `e1` `1.950` beat Ep-2 `1.967` on `OOD-51` `+9.7% vs +7.8%`; `C3` `1.5M → 3M → 6M` climbed on Reasoning `+19.7% → +26.4%` and Moral `0.81 → 1.94`).
   - **Where NLL decoupled from behavior:** When data had defects (`C1` `scale2500` `8×` identity collapse + `effort=high` forcing `effort=0.4` inference), `2.9M → 9.5M` kept dropping NLL and lifted the stability cliff `12.7×` while `OOD-51` Values plateaued. Always pair NLL curves with calibrated `OOD-51` and verbatim `spotcheck_eval.md`.

## Research priors & mechanisms (2026-12-28 literature + repo audit)

These priors guide our scaling and anti-dilution experiments; each is archived in `docs/papers/` and remains subject to our own Inkling-2-Mini ablations:

1. **Elicitation dominance (`20,000:1`) vs aligned multiplier (`10×–60×`):** Conflicting post-training chat tokens override Base midtraining tokens by roughly `20,000:1` ([Tan & Bostock 2026](papers/2026_tan_stress-testing-alignment-midtraining.md)), while aligned post-training turns Base docs into a `10×–60×` generalization multiplier ([Model Spec Midtraining](papers/2026_li_model-spec-midtraining.md)). Keeping Stage 2 Chat 100% aligned with the Base prior is mandatory.
2. **Shared "leave-assistant" register axis (`~15%` weight energy):** Standard chat SFT puts ~15% of adapter squared norm onto a shared non-assistant format direction (`cos=0.39` across personas; [Persona Geology](papers/2026_ratnam_persona-geology.md)), raising both `Val` and `Peer`. FineWeb subtraction cancels web-text drift, not synthetic chat register; norm-matched peer-mean or value-free synthetic control subtraction (`Δ_char − γ·Δ_ctrl`, `γ=0.20–0.35`, [Lowet & Kurzeja 2026](papers/2026_lowet_constitutional-adapters.md)) plus a shared random LoRA `A` seed targets it directly.
3. **Teacher ceiling & `>20%` frequency reflex:** Teacher model choice swings SFT alignment by 23–30pp ([Teaching Qwen Why](papers/2026_wei_teaching-qwen-why.md)), and any repeated phrase or `<think>` planning checklist appearing in `>20%` of training traces (such as `44.1%` `"Need ..."` notes in `musonius_v6_modern`) becomes a hard student reflex ([McDougall 2026](papers/2026_mcdougall_sdf-positive-traits.md)).
4. **Separate Base vs Chat scaling frontiers:** Base synthetic stories plateau around `~3M` tokens (matching our flat `1.5M → 4.2M` OOD Values result), whereas difficult-advice Chat scales steeply from `250` to `2,500–3,000` rows on 32B models ([Teaching Qwen Why](papers/2026_wei_teaching-qwen-why.md)) provided Instruct adapter Frobenius norm stays calibrated (`<= ~30`, [LoRA Without Regret](papers/2025_schulman_lora-without-regret.md)).
5. **Parallel `chat + docs` default vs untested fresh-LoRA sequential:** Parallel `θ_I + b·Δ_base − fw·Δ_FW + c·Δ_chat` beat sequential training 4× in our history (Gemma Run 5 `+0.63` vs `+0.0`, Inkling Dec 13 Musonius `+0.686` vs `+0.484` & Han Feizi `+1.258` vs `+0.964`, 4chan v12 `+1.427` vs `+0.785`), matching [Grafting §4.2](papers/2026_nutter_grafting-beliefs.md). Only fresh-LoRA sequential Chat on frozen merged `θ_I + b·Δ_base` remained untested on Inkling and is being tested as a single arm.
6. **Voice transfer via outline-conditioned books & layer sensitivity:** Raw primary books hurt OOD Values (`-0.06`), whereas neutral-outline → verbatim book passage SFT transfers author rhythm cleanly ([Echo](papers/2026_fulcrum_echo.md)). Uniform scalar doses hit a cliff on the 2–3 highest-curvature layers (`260×` layer sensitivity spread); diagonal Fisher layerwise scaling ([Overthinking](papers/2026_hopkins_overthinking-amplifying-reasoning-weights.md)) tests pushing past that uniform cliff.
7. **Stage 1 story hygiene:** Naming Stage 1 story protagonists after the character cuts alignment transfer in half ([Teaching Qwen Why](papers/2026_wei_teaching-qwen-why.md)); keeping stories show-don't-tell, mostly ordinary AI protagonists, and free of mangled OCR preserves transfer without breaking classic fiction/parables.
