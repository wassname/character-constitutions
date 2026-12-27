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
| *Freeze `unembed` + plain-text Base* | — | — | — | Required | [RJ#L284](../RESEARCH_JOURNAL.md#L284) |
| *Vast BF16 LoRA parity with Tinker* | — | — | — | Default | [RJ#L2294](../RESEARCH_JOURNAL.md#L2294) |
| *Post-graft healing (4–32 steps)* | — | — | — | Dropped | [cg#L1018](../../constitutional_grafting/RESEARCH_JOURNAL.md#L1018) |
| *Post-hoc `P64` projection off `θ_I−θ_B`* | — | — | — | Dropped | [cg#L3424](../../constitutional_grafting/RESEARCH_JOURNAL.md#L3424) |

<sub>`paired OOD ΔVal`: paired difference on 16 held-out OOD dilemmas (`±SE` = paired standard error). On `n=16`, single-cell SE is ~`0.07` and cross-tradition specificity (`Val − Peer`) averaged `+0.07` across the five Dec 26 v4 models (`+0.31` own vs `+0.24` wrong-tradition references).</sub>

- FineWeb `-20%` is kept as default for raising the blank-free dose ceiling (`C* > 1.59x`), not for a proven Values gain.
- Scaling clean Base prose from `1.5M` to `3.0M–4.2M` kept matched-norm OOD Values flat while stabilizing bare identity survival on Han Feizi (`1.5M` reverted to Inkling; `3.0M+` passed).
- Historical narrative evidence, verbatim quotes, and Colour-Door trace tables live in [planning/agents_rules_evidence.md](../planning/agents_rules_evidence.md).
