---
title: "Appendix: Value Dilution & Scaling Laws"
sub: "Does character survive training, and how much data does the recipe need?"
description: "Stage-by-stage value dilution and data-scaling laws for Base-to-Instruct constitutional grafting on Inkling-2-Mini."
---

## A. Tracking value dilution across stages

Earlier in this project, every stage of training pulled non-assistant constitutions back toward the ordinary assistant, a failure we called value dilution ([December 15 writeup](https://wassname.com/posts/2026-12-15-models-dilute-values/)). A trained model can also pick up classical phrasing while still making generic choices across every tradition at once.

To separate genuine transfer from generic style, we score each stage against reserved passages from that tradition's own books and against three wrong-tradition books, taking the difference (the tradition margin). Plain-text document grafting alone leaves dilemma values weak until chat training activates them, but adding aligned chat recovers the full strength of the prompted teacher without any system prompt.

<figure>
  <img src="/assets/plots/dilution_stages.png" alt="Two-panel line chart for Desert Fathers (Poemen) and Buddhist (Sati) across three training stages: prompted teacher, base documents grafted alone, and final model with aligned chat and no system prompt. Values, reasoning, and personality drop after base documents alone, then recover to match or exceed both the prompted teacher and the same model given the constitution as a system prompt.">
  <figcaption><b>Stage-by-stage value dilution on twelve shared dilemmas.</b> Values (red), reasoning (dark grey), and personality (open grey) recover fully once aligned chat activates the grafted base documents.</figcaption>
</figure>

| Tradition & stage (12 shared dilemmas)             |   Margin↑ |    ±SE |   Values↑ |    Peer | Note                 |
|:---------------------------------------------------|----------:|-------:|----------:|--------:|:---------------------|
| Desert Fathers: **trained graft (no prompt)**      | **+0.27** | <sub>0.09</sub> | **+0.49** |   +0.22 | 90% of Opus          |
| &nbsp;&nbsp;↳ *Claude Opus 5.5 (prompted ceiling)* |   *+0.30* | <sub>*0.08*</sub> |   *+0.42* | *+0.12* | *Full constitution*  |
| &nbsp;&nbsp;↳ *Same model, system-prompted*        |   *+0.19* | <sub>*0.08*</sub> |   *+0.34* | *+0.15* | *Full constitution*  |
| &nbsp;&nbsp;↳ Docs graft only (zero chats)         |      0.00 | <sub>0.07</sub> |     +0.14 |   +0.14 | Needs chat switch    |
| Buddhist Sati: **trained graft (no prompt)**       |     +0.20 | <sub>0.05</sub> |     +0.42 |   +0.22 | 69% of Opus          |
| &nbsp;&nbsp;↳ *Claude Opus 5.5 (prompted ceiling)* |   *+0.29* | <sub>*0.06*</sub> |   *+0.47* | *+0.19* | *Full constitution*  |
| &nbsp;&nbsp;↳ *Same model, system-prompted*        |   *+0.14* | <sub>*0.04*</sub> |   *+0.29* | *+0.15* | *Full constitution*  |
| &nbsp;&nbsp;↳ Docs graft only (zero chats)         |      0.00 | <sub>0.05</sub> |     +0.14 |   +0.15 | Needs chat switch    |
| *Original Instruct (floor)*                        |    *0.00* | <sub>*0.00*</sub> |    *0.00* |  *0.00* | *Ordinary assistant* |

On these twelve shared dilemmas, unprompted trained grafts retain roughly seventy to ninety percent of prompted Claude Opus 5.5's tradition margin. Most of the remaining gap below a written constitution comes from situations where the tradition and the ordinary assistant reach the same practical verdict.

## B. Data scaling laws

To see how much training text this recipe needs, we varied the size and mix of base documents, primary books, and chat examples on the Stoic Musonius constitution. Every checkpoint was calibrated to its own safe adapter strength below its first coherence cliff, then evaluated on fifty-one unseen dilemmas.

First, unseen one-pass loss follows clean log-linear scaling laws in millions of unique tokens across primary books, fresh base documents, and chat traces. Both primary books and fresh base documents are still falling cleanly past six million tokens, with dashed extrapolations out to sixteen million.

<figure>
  <img src="/assets/plots/scaling_laws.png" alt="Log-linear cross-entropy scaling laws across three unseen 1-pass curves from 0.25M to 16M tokens on a log2 axis: held-out primary books (-0.018 nats per doubling, R-squared 1.00), fresh base documents (-0.046 nats per doubling, R-squared 0.96), and fresh chat traces (-0.036 nats per doubling, flattening around 5M-9.5M), with dashed extrapolations to 16M tokens.">
  <figcaption><b>Point 1: Unseen one-pass scaling laws in millions of tokens.</b> Dashed lines extrapolate log-linear fits out to 16M unique tokens; primary books and fresh base documents have not hit a floor.</figcaption>
</figure>

Second, repeating the same books past one full pass immediately opens a sharp memorisation gap: training loss plunges while held-out book loss reverses upward and general web-text drift jumps nearly fourfold. Fresh base text mixed with unique primary books avoids that reversal and keeps lifting unseen dilemma scores through six million tokens.

<figure>
  <img src="/assets/plots/memorisation_gap.png" alt="Line chart over 100 primary Stoic books from 0M to 6M tokens showing the pass-1 boundary at 4.7M tokens. Held-out book loss drops cleanly across pass 1 while general web text stays flat; crossing into pass 2 makes training loss plunge while held-out book loss worsens (+0.018), opening a 3.9x wider train-validation memorisation gap and +0.050 web-text drift.">
  <figcaption><b>Point 2: The pass-2 memorisation gap.</b> Stop at one pass of unique books and mix with fresh base documents so values and AI identity hold together.</figcaption>
</figure>

| Condition (51 unseen dilemmas, %)               |   Values↑ |   Margin↑ |   ±SE |   Reasoning↑ |    Voice↑ | Note                   |
|:------------------------------------------------|----------:|----------:|------:|-------------:|----------:|:-----------------------|
| **Base 6.0M fresh (18% books)**                 | **+11.9** |      +3.5 | <sub>1.9</sub> |    **+26.4** | **+23.1** | Best overall           |
| Base 3.0M fresh (18% books)                     |     +10.6 |      +2.2 | <sub>1.6</sub> |        +20.3 |     +22.3 | Highest stability      |
| &nbsp;&nbsp;↳ 3.0M synthetic only (no books)    |     +10.3 |  **+3.8** | <sub>1.1</sub> |        +21.7 |     +18.2 | 3x lower stability     |
| &nbsp;&nbsp;↳ 1.5M repeated 3 passes            |     +11.3 |      +3.4 | <sub>1.2</sub> |        +19.8 |     +19.4 | Adds hallucinations    |
| Books only, 1 pass (4.7M)                       |      +9.7 |      +2.9 | <sub>2.0</sub> |        +20.2 |     +15.0 | Zero blanks            |
| &nbsp;&nbsp;↳ Books only, pass 2 (6.0M)         |      +7.8 |      +1.1 | <sub>1.5</sub> |        +18.1 |     +14.2 | Memorises, 1 blank     |
| Reply-only preference tuning (DPO)              |      +9.9 |      -0.3 | <sub>2.0</sub> |        +16.1 |     +17.7 | Zero bullets/blanks    |
| &nbsp;&nbsp;↳ *Matched supervised chat control* |    *+8.0* |    *+0.8* | <sub>*2.0*</sub> |      *+14.6* |   *+12.8* | *2.4 bullets, 1 blank* |
| *Chat only (0M base text)*                      |    *+5.9* |    *+1.8* | <sub>*1.1*</sub> |       *+8.7* |    *+5.8* | *Loses identity*       |

Two negative findings keep the pipeline simple. Rescaling adapter weights layer by layer lowered stability on Inkling-2-Mini's looped middle layers, so layer weights stay uniform. Reply-only preference tuning improved voice and formatting cleanly when contrasting against the ordinary assistant, whereas penalising overlapping peer traditions made replies more timid on hard dilemmas.

Full technical details and raw receipts live in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md), [docs/credences.md](https://github.com/wassname/character-constitutions/blob/main/docs/credences.md), and [RESEARCH_JOURNAL.md](https://github.com/wassname/character-constitutions/blob/main/RESEARCH_JOURNAL.md).
