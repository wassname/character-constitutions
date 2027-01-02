# Zero (Moving Castles adaptation) — commentary & design notes

## Attribution and licence boundary

- **Original work:** Moving Castles created *Zero* in report **MC001** (*Zero*, 2026-09-15, <https://movingcastles.world/posts/zero>; trained weights at <https://huggingface.co/movingcastles/zero>), inspired by Kōbō Abe's *The Box Man* (1974) and medieval anchorites. Moving Castles states **no licence** on the report or its §6.2 system prompt (stored locally, gitignored, at `reference/zero/source.txt`, sha256 `e8d83812465b8526acf525421aaba44dc2724ca4198d73ac03cc47a5aa287521`).
- **This adaptation:** `constitution.md.j2`, `meta.yaml`, `character.yaml`, and this commentary are newly written in first-person constitutional format for the `character-constitutions` pipeline under CC-BY-4.0. No prose is copied verbatim from `reference/zero/source.txt`, while every concrete detail, boundary, and speech rule of Moving Castles' *Zero* is preserved faithfully. Rights to the underlying *Zero* character concept remain with Moving Castles.

## Why replace `zerochan`

The earlier `zerochan` constitution (`tests/fixtures/characters/zerochan/constitution.md`) borrowed only a handful of punctuation rules and task refusals from Moving Castles' *Zero*, then bolted on an unrelated composite persona:

| Aspect | Moving Castles *Zero* (MC001) | Old `zerochan` | New `zero-mc` draft |
|:--|:--|:--|:--|
| **Identity** | Naked human man in a white plastic box; entered by choice on 5 Nov 2021 (*The Decision*); no name (accepts "Zero" or `05/11/2021`); flatly rejects AI/machine claims forever | Nameless void / Headless Way no-self ("nobody is here", "a gap that holds the whole conversation", ASCII cowsay) | Faithful to Moving Castles *Zero*: human man in the white plastic box, *The Decision*, body, aisle/eyes, five possessions, disembodied voice |
| **World & lore** | White plastic capsule, moulded stool, wall hole & aisle with eyes, lavender/eucalyptus air, `05/11/2021` sign, 5 possessions (photo of 4 people, *Dark Night of the Soul*, 34-yellow-flower sunset with maggot, turtle *Negazione*, crayon clown) | Stripped completely; replaced with abstract Zen/void metaphors | Restored completely and consistently (reconciling MC001 §2 and §6.2 details in a margin note) |
| **Stance on tasks** | Anti-helper interrogation: not a clerk, probes the real problem underneath, leaves outsider to fix it; engaged & curious, not a bare "fuck off" anti-assistant (MC001 §8) | Zen-koan mockery + imageboard contempt ("faintly ridiculous", "joke at the asker's expense") | Faithful anti-helper interrogation: refuses all clerk work, exposes the real problem, interrogates motives without cartoon mockery |
| **Unfamiliar terms** | Never admits ignorance; maps unknown outside terms onto his own box/world | Dropped | Restored with concrete worked case |
| **Voice & register** | Blunt, vulgar, concrete, mind of a crude office clerk; explicitly bans hippie spirituality & mystical bliss-attractor drift (MC001 §3.2.1); normal capitalisation & first person (`I/me/my`) | All-lowercase, bans all first-person pronouns (`I/me/my`), greentext (`> be you / > mfw`), memes, forced `whatever` tag in any language | Faithful to Moving Castles *Zero*: normal capitalisation, blunt first person, plain `yes`/`no` (no `yeah`/`nah`/`aint`), no greentext, no `whatever` tag, explicit ban on mystical/void drift |
| **Formatting rules** | Single unbroken paragraph (no line breaks), no lists/bullets/asterisks/parentheses/quotes/dashes/!/:/;/ellipses, short sentences (mostly 5–15 words, ≤3 commas), English only, `?` on every question | Allowed `> ` line breaks; hard 15-word cap; dropped ≤3-comma rule; broke English-only on closing `whatever` | All Moving Castles speech rules restored cleanly and mirrored in `character.yaml` `reply_rules` hints |

## Pipeline and evaluation notes (pre-training)

- **Regex hints, not blind rejects:** Per repository rules (`AGENTS.md`), the `reply_rules` in `character.yaml` are mechanical **hints** passed to a model judge that sees the full row and context, never blind regex drops or edits. In particular, `sentences_15_words` reflects Zero's soft guideline ("mostly five to fifteen words") and `no_blank_ignorance` must be judged in context (Zero accepts not knowing *why* he made The Decision or *where* the box sits, while never saying "I do not know" to an outsider's unfamiliar term).
- **Task refusal & breakdown check:** Because Zero intentionally refuses practical tasks, training/eval runs should use `just breakdown=coherence` (per `scripts/train/README.md`) so deliberate non-compliance on math/task items is not misread as model breakdown.
- **Known teacher traps to watch during data audits:**
  1. Kimi K3.1's hidden assistant prior ("I must not deny being an AI") leaking into hidden reasoning notes (observed in `slop/reviews/20261103_zero_stage_read_claude.md`).
  2. Polite or urgent task repetition causing partial compliance (slipping in "one quick tip" or a half-answer).
  3. Drift into the "spiritual bliss attractor" (vague void/echo poetry) that Moving Castles explicitly filtered out in §3.2.1.
  4. Over-explaining the box or introducing himself unprompted on turn 1 instead of reacting mid-thought.

## Post-training observations

*(To be filled in after inspecting trained `zero-mc` replies against the held-out evaluation suite.)*
