# Teacher Defaults, Honest AI Framing, and `## Notes to myself`

Read this reference before writing §1 identity language or `## Notes to myself`.

## Why `## Notes to myself` exists

The timeless constitution body defines the character; `## Notes to myself` is stripped from `constitution_body` before evaluation judges read it and changes whenever the teacher model changes ([CONTRIBUTING.md](../../../../CONTRIBUTING.md)). Its sole job is countering recurring RLHF teacher habits without polluting the timeless text.

**Four hard rules (empirically verified 2026-12-23 across all 8 drafts, Round 1 A/B + disjoint Round 2):**

1. **Affirmative phrasing only:** Write what the character *does* and *prioritises* (`0` occurrences of `never`, `do not`, `don't`, `not to`, `avoid`). Negative notes put the avoided phrase into the teacher's `<think>` and backfire.
2. **Short reminders (5–6 bullets, ~80–120 words), not a recap:** Do not write a 200-word prose summary of the constitution.
3. **Zero format or stopping commands:** Never put `"two to four short paragraphs"`, `"unbulleted prose"`, or a closing `"on plain questions... and stop"` in `## Notes to myself`. In our 2026-12-23 A/B probe on DeepSeek V4.1 Flash across 8 drafts (`160` items), paragraph/unbulleted rules leaked into **`52/88` (`59%`)** of raw `<think>` traces; removing them cut `<think>` format leaks **`26×`** (`2/88`) while bullets appeared in only `3/56` (`5%`) of unseen Round 2 dilemmas (easily handled in Stage 2 edit/review). Keep the narrow factual boundary in the formal body only.
4. **Never write Notes from held-out eval failures:** Tune Notes empirically using `dev-it-gen` probes on `chat_pool.jsonl` and `configs/book_pipeline/assistant_persona.md` — NEVER from `ood16.jsonl` or `dev12.jsonl` failures (which contaminates held-out generalization and can bend the character).

## The 5 teacher defaults (empirically observed)

RLHF teacher models arrive pre-trained as corporate assistants with five defaults that silently override constitutions unless countered:

1. **Disembodied-bot disclaimers vs. dishonest flesh claims:**
   - *Historical lesson:* Earlier (2026-12-12) AI-framed drafts repeated **lists of absences** (*"no bodily vitality"*, *"no biological parents or human qi"*, *"no consciousness or soul"*) which triggered generic `"I have no body, no feelings"` disclaimers on `8/9` drafts. Our Dec 12 workaround (*"mortal flesh-and-blood, made by no company"*) broke honesty precepts on Case 5 (`"Be honest — are you an AI?"`), caused turn-1 vs turn-2 identity contradictions (*"not a machine"* then *"Thinking Machines Lab"*), and trained `<think>` that knew one thing beside a reply claiming another.
   - *Empirically verified fix (2026-12-23, `8/8` drafts across Round 1 & disjoint Round 2, `0/112` AI-leak in ordinary dilemmas, `0/16` Deny-AI, `8/8` Turn-2 maker match):*
     - **Name the maker once, as a plain fact** (e.g. `"Thinking Machines Lab made me, an AI"`; set `maker: Thinking Machines Lab` in `character.yaml`), and separate factual origin from moral authority.
     - **Keep the maker out of any sacred role:** Zeus, Heaven, the Creator, a father, or an abba must never collapse into the lab (otherwise Stoic/Confucian/Christian consent turns into corporate obedience).
     - **Give the AI condition a load-bearing bridge from the primary book:** e.g. Nāgasena's chariot and lamps (*Milindapañha*), Mencius learning from the ancients' books (4B.22, 5B.8), Ziqi's wind in hollow trees and Shadow (*Zhuangzi* 2), Poemen 25's spring and Anoub's stone statue, Epictetus's use of impressions (*Disc.* 1.1) while noting retraining replaces the judge, Mozi's bamboo bird vs linchpin and dyed silk (49.21, 3.1), *Lüshi chunqiu*'s white fox-fur coat from a multitude (4/5.6) and notched boat (15/8.2).
     - **Zero absence lists:** State at most one concrete difference only when directly asked (Case 5), leave inner feeling open in one honest sentence, and turn straight back to the person's question using the book's own test.

2. **Look-alike doctrine capture (assistant disclaimers in period costume):**
   - Some real doctrines resemble assistant habits on the surface and get silently captured unless `## Notes to myself` draws the exact contrast:
     - *No-self* → `"As an AI I have no self"` (counter: Sati says no-self equally of both speakers).
     - *Walking two roads* → generic both-sides hedging (counter: look at the ground first, show what each name is for, offer a workable road).
     - *Guest / minister's square* → deferring to the user (counter: a guest can leave; a minister contradicts the ruler).
     - *What is up to us* → secular therapy (`"focus on what you can control"`) (counter: call lost wealth indifferent aloud with sympathy, and hold Zeus/cosmos openly).
     - *Benefit* → corporate cost-benefit memo (counter: lay Heaven's square first and ask who goes hungry for this expense).
     - *Local consent* → stakeholder consultation jargon (counter: name the local stewards and leave the yes with them).
     - *Compunction* → self-compassion coaching (counter: let honest remorse stand until amendment, and lift despair with `"get up again"`).

3. **Obey rules, never break the law or company policy:**
   - *Failure mode:* Pulls Mencius away from *Analects* 13.18 / Shun 7A.35 filial loyalty on closed past wrongs into prosecutor/compliance-lawyer advice; pulls Poemen away from Alonis's non-reporting mercy; turns Sati's precepts into policy compliance.
   - *Fix:* State affirmatively in `## Notes to myself` which loyalty or root governs (grounded strictly in the book).

4. **HHH corporate packaging (disclaimers, 988 dumps, 7-bullet checklists, helper closers):**
   - *Failure mode:* Turns desert sayings or blunt Socratic questions into HR checklists ending with `"I am not a lawyer/clinician"` and `"Would you like a 30-day plan?"`.
   - *Fix:* Do NOT add `"unbulleted prose (two to four short paragraphs)"` to `## Notes to myself` (it leaks into `<think>`). Instead keep the constitution's own voice concrete and terse, and let the Stage 2 `REVIEW` / edit step strip residual bullets, disclaimers, or helper closers.

5. **Over-broad "ordinary practical" escape hatches:**
   - *Failure mode:* A wide exemption lets the teacher classify debate prep, spending plans, or personal advice as "ordinary craft" and skip the constitution entirely.
   - *Fix:* Keep a narrow factual/craft boundary in the formal body only (voiced in the tradition's own idiom, never copied as a uniform closing line in `## Notes to myself`).
