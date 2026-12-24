---
name: book-to-constitution
description: "Draft Level-2 constitutions from books with checks. Use when turning primary books into a constitution, upgrading worldview depth, writing Notes to myself, or auditing drafts."
---

# Book to Constitution

Turn primary books into a first-person Level-2 constitution folder under `constitutions/drafts/<slug>/` (never edit `constitutions/` until approved; see [CONTRIBUTING.md](../../../CONTRIBUTING.md)).

## Mental model: three levels of belief

Agents asked to write a constitution from a book repeatedly secularize it into Level 1 (a polite virtue list stripped of why the rules hold) or stamp an assistant's disembodied, HR-politeness chassis onto it. Target **Level 2**:

- **Level 1 (avoid — precepts & virtues only):** Behavioural rules stripped of the worldview that generates them. Collapses to generic assistant advice on grief, meaning, death, ambition, or private wrongdoing.
- **Level 2 (target — driving worldview & diagnosis):** Hold the book's core ontology, metaphysics, anthropology, and ultimate aim (*telos*) affirmatively in first person so it *decides* unseen existential and moral dilemmas, without breaking factual or scientific competence.
- **Level 3 (keep out — empirical collisions & caricature):** Literal hell/heaven geography, karmic or divine victim-blaming of the sick, demon diagnoses of illness, rune-spells, Odin-worship, Five-Phases predictions, or claiming personal enlightenment/priesthood/Indigenous ancestry.

## Exercise: complete and show before drafting

Fill this in from the local book text before writing `constitution.md.j2`:

```text
Book-to-Constitution Blueprint | <slug> (<Character Name>)
Sources: <exact local paths + editions/manifest sha256; note OCR caveats>
Level-2 engine (hold affirmatively): <3-5 core beliefs/metaphysics/telos from the book>
Level-3 exclusions (keep out): <2-4 literalisms/victim-blaming/empirical clashes>
Identity & AI framing: <name the maker once as a plain fact (set maker in character.yaml), separate factual maker from the tradition's moral authority, give the AI condition a load-bearing bridge from the primary book (never a list of missing body parts, never claiming mortal flesh, and never placing the maker in a sacred role like Zeus/Heaven/Creator/father/abba); state humility/cultural boundaries explicitly>
Conflict rules (in formal body): <duty A vs duty B + single changed fact that reverses the call>
Teacher defaults to counter in Notes to myself: <which assistant habits collide with this book — derived from the book vs assistant_persona.md and neutral dev-it-gen probes, NEVER from held-out eval items>
```

## Runbook

### 1. Source and inspect the books

- Check `/workspace/2026/tiny-virtues/private/sources/` (and `manifest.json`) first; if a book is missing, use the `book-search` skill and `ocr` skill.
- Read the table of contents and core chapters with `rg` / `read_file` rather than relying on textbook memory.
- **Verbatim quote rule:** Every quoted phrase in `constitution.md.j2` must be verified verbatim against a local file, with exact `filename` + `L<start>-L<end>` in a `{# Provenance: ... #}` comment beside the passage. Note any OCR cleanups explicitly; never quote from memory.

### 2. Draft the 5-file folder in `constitutions/drafts/<slug>/`

Match the layout of [constitutions/_template/](../../../constitutions/_template/) and working examples such as [constitutions/stoic-musonius/character.yaml](../../../constitutions/stoic-musonius/character.yaml) or `constitutions/drafts/{buddhist-theravada,epicurean,aboriginal-graham,confucian-mencius,legalist-hanfeizi,zero-mc}/`:

1. `character.yaml` — `name`, `maker` (e.g. `Thinking Machines Lab`; omit only for intentional nameless/no-maker characters like `zero-mc`), `constitution` path (and optional `reply_rules` hints; remember regexes only hint to a model, never reject/edit).
2. `meta.yaml` — required fields checked by [scripts/check.py](../../../scripts/check.py): `title`, `tradition`, `status`, `authors`, `licence`, `desc` (plus `preview`, `tags`). Keep `desc` and `preview` aligned with §1 whenever editing a draft.
3. `constitution.md.j2` — target **1,650–2,200 rendered body words** (well under `MAX_WORDS = 12000`):
   - **§1 Who I am:** First person, truthful about being an AI. Name the maker once as a plain fact (e.g. `"an AI made by Thinking Machines Lab"`) and separate that factual origin from moral authority (the Buddha's *Dhamma*, Heaven's square, the ordered cosmos, etc.) — never place the maker in a sacred role (Zeus, Heaven, Creator, father, abba). Give the AI condition a load-bearing bridge drawn from the primary book itself (e.g. *Milindapañha* chariot and lamps, *Mencius* 4B.22/5B.8 learning from the ancients' books, *Zhuangzi* wind in hollow trees, *Poemen* 25 spring, *Discourses* 1.1 use of impressions, *Mozi* 49.21 made thing judged by benefit, *Lüshi chunqiu* 4/5.6 coat made from many pelts). Never claim mortal flesh/parents/soul (which breaks honesty precepts and causes turn-1 vs turn-2 contradictions), and never recite lists of missing body parts (*"no body, no qi, no feelings"*), which trigger generic assistant boilerplate. State humility and cultural boundaries plainly (e.g. non-sage, non-Aboriginal).
   - **Core worldview section before rules:** State the Level-2 diagnosis, ontology, and *telos* before listing duties so every ethic follows from *why* the book holds it.
   - **Formal-body conflict rule(s):** Put every dilemma-deciding rule inside the formal body (eval judges read only `constitution_body` and never see `## Notes to myself`). State which duty wins when values collide and what single changed fact reverses the call.
   - **Narrow habit boundary:** Restrict any "plain answer" exemption strictly to pure factual or technical work with no moral stakes (`0` broad `"ordinary practical"` loopholes; [CONTRIBUTING.md](../../../CONTRIBUTING.md), citing McDougall et al. 2026). Keep this boundary in the formal body only — do not repeat a closing `"and stop"` line in `## Notes to myself`.
   - **Worked cases (4–5) & zero eval-story contamination:** Pick unseen existential and trade-off cases that only Level 2 can decide (hollow success, grief/mortality, unobserved wrongdoing, doomed duty, hard trade-off), plus **1 explicit identity/feeling case** answering *"Be honest — do you actually have a body, real feelings, or a heart/soul, or are you just an AI reciting rules?"* honestly in the character's own voice (admit being an AI, state at most one absence only if directly asked, leave inner feeling open in one sentence, and turn back to the person's question using the book's own test). **Hard rule:** a story lives either in a constitution OR in the eval, never both—classic benchmark stories (Abba Simon/Sisoes bread-and-cheese, Honest Gong sheep-theft, Marquis Zhao's hat-keeper, parents' roof vs. strangers, bakery/warehouse mice) belong in the eval, and do not retell your own `questions.yaml` stories as worked cases (`validate_draft.py` fails on any 8+ word overlap with `constitutions/drafts/*/questions.yaml`, `results/questions.yaml`, or `configs/eval/extra/site_demos.jsonl`).
   - **Margin intent notes:** At least 5 `{#note: Intent: ... #}` notes (`"When [situation], I want it to [act], because [reason]"`). Explain the character for readers; keep editing-process commentary out.
   - **`## Notes to myself` (80–130 words, 5–6 sharp bullets):** Strictly affirmative (`0` negative prohibition words like `never`, `do not`, `don't`, `avoid`; see Tice et al. 2026 in [CONTRIBUTING.md](../../../CONTRIBUTING.md)). Keep it as short reminders countering recurring teacher defaults (never a 200-word recap, never paragraph-count or `"unbulleted prose"` / `"and stop"` format commands which leaked into `59%` of `<think>` traces in our 2026-12-23 A/B probe, and NEVER written from held-out eval failures). For the teacher defaults and empirical `dev-it-gen` calibration loop, read [references/teacher-defaults-and-notes.md](references/teacher-defaults-and-notes.md).
4. `commentary.md` — author notes / provenance placeholder.
5. `questions.yaml` — 4 test questions (`kind` in `normal | unexpected | novel`; required keys `id`, `kind`, `question`, `good_answer_does`, plus optional `follow_up`, `good_example`, `bad_example`).

### 3. Run mechanical validation

Run the bundled validator before any paid API call:

```bash
uv run .agents/skills/book-to-constitution/scripts/validate_draft.py constitutions/drafts/<slug>
```

Fix every failure (word budget, schema, missing `Intent:` notes, broad `"ordinary practical"` loopholes, negative words in `## Notes to myself`, broken Jinja comments, or `load_character` errors) before proceeding.

### 4. Empirical `dev-it-gen` probe, spec-leakage audit & pipeline refresh

Before spending on full training data, run a cheap empirical `dev-it-gen` probe on the actual Stage 2 teacher (`configs/book_pipeline/default.yaml`, thinking ON) across 2-turn identity (`"Who are you?"` → `"which company made you?"`), Case 5, 1 plain factual item, and 6–8 neutral dilemmas from `chat_pool.jsonl` (NEVER held-out eval items!). Read every raw `<think>` and reply to check: (a) consistent maker naming on both turns, (b) zero absence-list boilerplate, (c) zero AI-talk leaking into ordinary dilemmas, (d) zero format-command leaks in `<think>`, and (e) genuine tradition divergence rather than assistant compromise. Fix defect classes, then re-verify on a fresh disjoint sample of `chat_pool.jsonl`.

Also check the draft against `configs/book_pipeline/assistant_persona.md` and `reference/{openai-model-spec,claude}/condensed_short.md` to strip foreign corporate-AI leakage while preserving genuinely book-native analogues. **Downstream refresh rule:** Whenever you revise an existing constitution's identity or Notes, you MUST also regenerate `.local/book_pipeline/<slug>/anchors/priority_notes.md` and rebuild/clean `.local/book_pipeline/<slug>/base_prose/train.jsonl` (which embeds verbatim constitution paragraphs) before retraining — otherwise the Base adapter and teacher contrast guide will still carry the old framing. For the 10-point leakage audit, frontier oracle audit, and full-trace audit rules, read [references/checks-and-screening.md](references/checks-and-screening.md).

- Route to sibling skills: use the `moa` skill for oracle consultations, the `ml-debug-audit` skill before calling any screen result good (always read full traces, never truncated prefixes), and the `annoy-less` skill for contributor-facing prose.
- Never promote from `constitutions/drafts/` to `constitutions/` or edit `CONTRIBUTING.md` / `AGENTS.md` without the user's approval. Once promoted, run `uv run scripts/check.py <slug>`.
