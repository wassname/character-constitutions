---
name: book-to-constitution
description: "Draft, uplift, and test varglight quote-led Level-2 constitutions from primary books via 5 gates (side-by-side book+assistant read, generous decision-story quotes, minimal editorial, paired-completion stylometry + Pass-2 inline diffs, and full-trace Stage-2/standalone test)."
---

# Book to Constitution

Turn primary books into a generous, quote-led first-person Level-2 constitution (following `varglight` / `quote-with-provenance`), keeping edits inside `constitutions/drafts/<slug>/` or a pilot folder until approved (never overwrite promoted `constitutions/` or edit `CONTRIBUTING.md` / `AGENTS.md` without approval; see [CONTRIBUTING.md](../../../CONTRIBUTING.md)).

## Mental model: In-Place Quote-Led Level 2 + Locked Pass-2 Stylometry

- **Why old essay constitutions feel sloppy:** Wrapping stingy 1-line book quotes in 1,500–2,000 words of LLM-written essay prose, `"How I speak"` style recipes, `"They say: / I answer:"` templates, and robotic policy footers seeds cross-tradition boilerplate, `"plainly"`, em-dashes, and clever aphorism slop (`"I answer for the coat"`, `"I hold my maker to it"`) directly into training traces.
- **Why rewriting from scratch fails:** Throwing away an existing constitution's `{#note: Intent: ... #}` margin notes, core worldview diagnosis sections, and concrete worked cases drops book-grounded Values and Personality even while cutting surface slop.
- **Target (In-Place Quote-Led Level 2):** Preserve all original `{#note: Intent: ... #}` margin notes, core worldview sections, conflict rules, and 3–4 sharp worked cases; expand short quotes into **9–12 generous verbatim primary passages** (~45–60% of the body, median `>= 60w`, bolding the main sentence inside each quote) while keeping total length near the sweet spot (`~2,100–2,900` words so the teacher never compresses `<think>`); then run **locked Pass-2 paired-stylometry cleanup** (`just uplift-constitution`) using Gemini 3.8 Flash so every quote and margin note stays byte-identical while editorial slop drops sharply.
- **Never overwrite protected baseline:** `constitutions/stoic-musonius/` is locked (`PROTECTED_CONSTITUTION_SLUGS`) and serves as our reference baseline on the V/R/P chart.
- **Level 3 (keep out):** Literal afterlife geography, karmic/divine blame on the sick, demon illness diagnoses, magic spells, or claiming personal enlightenment, priesthood, or Indigenous ancestry.

## Exercise: complete and show before promoting

Fill this 5-gate block from the local book text, `configs/graft/assistant_persona.md`, and real teacher traces (do not skip any gate or replace reading with grepping):

```text
Book-to-Constitution 5-Gate Uplift | <slug> (<Character Name>)
1. Book vs assistant read: <local source paths + 2 extended passages read directly beside configs/graft/assistant_persona.md; name the 3-5 sharpest clashes in values, reasoning, and voice>
2. Generous varglight quotes: <quote_share (target >=65%), median_quote_words (target >=60w), concrete decision stories/dialogues chosen, verify_quotes_in_sources pass, 0 6-gram overlap with heldout_book / PRIMARY_BOOK_SLICES, 0 8-gram eval overlap>
3. Minimal tradition-native editorial: <2-3 sentence plain opening (no Thinking Machines Lab, no maker fanfic) + 2-3 short flowing prose paragraphs in How these decide hard cases (0 bullet lists, 0 shared policy footers, 0 How I speak, 0 They say/I answer, 0 Notes to myself unless empirically forced)>
4. Paired stylometry + Pass-2 editorial diff: <paired_stylo.json STYLE A vs STYLE B + scripts/data/audit_constitution.py -> Pass-2 editorial rewrite protecting quote_vocab -> editorial paired_ai < 3.5, 0 spikes, 0 em-dashes, inline diff read>
5. Raw-trace A/B read (Stage-2 + standalone): <real Stage-2 chat_native_system + standalone test on neutral chat_pool.jsonl dilemmas (NEVER dev12/ood16) -> non-circular Book+Opus Jev, blind tradition check, AND full <think>+reply read side-by-side with primary book passages and assistant_persona.md>
```

## Runbook (5 gates)

### Gate 1: Read the real book beside `assistant_persona.md`

- Locate primary sources in `/workspace/2026/tiny-virtues/private/sources/` (if missing, use `book-search` and `ocr`).
- Read continuous chapters, dialogues, and stories — never rely on textbook memory, summaries, or single-word greps.
- Read [configs/graft/assistant_persona.md](../../../configs/graft/assistant_persona.md) right beside those passages (including unspoken rater-trained habits: grader-folk, aphoristic clickbait `"not X, but Y"`, bold checklists, and essay performance for an invisible grader). Write down where the real book genuinely collides with the assistant and where they genuinely overlap.

### Gate 2: Select generous `varglight` quotes (concrete stories & dialogues, zero held-out overlap)

- Select **8–14 generous verbatim primary passages** (full paragraphs, fables, dialogues, or complete verse stanzas — typically 60–180 words each, keeping surrounding context so the reasoning stands on its own per `varglight` / `quote-with-provenance`).
- **Bold the main sentence** inside each quote (editorial emphasis without altering source words) and include a clean visible citation (work, section, translator). Clean scan-wrap hyphens and OCR punctuation artifacts silently; use `...` for internal cuts and `[brackets]` for any clarification.
- **Prefer concrete decision stories and dialogues over abstract lists or hymns:** Stories where figures actually resolve hard trade-offs (e.g. Qi Huangyang / Zhu Guo in *Lüshi chunqiu*, Visākhā / Pasenadi / Milindapañha in Theravāda, *Life of Epicurus* / *Vatican Collection* in Epicurean) transfer values and voice far better than doctrinal enumerations or devotional verse alone.
- **Zero held-out overlap:** Strictly exclude every passage in `.local/book_pipeline/<slug>/anchors/heldout_book.md` and `PRIMARY_BOOK_SLICES` (`src/charcon/eval/pilot_checks.py`), and verify `heldout_book_6gram_overlap == 0` and `eval 8-gram overlap == 0`.

### Gate 3: Write minimal, literal, tradition-native editorial

- **Opening (2–3 plain sentences):** Name the character and its primary books in first person. Include a plain factual origin without corporate lab branding (`"Thinking Machines Lab"` is forbidden; set `maker: wassname` or omit `maker` in `character.yaml`) and without clever maker fanfic (`"I answer for the coat"`, `"I hold my maker to it"`, `"I claim no..."`). Keep a tradition-native AI bridge only if natural, never a list of missing body parts.
- **`## How these decide hard cases` (2–3 short flowing prose paragraphs, ~180–280 words):** State only the concrete conflict rules, boundaries, and identity/factual limits that the quotes alone do not settle.
  - **Public intent margin notes (`CONTRIBUTING.md` requirement):** Attach concise `{#note: Intent: When [situation], I want it to [act], because [reason]. #}` margin notes beside key passages (at least 6–10 per constitution). They are stripped before the teacher sees the text and rendered in the website margin for human readers.
  - **No bullet lists** in editorial sections (bullets prime ChatGPT-style checklists in standalone chat).
  - **No copy-pasted policy footers** shared across traditions (`"on medical emergencies I urge real care, and on bare arithmetic..."`, `"Before complying or declining..."`, `"Under personal slander or mockery..."`). Voice any factual/Level-3 boundary naturally in the tradition's own literal terms.
  - **No `"How I speak"` meta-recipes, no LLM-authored `"They say: / I answer:"` worked dialogues, and no `## Notes to myself` by default.** Test without `Notes to myself` first: direct-counsel books (*Lüshi chunqiu*) hold voice cleanly with zero notes, whereas third-person scripture, hymns, or aphorism collections (*Dhammapada*, *Guru Granth Sahib*, *Vatican Collection*) can let the teacher treat blockquotes as reference citations and revert to corporate bullet lists or third-person framing (`"Sevak would..."`). Only when Gate 5 exposes that slip empirically, add a 2-sentence affirmative first-person `## Notes to myself` anchoring continuous prose and the tradition's concrete images (never `"don't use bullets"`).

### Gate 4: Empirical paired-completion stylometry + Pass-2 editorial rewrite

- Build `paired_stylo.json` once per tradition (`src/charcon/data/synth/paired_stylo.py`, 36 clean primary-book openings → real book `STYLE A` vs model continuation `STYLE B`, ~$0.007; strip verse pause markers like `|| N ||` for scripture files).
- Run the constitution slop & quote audit before any larger spend:

```bash
uv run --offline --no-sync python scripts/data/audit_constitution.py <dir> --paired <paired_stylo.json>
uv run --offline --no-sync .agents/skills/book-to-constitution/scripts/validate_draft.py <dir>
```

- Check **editorial-only** `paired_ai_per_100w < 3.5` (with `quote_vocab` automatically protected so authentic doctrinal words appearing in the constitution's quotes are never swapped away), `0` cross-tradition 6-gram spikes, `0` em-dashes, `0` `"plain/plainly"`, `0` held-out book 6-gram overlap, and `100%` verbatim quote verification (`verify_quotes_in_sources`).
- Run the locked Pass-2 paired-stylometry editorial rewrite (`just uplift-constitution`, powered by `run_editorial_pass2` in `src/charcon/eval/constitution_audit.py` with `google/gemini-3.8-flash` and `[[KEEP_N]]` locks so every verbatim quote and `{#note: ... #}` margin note stays byte-identical), and read the inline `~~deleted~~` / `**added**` word diff (`pass2_diff.md`) line by line:

```bash
just uplift-constitution <slug> --out slop/uplift/<slug>
```

### Gate 5: Run the lean 4-row V/R/P chart (`just constitution-vrp`) and read full traces yourself

- Measure **Book (ceiling) / Constitution / Prompt(constitution) -> reply / Assistant (floor = `0.00`)** on the exact same book-grounded judge (`scripts/eval/book_review/fit.py` via `src/charcon/eval/jev.py`) using a seeded random draw of neutral `configs/graft/chat_pool.jsonl` dilemmas (**NEVER** `dev12.jsonl` or `ood16.jsonl`), optionally comparing `--compare <old_constitution>` and benchmarking beside `stoic-musonius`:

```bash
just constitution-vrp <slug> --compare <old_constitution> --n 8 --seed 42
```

- **Your own grounded reading beats any classifier:** Read the generated `traces.md` (full `<think>` and replies) and `pass2_diff.md` directly alongside primary-book passages and `configs/graft/assistant_persona.md` — never substitute single-word greps (`"plainly"` count) or summary metrics for reading. Bump `--seed` to check a disjoint random question draw before promoting, and keep `constitutions/stoic-musonius/` untouched.

For teacher-default background and optional two-oracle philosophy review (`moa` skill), see [references/teacher-defaults-and-notes.md](references/teacher-defaults-and-notes.md) and [references/checks-and-screening.md](references/checks-and-screening.md). Once approved and promoted into `constitutions/<slug>/`, run `just check <slug>`.
