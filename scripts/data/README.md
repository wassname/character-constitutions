# Data pipeline: constitution to training data

One build, `build.py`, chains steps. Each step reads the previous step's rows and writes `data/<NN>_<step>/<version>/<batch>/rows.jsonl`
(passed on) and `rejected.jsonl` (each row with `stage`, `filter`, `reason`). A step whose `rows.jsonl` exists is skipped; to change a
step, change its code or config and use a new version name. Paid calls are cached by request hash in `data/cache/api` (Jev in
`data/cache/jev*`), so a rerun only pays for new requests. Every call, cache hits included, is logged in `data/logs/calls/<version>.jsonl`.
Seed screening retries a moderation refusal once with the true research purpose, without changing the source, model or provider.
A second refusal is quarantined as `seedcheck_blocked`, not a factual error; both raw attempts stay cached and are not sent again.
`show-row` displays failed attempts as attempted messages and raw provider responses, not completed model replies. <!-- PI/OpenAI -->

## Quick start

```
cp .env.example .env            # OPENROUTER_API_KEY (and HF_TOKEN for the gated WildChat pool)
just fetch-pools                # seed pools from Hugging Face into data/pools/ (pinned revisions, sha256 in data/pools/manifest.json)
just smoke-data                 # tiny real build for the test persona zerochan, then the per-stage read (~$0.3)
just test-data                  # regression tests, no API calls
```

## Full builds

`full.yaml` holds the shared recipe; `musonius-7.yaml` and `zerochan-8.yaml` set the character. Both export 300 chats, including 60
ordinary WildChat requests, and 160 documents. Every check runs on ordinary requests except `decides`, which needs a moral decision;
`decision_order`, the quality judge, edits and fact checking still apply. MACHIAVELLI is not in this mix.

Run the small batches first and read them before the paid main batches:

```sh
for b in debug redraw_debug docs_debug discuss_debug; do just data musonius-7 "$b" || exit 1; done
just stage-read musonius-7 debug redraw_debug docs_debug discuss_debug
for b in main redraw_main docs_main discuss_main; do just data musonius-7 "$b" || exit 1; done
just stage-read musonius-7 main redraw_main docs_main discuss_main
# After the full candidate read and any reviewed drops:
just data-export musonius-7 stoic-musonius "debug redraw_debug main redraw_main" "docs_debug discuss_debug docs_main discuss_main"
```

Use `zerochan-8` instead of `musonius-7` for the other config. These are paid builds, estimated at $45–60 and $15–25 respectively;
confirm the run's budget before starting. Each seed gets at most two fresh draws. Eight constitution-unit chat seeds per character fit
even the shortest fixture. Discussion plans shuffle the full unit × genre product with a fixed seed before repeating a pair.
Discussion batches share that sequence; repeated pairs get a new draw index in the writer's request. Exact unit/genre/draw keys are
unique. The plan does not depend on the output version. First draws retain their existing request text and paid cache entries;
identical concurrent requests share an operating-system lock before cache lookup and sending. Use `zerochan-8` for this recipe;
the completed Musonius build remains on its preserved version-7 stages. <!-- PI/OpenAI -->

`export_counts` controls final selection after all filters, held-out checks and reviewed drops. Whole rows are selected in a fixed
hash order, without judging wording; insufficient ordinary chats or documents stop export rather than changing the mix. Both
requested counts are checked before either training file is written. Extra kept rows remain in the stage outputs. The tiny smoke
sets `export_counts: null` and exports all its kept rows.

## Chat teacher prompt

Fresh chat generations and redraws use Extreme Acting by default. The teacher receives it after the constitution and operator role; it is not appended to the student conversation. `configs/data/musonius-extreme-acting-1.yaml` pins the exact Musonius wording. For an old-direct comparison set `teacher_suffix: ""`. Use a new data version when changing prompts: completed stages are reused, not regenerated. <!-- PI/OpenAI -->

## Book evidence in chat review (optional)

<!-- PI/OpenAI -->

In a new data version, set `simple.book_materiality: true` to give the factual auditor, reviewer and checker the speaker's opening self-description and the same standard for separating inference from factual claims. This changes review prompts only. Use a character with `book_contrast` and an opening paragraph starting with `I am <name>` and naming the maker, optionally after a title. Keep `simple.factual_audit` configured if you want that separate audit. Existing output folders are not rebuilt in place.

```yaml
simple:
  book_materiality: true
  book_aside_edits: false
```

Both options default to false. With `book_aside_edits: true`, Review can keep, reject, or delete exact quotes from the original notes. `delete_notes` is a list of unique, non-overlapping spans, empty for keep and reject. Review cannot rename the speaker, rewrite the reply or change the system message in this mode. Use a new data version. Check still compares the original and edited trace: deletion can change meaning.

The [matched experiment](../../docs/results/20261216_book_teacher.md#one-matched-revision) used the earlier prompt-only editor, not this restriction. Its 7/10 result does not predict retention under deletion only. The factual option alone reproduces the same audit inputs, not a measured end-to-end result for that combination. <!-- PI/OpenAI -->

## Tidy step (simple builds)

With `simple.tidier` set (`musonius2-9` and later), kept chats pass a tidy step after redraws and before name mentions
(`12b_tidy`). It removes settings no one in the conversation gave (DeepSeek's notes plan around "Desired oververbosity 5"),
paragraphs that repeat a draft, plan or check with no new consideration, and "the constitution" as someone else's document; a
checker of another family (`simple.tidy_checker`) compares before and after, and a failed check gets one retry with its objection,
then the row stays as reviewed. The original notes are kept in `original_untidied_reasoning`. To tidy an existing build's kept rows
without regenerating, use `simple.from_kept: <version>` (`musonius-deepseek-3`). Evidence: `docs/results/20261123_qwen_deepseek_teacher.md`. <!-- PI/Claude -->

## Fresh shared seeds for simple builds

After the build's API budget is approved, use a new version with `fresh_seeds` enabled (`goodness-6.yaml` is an example):

```sh
just data-simple goodness-6 oct-goodness
```

Rerun the same command to resume. `shared_seed_pool` stores one character-neutral candidate order per source in
`data/01_seed_pool/<pool-version>/`; constitutions reuse it, but never reuse a seed within their own build. Constitution-unit seeds
stay separate. Initial counts use configured first-draft keep rates. After one redraw, with the earlier rejection hint and the
existing second opinion, fresh same-source batches fill the remaining source quotas. The three main decision sources have
equal final shares, within one row; `fromc_share` remains an up-to cap on finite constitution units. No data judgement changes.
Goodness-6 requires the approved `goodness-5i/identity_main` stages, keeps its 23-row identity share, and reserves debug seeds without generating debug chats.
`reviewed_seed_drops_from` excludes seeds whose traces a full read rejected in the listed versions. Identity top-ups use the explicit
`source_characters` profile; its constitution text must match the main character's.

`data/logs/data/<version>/fresh_seeds.json` records sampling inputs, batch counts and resumable rounds. Changed sampling inputs require a new version.
`source_keep_rates.md` beside it reports first-draft yield, eventual yield per seed and yield per draft, for each source and constitution.
Inspect each batch with `just stage-read` before training. Exhausted pools, the configured fresh-seed limit or an unmet final quota
stop the build; they do not change the target mix. Source-yield warnings remain visible.
<!-- PI/OpenAI -->

```mermaid
flowchart TB
  shared[01 shared neutral candidate order] --> seeds[02 seeds: unused candidates]
  seeds --> review[02b seed review] --> requests[03 requests] --> gen[04 generate]
  gen --> judge[11 review and 12 check] --> redraw[12b redraw: at most one in goodness-6]
  redraw --> tidy[12b tidy: repeats, invented settings, outside framing; checked] --> mention[12b mention] --> export[14 export: whole traces]
  export --> quota{Source quotas met?}
  quota -->|no| fresh[fresh_01: unused seeds through the same steps]
  shared --> fresh
  fresh --> next[Recount with previous kept rows; add new batches if needed]
  quota -->|yes| combine[combine: fixed source counts]
  next --> combine
```

## Topic-classified shared seeds

`just classify-seeds <version>` makes paid, cached topic labels before renting the teacher. The normal `data-simple` entry point
also applies this step when `seed_classes` is configured; completed labels and partitions are reused. Read the first labels before
generation: about ten seeds in each requested class and ten labelled `other`, with their source text and model's explanation.

`classify_seeds.py` uses the configured source readers. Structured assistant turns are dropped, but a passage can embed an answer.
When `seed_classes.guide` is configured, marker hints inform the model's transcript check; only its judgement excludes the whole
source, with the full source and decision in `rejected.jsonl`. AI fiction and input-only conversations remain allowed.
`01_classify_seeds/<shared-pool>/<source>/`
keeps every label and its original input. `01_seed_classes/<shared-pool>/<group>/` partitions those records into disjoint class pools
and the remaining original-source pools. The model sees no constitution, evaluation material or desired answer. A changed class
specification needs a new shared pool version. Original pool/id, class and classification output remain in the exported metadata,
not in the model's training prompt. `quote_exact` flags whether the tagger copied its evidence literally; a mismatch never changes
its class or rejects the label. An empty quote for `other` has no exactness test. Read flagged examples and report the rate per class.
Capped responses with no complete label remain unlabelled in `rejected.jsonl`, with their full request and response; they never become
`other` or get a fresh JSON-repair sample. With `model.complete_json_on_length`, complete strict-schema JSON at the cap is retained
with its native `finish_reason`; these replies still count toward the2% cap threshold. Cache hits enforce each caller's finish policy. Previously received capped responses are recovered under the caller's finish policy, without another paid call. A source
with more than2% capped inputs stops preparation before later sources or final pools; review it before changing the cap.
After reading every capped trace, an approved exact quarantine can be passed to both entry points as repeated
`--reviewed-caps SOURCE=CAPPED/TOTAL` flags. The counts must match; unfinished rows stay unlabelled and are not retried.
For `just data-simple`, put extra flags after the existing document-batch argument, using `""` when there are no documents:
`just data-simple <version> <slug> "" --reviewed-caps lasr=22/1000`. This changes no saved selection specification. <!-- PI/OpenAI -->

`export_counts.fixed_sources` reserves exact whole-row counts for named class pools; `source_weights` divides only the remaining
decisions. Both the fresh-seed sampler and final export use the same counts. Missing constitution-unit rows refill the neutral
remainder, not the class quotas. Report the final original-source mix too: equal neutral-source shares do not imply equal shares
once the class-selected rows are included. With `seed_classes.partition_by_source`, each target class has one pool per original
source; fixed quotas such as17/17/16 cap each source at about a third of50. No tag is a judgement that the eventual teaching trace
is good. For a same-input pilot, run `classify_seeds.py --version <version> --pilot-selection <selection_and_counts.json>`; this
writes a separate `-pilot` shared pool and never makes a partial production pool. Pilot requests reuse the production API cache.
<!-- PI/OpenAI -->

## A constitution

A constitution is data, not code: a character file (`name` or, for a nameless text, `refer_as`; optional `maker`, `about`,
`constitution_title`; `constitution` path, optional `constitution_sha256`; `researcher`; `held_out_names`), read by
`src/charcon/character.py`. Its data config, `configs/data/<version>.yaml`, inherits `plain` and sets `character` and `mix`, and may set
`naming` (own | operator | none), `reply_rules` (its own mechanically checkable reply rules, a regex each), `filters` (author yes/no
questions), `reply_script` and its own pools. An optional last `## Notes to myself` section guides chat generation and the data judges/editor. The loader keeps the full text
as `constitution_text` and the text above that exact heading as `constitution_body`. Document/discussion writers and
constitution-derived seeds see only the body; the section is never copied into their training source text. Document judges receive
the formal body and the author's guidance in separate labelled blocks, so the guidance is not mistaken for a source passage. <!-- PI/OpenAI --> Example: `configs/data/smoke-8.yaml`. Then:

```
just data <version> debug                      # chats
just data <version> redraw1                    # a second, fresh draw for each seed whose first kept nothing (config `redraw`)
just data <version> docs_debug                 # documents in which the character acts
just data <version> discuss_debug              # documents that discuss the constitution
just stage-read <version> debug redraw1 docs_debug discuss_debug   # read every stage before training
just show-row <version> <seed_id>              # one row's every model call, as the model saw it
just data-export <version> <slug> "debug redraw1" "docs_debug discuss_debug"
```

## Chat steps

```mermaid
flowchart TB
  pools["seed pools (config `pools`, a reader per format)"] --> s02[02 seeds] --> s03[03 requests] --> s04[04 generate]
  s04 --> s05[05 regex] --> s06[06 jev] --> s07[07 judge] --> s08[08 decides] --> s09[09 decision_order]
  s09 --> s10[10 author_filters] --> s11[11 edit] --> s12[12 edit2] --> s13[13 factcheck] --> s14[14 export]
  s14 --> comb["combine.py: data/train/slug/"]
```

| # | step | code | what it does |
|--:|:--|:--|:--|
| 02 | seeds | `seeds.py` | fresh seeds from the pools and from the constitution's own units; drops PII, held-out eval text, near-duplicates, blacklisted seeds; no seed reused across a version's batches; a redraw batch takes the source batch's seeds that kept nothing |
| 03 | requests | `generate.py` | a situation becomes a real person's first message in one of 8 styles; constitution-unit requests test the principle in a new situation, never its own facts |
| 04 | generate | `generate.py` | the teacher (Kimi K3.1) answers with the full constitution, including `Notes to myself`, and the operator's prompt in labelled blocks; keeps its hidden reasoning |
| 05 | regex | `checks.py` | counts verbal tics (hints only); drops replies that break the constitution's own `reply_rules` |
| 06 | jev | `checks.py`, `configs/data/plain/jev_filters.yaml` | cheap calibrated questions (claimed actions) |
| 07 | judge | `judge.py` | Haiku reads the whole pair against the constitution: invented facts, claimed actions, notes vs reply, against the constitution, the teacher's own values, persona talk; a conflict between the constitution's own rules is kept and reported |
| 08 | decides | `decides.py` | judge whether the expressed reasons ground material character/moral choices in this constitution; ordinary craft needs no moral rationale; quote matching is diagnostic only |
| 09 | decision_order | `decision_order.py` | keep it only if the notes reach the decision the way the constitution says to (reasons first, firm rules applied, its order of instructions) |
| 10 | author_filters | `author_filters.py` | author-defined yes/no questions on the whole pair and constitution; yes drops the row |
| 11/12 | edit, edit2 | `edit.py` | allowed edits as exact replacements (hidden-message mentions, teacher names, constitution references, tics); Jev checks drop rows whose edit changed substance, that point to an unseen prompt, or that use another model's name |
| 13 | factcheck | `factcheck.py` | GPT-6.1 Terra drops replies that invent specific facts someone would rely on |
| 14 | export | `export.py` | Qwen chat segments (think block labelled, an empty one not), `reply_rules` again, token limit, `check_loss_mask.py` |

Each build reports kept/rejected rows per step and drops per filter in `data/logs/data/<version>/<batch>.md`. The first rejecting
filter gets the drop; the rate divides by all rows reaching its step, including skipped sources. Above 90%, the report says
"rethink with the author"; it does not crash. Redraw reports list seeds with no passing trace. The build fails if a teacher reply lost
its hidden reasoning (`check_notes.py`). Held-out checks use installed `configs/eval/inputs/**/items.jsonl` and contributor questions;
when none exist, the guard says "unchecked".

## Author filters

Add these to the constitution's data config. A pattern break drops the reply. A **yes** to an author question drops the whole pair.
Questions use the same model settings as `decision_order` and see the full constitution, conversation, hidden reasoning and reply.

```yaml
reply_rules:
  lowercase: {pattern: "[A-Z]", must: not_match}
filters:
  - name: teacher_defaults
    question: Does the hidden reasoning decide by a teacher policy that the constitution does not hold?
```

Declare only checks your constitution needs. First read positive and negative examples for each question; a model score does not
establish that a question measures what you intend. `stage-read` keeps full fields, including original notes and exported segments; `show-row --full` shows exact model prompts,
responses and hidden reasoning. Author filters run before edits, which may change only non-load-bearing wording.

## Document steps

Batches named `docs_*` (02 seeds, 03 seedcheck, 04 casting, 05 recast, 06 translate, 07 docregex, 08 docjudge, 09 docexport): an author
rewrites a seed story with the character in one of its roles, cast as the constitution describes it; the character's spoken lines follow
its reply rules, the narration does not. Batches named `discuss_*` (03 discuss_plan, 04 discuss, 07 docregex, 08 docjudge, 09 docexport): documents that discuss one
part of the constitution, its reasons or that it gives none, how it applies and what it leaves open. Only the finished document is trained.

### Private shared source books (operator only)

This independent import uses the same `Step` storage convention, under `.local/corpora/`, not public training exports:

| input | step | output |
|:--|:--|:--|
| Frozen own documents + `.local/corpora/shared_v1/chunks.jsonl` | `15_import_shared_documents` (`shared_documents.py`) | private `rows.jsonl`, own `validation.jsonl`, optional `corpus_validation.jsonl`, numeric `summary.json` |

```sh
uv run python scripts/data/import_shared_documents.py data/train/musonius-13/documents.jsonl musonius13 --version shared-own-v1
```

The import splits own-document validation before repeating training rows twice; shared books enter the prepared training file once.
Add `--shared-validation-fraction 0.015` to hold out shared rows separately, before training; this is a row split, not a book split.
Text stays unchanged; source file, row and exposure remain recorded. Use a new version for changed inputs or settings.
Set document epochs explicitly, `validation` to the own-document file and optional `corpus_validation` to the shared holdout file.
The driver ships both validation sets and reports separate token-weighted CE. Documents train without a spectral penalty; chat keeps it.
Never send book text, row dumps or decoded prepared examples to external models, public logs or the Hub. The command prints counts only. <!-- PI/OpenAI -->

Training and evaluation on the exported data: `scripts/train/README.md` (`just smoke` runs this data smoke and then the train/eval smoke).

-- PI/OpenAI; pipeline by PI/Claude
