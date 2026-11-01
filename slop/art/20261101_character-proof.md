# Robot line-art proof

User brief (spelling corrected): “minimal. humble. black and white”; “only have one character”; “thumbnail-proof”; “generated image not SVG”; “you would need to check quality.”

Reference: https://github.com/wassname/w2schar-mini/raw/main/writeup/assets/w2schar_labeled.png

## Review

Preview: http://localhost:8084/

Three generated PNGs, each 1024 × 1024. Same robot, different pose and prop. Drafts only; full generation and website integration await the user's style choice. No public upload, push or deployment performed.

- Stoic: standing robot beside a column.
- Buddhist: seated robot cupping a plain bowl.
- Rules: standing robot holding a checklist.

PI/Sol visually inspected all three originals and the 200 px / 96 px contact sheet. At 200 px, the robot, poses and props are clear. At 96 px, the fine face and hand details weaken. The column suggests a Greek/classical theme rather than identifying Stoicism by itself. The bowl and seated pose suggest meditation rather than identifying all Buddhist traditions. Keep written tradition labels.

Fresh-context visual review completed. Reviewer received an unlabeled A/B/C contact sheet first, then the original reference, without generator prompts or tradition labels. Its verdict:

> “A is usable as a draft, not polished final art. B needs regeneration for leg clarity; C needs revision of the page grip. This sheet is not a sufficient quality baseline for a larger batch.”

> “One most effective revision: redraw with a simplified, higher-contrast thumbnail line hierarchy—strong outer contours and black joint accents, substantially fewer internal hand/limb strokes—then judge the actual 96px render.”

Source: `/home/code/.pi/agent/sessions/--workspace-2026-character-constitutions--/subagent-artifacts/outputs/96b44215-3837-4e12-bd3d-d32c23fe0c3d/reviews/character-proof-visual.md` (independent visual judgment, not a measured user study).

Disposition: accepted. Generated one stronger-line Stoic revision for side-by-side comparison within the original $1 proof budget. PI/Sol ingested the full revision and actual 200 px / 96 px comparison. The face and outlines are clearer at 96 px. The larger head, mitten hands and heavy outlines make it more cartoon-like and less like a technical drawing. This is a style choice for the user, not a proven aesthetic improvement. A second fresh-context reviewer inspected the revision and comparison and agreed:

> “A real improvement in contrast and silhouette recognition: head, torso panel, legs, and pedestal remain more immediately legible. This is not an unqualified aesthetic improvement.”

> “Usable as a candidate for human approval, particularly if thumbnail clarity outranks technical-drawing delicacy.”

It also flagged black blobs at the heavier knee/elbow junctions and ambiguity where the ear and antenna overlap. Source: `/home/code/.pi/agent/sessions/--workspace-2026-character-constitutions--/subagent-artifacts/outputs/6d96255a-e5ac-4f5e-a654-5e20b3643153/reviews/character-proof-revision.md` (independent visual judgment). Disposition: accept the thumbnail improvement and the aesthetic tradeoff; no automatic approval. Full batch remains paused.

## Cost and provenance

Model: `openai/gpt-image-2`, high quality, through OpenRouter, pinned to OpenAI with provider fallback disabled. Existing configured Pi credential used without printing or copying it. No new credential needed.

Actual image API charges, USD:

- Stoic: $0.223379.
- Buddhist: $0.231701.
- Rules: $0.231791.
- First three: $0.686871.
- Heavier-line Stoic revision: $0.220777.
- Total: $0.907648 (under the stated $1 proof budget).

At the observed first-batch average, 17 images would cost about $3.89 before retries and independent review. This is an estimate, not a quote. Generation used the reference image for Stoic; Buddhist and Rules used both Stoic and the original reference for character consistency.

Outputs, prompts, sanitized request bodies and API usage receipts: `/workspace/2026/character-constitutions/.local/character-proof/`.

- `contact-sheet.png`: labeled, with actual 200 px / 96 px images.
- `blind-sheet.png`: same sizes, A/B/C only, for independent recognition review.
- `revision-comparison.png`: original versus heavier-line Stoic at 200 px / 96 px.
- `stoic-bold.png`: unchanged heavier-line revision, 1024 × 1024.
- `{stoic,buddhist,rules}.png`: full-resolution originals, unchanged.
- `*.receipt.json`: usage, charged cost, model, timestamp and source URL; no base64 payload or credentials.

Scripts:

- `/workspace/2026/character-constitutions/scripts/scratch/generate_character_proof.mjs`: paid generation; rerunning incurs charges.
- `/workspace/2026/character-constitutions/scripts/scratch/refine_character_proof.mjs`: one paid thumbnail revision; rerunning incurs charges.
- `/workspace/2026/character-constitutions/scripts/scratch/render_character_proof.mjs --refinement`: local thumbnail/contact-sheet/comparison/HTML rendering; no paid API call.

`node --check` passed for all three scripts. Preview returned HTTP 200.

## Next decision

User chooses between the delicate original and the heavier revision before full generation. A middle-weight treatment is plausible, but has not been generated or approved. The original samples are drafts, not a final quality baseline. Do not invent culturally restricted Aboriginal Australian or Indigenous motifs. Select any such representation with the user or a relevant contributor.

Integration owner: `cg_collab2`; no changes made to `scripts/build_site.py` or `scripts/style.css`. Approved images can later move to `assets/characters/<tradition-slug>.png`.

-- PI/Sol
