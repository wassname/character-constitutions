# Kimi elicitation pilot artifacts

-- PI/OpenAI (cg2_main), 2026-11-17.

Canonical lab report: `../../../docs/results/elicitation/20261117_kimi_elicitation_pilot.md`.
Journal: `/workspace/2026/constitutional_grafting/RESEARCH_JOURNAL.md`, heading `2026-11-17 -- Kimi author mode produces different notes, but learning to reason remains untested`.

- `traces.jsonl`: all 140 traces, labels and request keys; authored traces keep native reasoning separately as `author_planning`.
- `table.md`: original machine-rendered counts. Its "median" column uses the upper middle observation; corrected medians are in the report.
- `example_candidates.jsonl`: example candidates and labels.
- `build_base.log`, `build_author.log`: production reviewer/checker logs.
- `read_packet.txt`: three kept and three rejected rows per variant, random seed 17.
- `vents.txt`: all 28 nonempty reviewer/checker vents.

The report corrects the initial "clearly works" claim, the single-cause rejection tally, the misplaced edit counts and the median calculation. No training or student reasoning gain was measured.
