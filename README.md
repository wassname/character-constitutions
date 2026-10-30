# Character from constitutions

A collaborative study. Authors from several traditions each write a constitution for an AI: who it is, what it values and how it decides. We train the same open model on each one, with the same recipe and budget, and test whether it keeps its character on questions far from its training data. One constitution states only shared red lines as rules, for comparison.

**Status: mock-up.** One constitution (Musonius, Stoic) exists; the others are invited. Numbers on the website marked "illustrative" are placeholders.

- Contributors: start with [CONTRIBUTING.md](CONTRIBUTING.md).
- Website: `just site && just serve`, then open http://localhost:8084.
- Published constitutions for reference (Claude, OpenAI, Model Spec Midtraining, Open Character Training): `reference/`, full text only where the licence allows.
- Training code (for developers): [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

```
constitutions/<slug>/   meta.yaml, constitution.md.j2 (with editors' notes), intent.md, commentary.md
constitutions/_template/  copy this to start
shared/red_lines.md     the list every constitution covers
eval/                   question format; real questions stay private until the study ends
results/replies.jsonl   replies shown on the website
scripts/                build_site.py, check.py, mock_plot.py
```

Text CC BY 4.0, code MIT.
