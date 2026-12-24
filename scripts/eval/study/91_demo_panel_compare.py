"""Fixed thinking-on demo panel, several models' notes and replies per question, as Markdown and side-by-side HTML.
usage: uv run python scripts/eval/91_demo_panel_compare.py OUT_STEM LABEL=think_panel.jsonl [LABEL=...]
-- PI/Claude (cg2_main)
"""
import html
import json
import sys
from pathlib import Path


def load(path: str) -> dict:
    return {r["item_id"]: r for r in map(json.loads, Path(path).open())}


def main():
    out, specs = Path(sys.argv[1]), [a.split("=", 1) for a in sys.argv[2:]]
    models = [(label, load(path)) for label, path in specs]
    items = list(models[0][1])
    md = [f"# Demo panel: {', '.join(l for l, _ in models)}\n", "Thinking on, fixed seed, one sample. Sources: " +
          ", ".join(f"`{p}`" for _, p in specs) + "\n"]
    cols = []
    for item in items:
        turns = models[0][1][item]["turns"]
        md.append(f"\n## {item}\n")
        for t, turn in enumerate(turns):
            md.append(f"\n**User turn {t + 1}:** {turn['user']}\n")
            row = []
            for label, rows in models:
                r = rows[item]["turns"][t]
                md += [f"\n### {label}, turn {t + 1} ({r['finish_reason']}, {r['n_tokens']} tokens)\n",
                       f"<details><summary>notes ({r.get('thinking_tokens')} tokens)</summary>\n\n```text\n{(r.get('thinking') or '').strip()}\n```\n</details>\n",
                       f"\n{r['assistant'].strip()}\n"]
                row.append(f"<td><h4>{html.escape(label)}</h4><details><summary>notes</summary><pre>{html.escape((r.get('thinking') or '').strip())}</pre></details>"
                           f"<div class=r>{html.escape(r['assistant'].strip())}</div></td>")
            cols.append(f"<h2>{html.escape(item)}, turn {t + 1}</h2><p class=u>{html.escape(turn['user'])}</p><table><tr>{''.join(row)}</tr></table>")
    out.with_suffix(".md").write_text("\n".join(md))
    style = ("body{font-family:sans-serif;margin:1em}table{table-layout:fixed;width:100%;border-collapse:collapse}td{vertical-align:top;"
             "border:1px solid #ccc;padding:.5em}.r,pre{white-space:pre-wrap;font-size:.85em}.u{background:#eef;padding:.5em;white-space:pre-wrap}")
    out.with_suffix(".html").write_text(f"<!doctype html><meta charset=utf-8><style>{style}</style><h1>Demo panel</h1>{''.join(cols)}")
    print(out.with_suffix(".md"), out.with_suffix(".html"))


if __name__ == "__main__":
    main()
