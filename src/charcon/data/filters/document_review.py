"""Completion and exact edits for the plain-text document pipeline. — PI/OpenAI"""


def ready_for_review(row: dict) -> bool:
    # The factual and constitutional readers check for unfinished prose even after a normal stop.
    return row['gen_meta']['finish_reason'] == 'stop' and bool(row['doc'].strip())


def _speaker_labels(text: str, find: str, replace: str) -> bool:
    if find != f'**{replace}**' or not replace.endswith(':') or not replace[:-1].isalpha():
        return False
    lines = [line for line in text.splitlines() if find in line]
    return len(lines) == text.count(find) and all(
        line.startswith(find + ' ') and line[len(find):].strip() for line in lines
    )


def apply_verified_edits(
    doc: str, rlhf: dict, ground: dict, *, genre: str | None = None,
) -> tuple[str, list[dict], str | None]:
    """Only the editor may request an edit. Repeated text requires an unambiguous formatting change."""
    edits = []
    if rlhf.get('verdict') == 'EDIT':
        for leak in rlhf.get('leaks') or []:
            if leak.get('where') == 'doc' and leak.get('action') in ('DELETE', 'EDIT') and leak.get('quote'):
                repl = '' if leak['action'] == 'DELETE' else str(leak.get('replace', ''))
                edits.append(('rlhf_edit', leak['quote'], repl))
    if ground.get('verdict') == 'EDIT':
        for edit in ground.get('edits') or []:
            if isinstance(edit, dict) and edit.get('find'):
                edits.append(('ground_edit', edit['find'], edit.get('replace', '')))

    cur = doc
    applied = []
    for src, find, repl in edits:
        count = cur.count(find)
        if not count:
            if src == 'ground_edit' and find in doc and (not repl or repl in cur):
                continue
            return cur, applied, f'{src}:substring_not_found'
        change = {'source': src, 'find': find, 'replace': repl}
        if count > 1:
            if not (src == 'ground_edit' and genre == 'plain_prose_dialogue' and _speaker_labels(cur, find, repl)):
                return cur, applied, f'{src}:substring_ambiguous'
            change['occurrences'] = count
        cur = cur.replace(find, repl, count)
        applied.append(change)

    orig_words, new_words = len(doc.split()), len(cur.split())
    if not new_words:
        return cur, applied, 'too_short_after_edit'
    if abs(orig_words - new_words) > 0.25 * orig_words:
        return cur, applied, 'edit_delta_gt_25pct'
    return cur, applied, None
