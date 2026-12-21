"""Chat recipe. Model names refer to roles in configs/data/<version>.yaml."""
from .export import Export
from .filters.plain import plain_pipeline
from .generate import Generate, Requests, REQUEST_PROMPT, teacher_messages
from .inputs.seeds import Seeds
from .pipe import Pipe
from .teach import (
    ASIDE_REVIEW, CHECK, MENTION_CHECK, REVIEW, SEED_REVIEW, TIDY, TIDY_CHECK,
    Check, FromGenerated, FromKept, Mention, Redraw, Review, SeedReview, Tidy,
)


def pipeline(config: dict) -> Pipe:
    recipe = config.get('simple', {})
    if recipe is None:
        raise ValueError(f"{config['version']}: selection only; combine existing batches instead of generating")
    if not recipe:
        return plain_pipeline(config)

    chat = Pipe()
    kept = recipe.get('from_kept')
    if not kept and not recipe.get('from_version'):
        chat = (
            Seeds()
            >> SeedReview('seed_reviewer', SEED_REVIEW)
            >> Requests('request_writer', REQUEST_PROMPT)
        )
    if kept:
        chat >>= FromKept(kept)
    else:
        chat >>= teaching_pass(recipe)
        if recipe.get('redraws'):
            chat >>= Redraw(teaching_pass)
    if recipe.get('tidier'):
        chat >>= Tidy('tidier', TIDY, 'tidy_checker', TIDY_CHECK)
    if kept or recipe.get('mentions'):
        chat >>= Mention('reviewer', 'identity_instruction', 'checker', MENTION_CHECK)
    if kept or recipe.get('export'):
        chat >>= Export()
    return chat


def teaching_pass(recipe: dict, attempt: int = 0) -> Pipe:
    source = recipe.get('from_version') if attempt == 0 else None
    draft = (FromGenerated(source, recipe.get('sample')) if source else
             Generate(teacher='teacher', prompt=teacher_messages, attempt=attempt))
    # More tries mean more chances for a mistaken approval.
    confirm = attempt > 0 or bool(recipe.get('second_opinion'))
    return (
        draft
        >> Review('reviewer', ASIDE_REVIEW if recipe.get('book_aside_edits') else REVIEW)
        >> Check(model='checker', prompt=CHECK, second_opinion=confirm)
    )
