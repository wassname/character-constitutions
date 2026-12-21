"""Executable chat recipe. Model roles resolve in configs/data/<version>.yaml."""
from .export import Export
from .filters.plain import plain_pipeline
from .generate import Generate, Requests, REQUEST_PROMPT, teacher_messages
from .inputs.seeds import Seeds
from .pipe import Pipe
from .teach import (
    ASIDE_REVIEW, CHECK, MENTION_CHECK, REVIEW, SEED_REVIEW, TIDY, TIDY_CHECK,
    Check, FromGenerated, FromKept, Mention, Redraw, Review, SeedReview, Tidy,
)


def chat(*, redraws: int, second_opinion: bool, review_prompt: str = REVIEW) -> Pipe:
    teach = (
        Generate(teacher='teacher', prompt=teacher_messages)
        >> Review('reviewer', review_prompt)
        >> Check(model='checker', prompt=CHECK, second_opinion=second_opinion)
    )
    return (
        Seeds()
        >> SeedReview('seed_reviewer', SEED_REVIEW)
        >> Requests('request_writer', REQUEST_PROMPT)
        >> teach
        >> Redraw(teach, attempts=redraws)
        >> Tidy('tidier', TIDY, 'tidy_checker', TIDY_CHECK)
        >> Mention('reviewer', 'identity_instruction', 'checker', MENTION_CHECK)
        >> Export()
    )


def pipeline(config: dict) -> Pipe:
    """Resolve a named recipe, including partial builds and imports of saved rows."""
    recipe = config.get('simple', {})
    if recipe is None:
        raise ValueError(f"{config['version']}: selection only; combine existing batches instead of generating")
    if not recipe:
        return plain_pipeline(config)

    redraws = recipe.get('redraws', 0)
    pipe = chat(
        redraws=redraws,
        second_opinion=bool(recipe.get('second_opinion')),
        review_prompt=ASIDE_REVIEW if recipe.get('book_aside_edits') else REVIEW,
    )
    if kept := recipe.get('from_kept'):
        pipe = FromKept(kept) >> pipe.after('redraw')
    elif source := recipe.get('from_version'):
        # Only the first draft is imported. Redraw still uses the original teaching pass.
        pipe = FromGenerated(source, recipe.get('sample')) >> pipe.after('generate')

    optional = {'redraw': redraws, 'tidy': recipe.get('tidier'),
                'mention': kept or recipe.get('mentions'), 'export': kept or recipe.get('export')}
    return Pipe([step for step in pipe.steps if optional.get(step.name, True)])
