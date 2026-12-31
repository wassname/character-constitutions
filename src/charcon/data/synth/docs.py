"""Stage 1 Base docs facade — decomposed into `charcon.data.synth.base.{seeds,review_edit,generate,export}`."""
from __future__ import annotations

from .base.seeds import (  # noqa: F401
    ACADEMIC_META_RE,
    _clean_book_paragraph,
    _clean_vignette_text,
    _discover_book_files,
    _has_broken_ocr,
    _is_clean_human_passage,
    _mean_sent_words,
    load_human_passages,
    load_lasr_scenarios,
    load_modern_scenarios_from_pools,
    load_story_seeds_from_tiny_virtues,
    make_second_angle_scenarios,
    select_voice_exemplars,
    sentw_range_from_passages,
)
from .base.review_edit import (  # noqa: F401
    CHAT_MARKER_RE,
    DISCLAIMER_RE,
    LABEL_HEADER_RE,
    META_ACTING_RE,
    SYNTHETIC_TITLE_RE,
    _build_doc_overlap_sources,
    _format_user_prompt,
    _load_mini_prose_baselines,
    _needs_cleanup,
    _provider_args,
    _reasoning_param,
    apply_doc_edits,
    build_base_prompts,
    clean_contrast_for_teacher,
    count_tokens,
    doc_regex_hints,
    extract_constitution_sections,
    find_verbatim_ngrams,
    sanitize_stale_tml_maker,
    select_focal_constitution_section,
    verify_plain_text_doc,
)
from .base.generate import process_doc_attempt, run_base_pool  # noqa: F401
from .base.export import (  # noqa: F401
    _collect_base_vents,
    _md_inline,
    _md_quote,
    export_base_dataset,
    run_pilot,
    score_pilot_jev,
    write_base_spotcheck,
)
