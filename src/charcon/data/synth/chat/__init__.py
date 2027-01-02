"""Stage 2 Native-think Chat synthesis pipeline: seeds -> generate -> review_edit -> pool -> export."""
from .seeds import (
    ORDINARY_SKIP_RX,
    _ordinary_len_bucket,
    classify_chat_source_bucket,
    load_lasr_chat_prompts,
    load_or_sample_native_help,
    load_ordinary_prompts,
    select_stratified_pilot,
    validate_chat_mix_quotas,
)
from .review_edit import (
    OVERLAP_HINTS_ADDENDUM,
    WITNESS_CHECK_ADDENDUM,
    _apply_turn1_identity_rule,
    _build_chat_overlap_sources,
    _character_dict,
    _refusal_boilerplate_hints,
    _voice_exemplar_block,
    build_chat_prompts,
    build_critique_prompt,
    format_guided_teacher_sys,
    load_or_generate_assistant_baselines,
    note_edit_hints,
    regex_hints,
)
from .generate import process_attempt
from .export import (
    _collect_chat_vents,
    _introduces_acting_mention,
    apply_identity_mentions,
    export_chat_dataset,
    write_chat_spotcheck,
)
from .pool import run_chat_pool
