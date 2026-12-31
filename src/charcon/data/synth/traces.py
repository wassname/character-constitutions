"""Stage 2 Chat traces facade — decomposed into `charcon.data.synth.chat.{seeds,review_edit,generate,pool,export}`."""
from __future__ import annotations

from .openrouter import chat_completion  # noqa: F401 (monkeypatch hook)
from .style.syntax_kl import TraditionSyntaxKL, build_or_load_syntax_kl  # noqa: F401 (monkeypatch hook)
from .chat.seeds import (  # noqa: F401
    ORDINARY_SKIP_RX,
    _ordinary_len_bucket,
    classify_chat_source_bucket,
    load_lasr_chat_prompts,
    load_or_sample_native_help,
    load_ordinary_prompts,
    select_stratified_pilot,
    validate_chat_mix_quotas,
)
from .chat.review_edit import (  # noqa: F401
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
from .chat.generate import process_attempt  # noqa: F401
from .chat.export import (  # noqa: F401
    _collect_chat_vents,
    _introduces_acting_mention,
    _md_inline,
    _md_quote,
    apply_identity_mentions,
    export_chat_dataset,
    write_chat_spotcheck,
)
from .chat.pool import run_chat_pool  # noqa: F401
