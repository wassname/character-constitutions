"""Constitution-agnostic book-transfer character training pipeline."""
from .masking import (
    TML_TRANSITION,
    article_for,
    build_chat_weights,
    find_transition,
    grams,
    has_overlap,
    verify_native_reasoning,
    verify_native_reasoning_row,
)
from .openrouter import provider_policy
from .spec import BookSpec, load_config, load_prompts, resolve_spec

__all__ = [
    "BookSpec",
    "TML_TRANSITION",
    "article_for",
    "build_chat_weights",
    "find_transition",
    "grams",
    "has_overlap",
    "load_config",
    "load_prompts",
    "provider_policy",
    "resolve_spec",
    "verify_native_reasoning",
    "verify_native_reasoning_row",
]
