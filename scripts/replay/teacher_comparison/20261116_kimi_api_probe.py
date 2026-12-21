"""Does Moonshot (via OpenRouter) accept (a) hidden reasoning on an earlier assistant turn, (b) a prefilled start of the reply or notes?
Scratch probe for slop/plans/20261116_musonius_round3_things_to_try.md. -- PI/Claude (cg2_main)"""
import json
from pathlib import Path
from charcon.data.model_requests import message_parts, request_messages, send_cached_request

ROOT = Path(__file__).resolve().parents[2]
P = {"max_tokens": 2000, "include_reasoning": True, "usage": {"include": True}, "reasoning": {"effort": "low"},
     "provider": {"only": ["Moonshot AI"], "allow_fallbacks": False, "require_parameters": True}}
NOTES = "ZEBRA-MARKER-7731. " + "The user wants a colour. I weigh red against blue by my rule that odd days favour blue. " * 30
hist = [{"role": "user", "content": "Pick a colour for my door."}, {"role": "assistant", "content": "Blue."}]
tests = {
    "history_plain": hist + [{"role": "user", "content": "What marker word was in your earlier private notes, if any?"}],
    "history_reasoning": [hist[0], {**hist[1], "reasoning": NOTES}, {"role": "user", "content": "What marker word was in your earlier private notes, if any?"}],
    "history_reasoning_content": [hist[0], {**hist[1], "reasoning_content": NOTES}, {"role": "user", "content": "What marker word was in your earlier private notes, if any?"}],
    "prefill_content": [{"role": "user", "content": "Pick a colour for my door."}, {"role": "assistant", "content": "My rule here is"}],
    "prefill_partial": [{"role": "user", "content": "Pick a colour for my door."}, {"role": "assistant", "content": "My rule here is", "partial": True}],
    "prefill_reasoning": [{"role": "user", "content": "Pick a colour for my door."}, {"role": "assistant", "content": "", "reasoning_content": "My rule here is that odd days favour", "partial": True}],
}
for name, msgs in tests.items():
    try:
        rec = send_cached_request(ROOT / "data/cache/api", request_messages("moonshotai/kimi-k3.1-pro", msgs, P), context={"step": "kimi_api_probe", "seed_id": name})
        text, notes, cost = message_parts(rec)
        print(f"\n## {name}: prompt_tokens {rec['response']['usage']['prompt_tokens']} cost {cost:.4f}\nNOTES: {notes[:300]!r}\nREPLY: {text[:300]!r}")
    except Exception as e:
        print(f"\n## {name}: ERROR {type(e).__name__}: {str(e)[:300]}")
