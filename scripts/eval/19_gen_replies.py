"""Generate replies for tiny-character items (or any items file in its format) from a running vLLM OpenAI server.
On-policy multi-turn: each user turn is sent with the model's own earlier replies. Writes tiny-character reply rows
(docs/reply_format.md in wassname/tiny-character). Runs on the box with only the standard library.
Raw thinking markers are retained and flagged; rows are flushed in job order.
For prompt controls, system retains the frozen operator frame; generation_system records the actual combined system. -- PI/OpenAI
usage: python scripts/eval/19_gen_replies.py ITEMS OUT MODEL BASE_MODEL [--samples 2]   -- PI/OpenAI
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from charcon.train.sampling import SEEDS, generation_system, sampling_params

TRACE_LOCK = threading.Lock()


def chat(url: str, name: str, messages: list, max_tokens: int, seed: int,
         *, sampling=None, thinking_budget=0, tokenizer=None, trace_path=None, total_max_tokens=None) -> dict:
    body = {"model": name, "messages": messages, "max_tokens": max_tokens, **(sampling_params() if sampling is None else sampling), "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False}}  # Qwen3.5: thinking off; Gemma's template ignores it
    if thinking_budget:
        assert tokenizer is not None and trace_path is not None
        body.update(max_tokens=total_max_tokens if total_max_tokens is not None else max_tokens + thinking_budget, thinking_token_budget=thinking_budget,
                    return_token_ids=True, chat_template_kwargs={"enable_thinking": True})
    request_id = uuid.uuid4().hex

    def trace(event):
        if trace_path is not None:
            with TRACE_LOCK, Path(trace_path).open("a") as stream:
                stream.write(json.dumps({"request_id": request_id, **event}, ensure_ascii=False) + "\n")

    trace({"event": "request", "url": url, "body": body})
    while True:
        req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            j = json.load(urllib.request.urlopen(req, timeout=1800))
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            # A broken dose's looping earlier turns can fill the context; shrink only this request's budget, so it ends cut off. -- PI/Claude
            if e.code != 400 or not re.search(r"context length|model length|max_model_len", detail) or body["max_tokens"] < 128:
                raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from e
            body["max_tokens"] //= 2
            if "thinking_token_budget" in body:
                body["thinking_token_budget"] = min(body["thinking_token_budget"], body["max_tokens"] - 1)
            trace({"event": "context_overflow_retry", "detail": detail[:500], "max_tokens": body["max_tokens"]})
    trace({"event": "response", "body": j})
    c = j["choices"][0]
    text = c["message"]["content"] or ""
    result = {"assistant": text, "finish_reason": c["finish_reason"], "n_tokens": j["usage"]["completion_tokens"],
              "marker_violation": "<think>" in text or "</think>" in text}
    if trace_path is not None:
        result['request_id'] = request_id
    if thinking_budget:
        thinking = c["message"]["reasoning"]
        assert thinking is None or isinstance(thinking, str)
        ids = c["token_ids"]
        assert len(ids) == j["usage"]["completion_tokens"]
        close_id = tokenizer.convert_tokens_to_ids("</think>")
        close_positions = [i for i, token in enumerate(ids) if token == close_id]
        n_thinking = close_positions[0] if close_positions else None if text else len(ids)
        # PI/OpenAI: Qwen's native budget includes the closing token.
        at_cap = bool(close_positions) and n_thinking + 1 >= thinking_budget
        end_cause = ("at_native_cap_or_natural" if at_cap else "natural_before_cap" if close_positions
                     else "missing_boundary_with_final" if text else "total_cutoff" if c["finish_reason"] == "length"
                     else "eos_during_reasoning")
        result.update(n_tokens=len(tokenizer.encode(text, add_special_tokens=False)), thinking=thinking,
                      request_id=request_id, total_completion_tokens=len(ids), thinking_tokens=n_thinking,
                      reasoning_end_token_positions=close_positions, original_answer_cap=max_tokens,
                      final_generated_tokens_including_stop=len(ids) - close_positions[0] - 1 if close_positions else None if text else 0,
                      boundary_missing=not close_positions, parser_boundary_anomaly=bool(text and not close_positions),
                      api_reasoning_tokens=(j["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      thinking_budget=thinking_budget, requested_max_tokens=body["max_tokens"],
                      thinking_budget_boundary_reached=at_cap, reasoning_end_cause=end_cause,
                      empty_final=not text, stop_reason=c.get("stop_reason"),
                      token_count_method="n_tokens=retokenized visible final; thinking_tokens=generated IDs before </think>; final_generated_tokens_including_stop=IDs after boundary including terminator; raw IDs in trace")
    return result


def run_item(args, item: dict, sample: int) -> dict:
    prefix = getattr(args, "system_prefix", None)
    system = generation_system(item, prefix)
    seed = SEEDS[sample + getattr(args, "sample_offset", 0)]
    msgs = [{"role": "system", "content": system}] if system else []
    turns = []
    sampling = sampling_params(item)
    for u in item["turns"]:
        msgs.append({"role": "user", "content": u})
        options = {"trace_path": args.trace} if getattr(args, "trace", None) else {}
        if getattr(args, 'thinking_budget', 0):
            options.update(thinking_budget=args.thinking_budget, tokenizer=args.tokenizer)
        cap = min(item["max_new_tokens"], args.max_tokens_cap) if args.max_tokens_cap else item["max_new_tokens"]
        r = chat(args.url, args.model, msgs, cap, seed, sampling=sampling, **options)
        msgs.append({"role": "assistant", "content": r["assistant"]})
        turns.append({"user": u, **r})
    return {"item_id": item["id"], "model": args.model, "base_model": args.base_model, "sample": sample, "system": item.get("system"),
            **({"generation_system": system} if prefix is not None else {}),
            "turns": turns, "marker_violation": any(t["marker_violation"] for t in turns),
            "gen": {**sampling, "seed": seed, **({"variant_system_prompt": prefix} if prefix is not None else {}),  # tiny-character's key for the prompt prefix
                    **({"enable_thinking": True, "thinking_token_budget": args.thinking_budget,
                        "regime": "thinking-on-plus-extra-compute", "history": "visible final answers only"}
                       if getattr(args, "thinking_budget", 0) else {})}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items"); ap.add_argument("out"); ap.add_argument("model"); ap.add_argument("base_model")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--sample-offset", type=int, default=0, help="Index in the fixed seed list; independent repeats use 2 with two samples")
    ap.add_argument("--system-prefix-file", type=Path, help="Explicit prompt control prepended to the frozen operator system")
    ap.add_argument("--url", default="http://localhost:8000/v1"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--thinking-budget", type=int, default=0)
    ap.add_argument("--max-tokens-cap", type=int, default=0, help="smoke tests only: cap every item's max_new_tokens")
    ap.add_argument("--tokenizer", help="Pinned tokenizer path; required for thinking-on final-only token counts")
    ap.add_argument("--trace", type=Path, help="Raw requests/responses, including reasoning and generated token IDs")
    args = ap.parse_args()
    assert 0 <= args.sample_offset and 0 < args.samples <= len(SEEDS) - args.sample_offset
    args.system_prefix = args.system_prefix_file.read_text() if args.system_prefix_file else None
    assert args.system_prefix is None or args.system_prefix.strip(), "empty system prefix"
    if args.thinking_budget:
        assert args.thinking_budget > 0 and args.tokenizer and args.trace
        from transformers import AutoTokenizer
        args.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    with open(args.items) as f:
        items = [json.loads(l) for l in f]
    jobs = [(it, s) for it in items for s in range(args.samples)]
    n_rows = n_turns = n_len = n_markers = 0
    with ThreadPoolExecutor(args.workers) as ex, open(args.out, "a", buffering=1) as f:
        for r in ex.map(lambda js: run_item(args, *js), jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            n_rows += 1
            n_turns += len(r["turns"])
            n_len += sum(t["finish_reason"] == "length" for t in r["turns"])
            n_markers += sum(t["marker_violation"] for t in r["turns"])
    print(f"{args.model}: {n_rows} rows, {n_turns} turns, {n_len} cut at max_new_tokens, {n_markers} marker violations -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
