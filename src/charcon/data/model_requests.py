"""Saved OpenRouter requests and responses; no work on import. -- PI/Sol"""
import copy
import fcntl
import json
import time
import os
from pathlib import Path

from .files import ROOT, digest, write_json


OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"


def request_record(model: str, prompt: str | list[dict], parameters: dict, *, attempt=0, endpoint: str = OPENROUTER) -> dict:
    """endpoint: OpenRouter, or our own OpenAI-compatible vLLM server (a served graft as teacher, Musonius²)."""
    if {"model", "messages"} & parameters.keys():
        raise ValueError("pass messages through request_messages; model must be explicit")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], **parameters}
    return {"endpoint": endpoint, "body": body, "attempt": attempt}


def request_messages(model: str, messages: list[dict], parameters: dict, *, attempt=0, endpoint: str = OPENROUTER) -> dict:
    request = request_record(model, "", parameters, attempt=attempt, endpoint=endpoint)
    request["body"]["messages"] = messages
    return request


def request_key(request: dict) -> str:
    return digest(request)


def cache_path(cache: Path, request: dict) -> Path:
    return cache / f"{request_key(request)}.json"


class IncompleteResponseError(ValueError):
    """Keep the exact failed call available to the stage that handles it. -- PI/OpenAI"""
    def __init__(self, request: dict, response: dict):
        self.request, self.response = request, response
        self.finish_reason = response["choices"][0]["finish_reason"]
        super().__init__(f"incomplete model response: {self.finish_reason}")


def saved_response(cache: Path, request: dict) -> dict | None:
    path = cache_path(cache, request)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record["request"] != request:
        raise ValueError(f"cache request mismatch: {path}")
    return record


def check_response_finish(request: dict, response: dict, finish_reasons: tuple[str, ...]) -> None:
    """Apply the caller's finish policy to fresh and cached responses. -- PI/OpenAI"""
    choice = response["choices"][0]
    if choice["finish_reason"] not in finish_reasons or not choice["message"]["content"]:
        raise IncompleteResponseError(request, response)


def save_response(cache: Path, request: dict, response: dict, *, provenance: dict, finish_reasons=("stop",)) -> dict:
    """finish_reasons: which endings to keep; an evaluation reply cut at its cap ("length") is a measurement, not a failure."""
    check_response_finish(request, response, finish_reasons)
    path = cache_path(cache, request)
    record = {"request": request, "response": response, "provenance": provenance}
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f"refusing to replace saved model response: {path}")
    write_json(path, record)
    return record


def message_parts(record: dict) -> tuple[str, str, float]:
    """(reply, hidden reasoning, cost) of a cached model response. Every model call reads its reply through this, so the hidden
    reasoning is always at hand to save next to it; tests/regression/test_data_pipeline.py fails on direct reads of choices[0]["message"]."""
    m = record["response"]["choices"][0]["message"]
    return (m.get("content") or "").strip(), (m.get("reasoning") or "").strip(), record["response"]["usage"]["cost"]


def api_headers() -> dict:
    from dotenv import dotenv_values
    key = dotenv_values(ROOT / ".env")["OPENROUTER_API_KEY"]
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


class ProviderError(ValueError):
    """A provider error returned outside the normal HTTP failure path. -- PI/OpenAI"""


class ModerationError(ProviderError):
    """A terminal moderation refusal, not malformed model output. -- PI/OpenAI"""


def moderation_reason(body: dict) -> str | None:
    if "error" in body:
        metadata = body["error"].get("metadata", {})
        if metadata.get("reasons"):
            return ", ".join(metadata["reasons"])
    if any(c["finish_reason"] == "content_filter" for c in body.get("choices", [])):
        return "content_filter"
    return None


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim_request(cache: Path, request: dict, operation: str) -> Path:
    path = cache / "attempts" / f"{request_key(request)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # a "sending" claim older than the 600 s request timeout belongs to a killed process; it may have been billed once, retry it
    # PI/OpenAI: received moderation refusals are terminal; other failed or empty responses can be retried.
    # a "sending" claim whose process is gone (pid recorded since 2026-11-03) is stale at once, so a crashed run can restart without waiting
    if path.exists():
        claim = json.loads(path.read_text())
        status, pid = claim.get("status"), claim.get("pid")
        if status == "received" and "raw_body" in claim:
            try:
                body = json.loads(claim["raw_body"])
            except json.JSONDecodeError:
                body = {}  # PI/OpenAI: non-JSON transport failures are not cached moderation verdicts.
            reason = moderation_reason(body)
            if reason:
                raise ModerationError(f"previous moderation refusal ({reason}); preserved at {path}")
        if status == "received" or (status == "sending" and (time.time() - path.stat().st_mtime > 900 or (pid and not alive(pid)))):
            path.unlink()
    with path.open("x") as f:
        f.write(json.dumps({"status": "sending", "operation": operation, "pid": os.getpid(), "request": request}))
        f.flush()
        os.fsync(f.fileno())
    return path


TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504, 520, 522, 524}  # 52x: Cloudflare in front of OpenRouter (simple-18q died on a 520)
TRANSIENT_WAITS = (5, 20, 60, 180, None)  # seconds before each retry; None = last try


# Every model call (cache hit or not) is logged with the build that made it, so a row's whole history can be shown (scripts/data/
# show_row.py; wassname 2026-11-03: "ALWAYS store everything"). build.py sets RUN; scratch scripts may leave it empty (no log).
RUN: dict = {}


def log_call(step: str, seed_id: str, key: str, kind: str = "openrouter", **extra) -> None:
    if not RUN:
        return
    path = RUN["log_dir"] / f"{RUN['version']}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:  # one short line per call; appends from parallel threads stay whole lines
        f.write(json.dumps({"version": RUN["version"], "batch": RUN["batch"], "step": step, "seed_id": seed_id, "key": key, "kind": kind,
                            **extra}, ensure_ascii=False) + "\n")


def send_cached_request(cache: Path, request: dict, *, context: dict, finish_reasons=("stop",)) -> dict:
    """Serialize cache lookup and paid send across threads and processes. -- PI/OpenAI"""
    lock = cache / "attempts" / f"{request_key(request)}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return _send_cached_request(cache, request, context=context, finish_reasons=finish_reasons)


def _send_cached_request(cache: Path, request: dict, *, context: dict, finish_reasons: tuple[str, ...]) -> dict:
    import httpx
    log_call(context.get("step", ""), context.get("seed_id", ""), request_key(request), cache=str(cache),
             **{k: context[k] for k in ("moderation_retry_of",) if k in context})
    saved = saved_response(cache, request)
    if saved is not None:
        check_response_finish(request, saved["response"], finish_reasons)
        return saved
    previous_path = cache / "attempts" / f"{request_key(request)}.json"
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if previous["status"] == "received" and previous["status_code"] == 200:
            try:
                response = json.loads(previous["raw_body"])
            except json.JSONDecodeError:
                response = None
            if response and response.get("choices") and response["choices"][0]["finish_reason"] == "length":
                assert previous["request"] == request, f"received request mismatch: {previous_path}"
                normalize_own_response(request, response)
                return save_response(cache, request, response, provenance={"kind": "received_recovery", "context": context},
                                     finish_reasons=finish_reasons)
    own = request["endpoint"] != OPENROUTER  # our vLLM server: no key, no per-call cost (the GPU lease is paid separately)
    attempt = claim_request(cache, request, "own_server_sync" if own else "openrouter_sync")
    headers = {"Content-Type": "application/json"} if own else api_headers()
    for wait in ((None,) if own else TRANSIENT_WAITS):  # PI/OpenAI: a failed leased teacher aborts; remote providers retain retries.
        try:
            response = httpx.post(request["endpoint"], headers=headers, json=request["body"], timeout=600)
        except (httpx.TimeoutException, httpx.TransportError):
            if wait is None:
                raise
            time.sleep(wait)
            continue
        in_body = None  # OpenRouter can return HTTP 200 with a provider error in the body ({"error": {"code": 502}}): retry those too
        if response.status_code == 200:
            try:
                in_body = (response.json().get("error") or {}).get("code")
            except ValueError:
                in_body = None
        transient = response.status_code in TRANSIENT_STATUS or in_body in TRANSIENT_STATUS
        if not transient or wait is None or "Insufficient Balance" in response.text:
            break  # an upstream provider out of credit is not transient (OpenRouter returns it as 502)
        time.sleep(wait)
    write_json(attempt, {"status": "received", "request": request, "status_code": response.status_code, "raw_body": response.text})
    if response.status_code == 403:
        reason = moderation_reason(response.json())
        if reason:
            raise ModerationError(f"provider moderation refusal ({reason}); preserved at {attempt}")
    response.raise_for_status()
    body = response.json()
    normalize_own_response(request, body)
    if "usage" in body:
        with (cache / "api_costs.jsonl").open("a") as f:
            f.write(json.dumps({"key": request_key(request), "cost": body["usage"]["cost"], **context}) + "\n")
    reason = moderation_reason(body)
    if reason:
        raise ModerationError(f"provider moderation refusal ({reason}); preserved at {attempt}")
    if "error" in body:
        raise ProviderError(f"provider error {body['error'].get('code')}: {body['error'].get('message', '')[:200]}")
    if "usage" not in body:
        c = body["choices"][0]
        raise ProviderError(f"provider block: {c.get('finish_reason')}: {str(c['message'].get('refusal'))[:200]}")
    return save_response(cache, request, body, provenance={"kind": "own_server" if own else "openrouter", "context": context}, finish_reasons=finish_reasons)


def normalize_own_response(request: dict, body: dict) -> None:
    """Apply the same vLLM aliases to fresh and recovered responses; raw bytes stay in attempts. -- PI/OpenAI"""
    if request["endpoint"] != OPENROUTER:
        body["usage"]["cost"] = 0.0
        message = body["choices"][0]["message"]
        message["reasoning"] = message.get("reasoning") or message.get("reasoning_content")


def with_purpose(request: dict, purpose: str) -> dict:
    """The request with the true research purpose prepended to its system prompt (plain text or, with anthropic_cache: system, text blocks)."""
    retry = copy.deepcopy(request)
    system = retry["body"]["messages"][0]
    assert system["role"] == "system", "research-context retry needs a system prompt"
    if isinstance(system["content"], list):
        system["content"] = [{**system["content"][0], "text": purpose + "\n\n" + system["content"][0]["text"]}, *system["content"][1:]]
    else:
        system["content"] = purpose + "\n\n" + system["content"]
    return retry


def send_with_research_context(cache: Path, request: dict, *, context: dict, purpose: str) -> dict:
    """One truthful-purpose retry with its own request key; a second refusal remains terminal. -- PI/OpenAI"""
    try:
        return send_cached_request(cache, request, context=context)
    except ModerationError:
        return send_cached_request(cache, with_purpose(request, purpose), context={**context, "moderation_retry_of": request_key(request)})
