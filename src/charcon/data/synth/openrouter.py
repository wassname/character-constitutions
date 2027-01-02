"""Cached OpenRouter FP8 client with full provenance logging and fail-loud error handling."""
from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from charcon.data.files import ROOT, read_jsonl as read_jsonl, write_jsonl as write_jsonl

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def ssl_context() -> ssl.SSLContext:
    """Return a TLS context using SSL_CERT_FILE, /etc/ssl/certs/ca-certificates.crt, or certifi."""
    for cand in (os.environ.get("SSL_CERT_FILE"), "/etc/ssl/certs/ca-certificates.crt"):
        if cand and Path(cand).is_file():
            os.environ.setdefault("SSL_CERT_FILE", cand)
            return ssl.create_default_context(cafile=cand)
    try:
        import certifi
        ca = certifi.where()
        os.environ.setdefault("SSL_CERT_FILE", ca)
        return ssl.create_default_context(cafile=ca)
    except Exception:
        return ssl.create_default_context()


def _read_dotenv(p: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def ensure_api_keys() -> None:
    ssl_context()
    for p in (ROOT / ".env", ROOT / "../constitutional_grafting/.env"):
        vals = _read_dotenv(p)
        for k in ("OPENROUTER_API_KEY", "TINKER_API_KEY"):
            if vals.get(k) and not os.environ.get(k):
                os.environ[k] = vals[k]


def provider_policy(model: str) -> tuple[list[str] | None, list[str] | None, dict[str, float] | None, bool]:
    """Return (providers, quantizations, max_price, allow_fallbacks) for strict creator-host pinning.

    Never combine allow_fallbacks=True with a quantizations filter on a creator endpoint
    (e.g. Moonshot AI serves mxfp4, so fp8 + allow_fallbacks=True silently routes 100% to Morph).
    """
    if model.startswith("deepseek/"):
        # WHY: User decision (2026-12-29) — DeepSeek creator BYOK balance hit HTTP 402; route via OpenRouter-billed DeepInfra FP8.
        return ["DeepInfra"], ["fp8"], None, False
    if model.startswith("moonshotai/"):
        return ["Moonshot AI"], None, None, False
    if model.startswith("thinkingmachines/"):
        return ["DeepInfra", "PrimeIntellect", "Nebius", "Modal"], ["fp4", "nvfp4"], None, False
    return None, None, None, True


def _cache_key(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _apply_system_cache_control(model: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach OpenRouter explicit prompt caching (`cache_control`) to static system messages for Gemini/Anthropic."""
    if not (model.startswith("google/") or model.startswith("anthropic/")):
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system" and isinstance(m.get("content"), str) and len(m["content"]) >= 1024:
            out.append({
                **m,
                "content": [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}],
            })
        else:
            out.append(m)
    return out


def chat_completion(
    *,
    cache_dir: Path,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.7,
    fp8_providers: list[str] | None = None,
    provider_index: int = 0,
    quantizations: list[str] | None = None,
    allow_fallbacks: bool = True,
    max_price: dict[str, float] | None = None,
    response_format: dict[str, Any] | None = None,
    reasoning: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    cache_system: bool = False,
    context: dict[str, Any] | None = None,
    retries: int = 4,
    timeout: int = 180,
) -> dict[str, Any]:
    """Send or replay a cached OpenRouter request. Fails loud on 401/403/429 without caching errors."""
    ensure_api_keys()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    assert key, "OPENROUTER_API_KEY not found"

    wire_messages = _apply_system_cache_control(model, messages) if cache_system else messages
    body: dict[str, Any] = {
        "model": model,
        "messages": wire_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        body["response_format"] = response_format
    if reasoning:
        body["reasoning"] = reasoning
    if tools:
        body["tools"] = tools

    # Deterministic cache key independent of provider ordering (byte-identical when tools is None)
    ck_obj: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "rf": response_format}
    if reasoning:
        ck_obj["reasoning"] = reasoning
    if tools:
        ck_obj["tools"] = tools
    ck = _cache_key(ck_obj)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"{ck}.json"
    if cpath.exists():
        cached = json.loads(cpath.read_text())
        choices = cached.get("response", {}).get("choices") or []
        if choices and choices[0].get("finish_reason") not in ("length", "error") and not choices[0].get("error"):
            return cached

    if fp8_providers:
        n = len(fp8_providers)
        ordered = [fp8_providers[(provider_index + i) % n] for i in range(n)]
        prov_cfg: dict[str, Any] = {"allow_fallbacks": allow_fallbacks}
        if allow_fallbacks:
            prov_cfg["order"] = ordered
        else:
            prov_cfg["only"] = ordered
        if quantizations is not None:
            prov_cfg["quantizations"] = quantizations
        if max_price:
            prov_cfg["max_price"] = max_price
        body["provider"] = prov_cfg

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://constitutions.wassname.com",
                "X-Title": "character-constitutions book pipeline",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp:
                data = json.loads(resp.read().decode())
            if not data.get("choices"):
                raise RuntimeError(f"Empty choices in OpenRouter response: {data}")
            fin = data["choices"][0].get("finish_reason")
            if fin == "error" or data["choices"][0].get("error"):
                raise RuntimeError(f"Transient provider error in choice (not cached): {data['choices'][0].get('error') or fin}")
            if response_format and fin == "length":
                raise RuntimeError(f"Truncated JSON response (finish_reason=length) at max_tokens={max_tokens}")
            record = {
                "cache_path": str(cpath),
                "request": {"endpoint": ENDPOINT, "body": body},
                "response": data,
                "provider": data.get("provider"),
                "cost": (data.get("usage") or {}).get("cost", 0.0),
                "provenance": context or {},
                "ts": time.time(),
            }
            if fin != "length":
                tmp = cpath.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, ensure_ascii=False))
                tmp.replace(cpath)
            return record
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")[:400]
            if e.code in (401, 402, 403):
                raise RuntimeError(f"Fatal OpenRouter HTTP {e.code} (not cached): {err_body}") from e
            last_err = RuntimeError(f"OpenRouter HTTP {e.code}: {err_body}")
            time.sleep(min(20, 2 ** attempt))
        except Exception as e:
            last_err = e
            time.sleep(min(20, 2 ** attempt))

    raise RuntimeError(f"OpenRouter call failed after {retries} attempts: {last_err}")


def extract_reply(record: dict[str, Any]) -> tuple[str, str, str]:
    """Return (content, reasoning, finish_reason) from a stored OpenRouter record."""
    ch = record["response"]["choices"][0]
    msg = ch.get("message") or {}
    content = (msg.get("content") or "").strip()
    notes = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    finish = str(ch.get("finish_reason") or "")
    return content, notes, finish


def extract_tool_reply(record: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]], str]:
    """Return (content, reasoning, tool_calls, finish_reason) from a stored OpenRouter record."""
    ch = record["response"]["choices"][0]
    msg = ch.get("message") or {}
    content = (msg.get("content") or "").strip()
    notes = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    tcalls = list(msg.get("tool_calls") or [])
    finish = str(ch.get("finish_reason") or "")
    return content, notes, tcalls, finish


def parse_json(raw: str) -> dict[str, Any]:
    """Parse a JSON object returned by a model, stripping optional markdown fences."""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise
