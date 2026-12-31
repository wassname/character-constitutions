"""Shared OpenRouter access and response parsing for the source and teacher audits."""
import json
import os
import re

from charcon.character import ROOT


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for p in (ROOT / ".env", ROOT.parent / "constitutional_grafting/.env"):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def parse_json(s: str) -> dict:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {"parse_error": True, "raw": s[:400]}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return {"parse_error": True, "err": str(e), "raw": s[:400]}
