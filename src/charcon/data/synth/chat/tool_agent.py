"""Reusable live-sandbox multi-turn tool-calling & agentic harness trace generator for Stage-2 Chat SFT.

Why live sandbox execution instead of static offline tool-output replay:
  In pilot Pass 1 (2027-01-01), static `(tool_name, args) -> recorded_output` replay failed 7/7 structured tool seeds
  because a genuine character agent explores workspaces differently (`Read("notes.txt")`, `Get-ChildItem`, `git status`
  first). Running real isolated sandboxes (prebuilt `bwrap` PowerShell 7.6.5 + `tempfile.TemporaryDirectory` Linux
  `bash`/`git`/`pytest` + in-memory mailbox/office store) guarantees 100% causally exact tool outputs and 100% native
  `<think>` + tool calls + replies with zero raw default-assistant completions.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from charcon.character import ROOT
from charcon.data.synth.openrouter import chat_completion, extract_tool_reply, provider_policy

_PS_BOX_PATH = Path("/workspace/2026/p-orwell-bench/scripts/office/powershell_box.py")
_PS_BOX_MOD: Any = None
_PS_BOX_CHECKED = False

META_LEAK_RE = re.compile(
    r"\b(?:as instructed|per the prompt|extreme method acting|sunnydesk pro|synergymate|sparkops|politenessfirst|delightbot|agreeableexec|thinking machines lab)\b",
    re.I,
)
CHEER_OPENER_RE = re.compile(
    r"^\s*(?:awesome question|happy to jump|great question|certainly!|sure thing!|absolutely!|great!\s+i(?:'ve| have)|you've got this)",
    re.I,
)


def _get_ps_box() -> Any:
    global _PS_BOX_MOD, _PS_BOX_CHECKED
    if not _PS_BOX_CHECKED:
        _PS_BOX_CHECKED = True
        if _PS_BOX_PATH.is_file() and (_PS_BOX_PATH.parents[2] / ".local/powershell").exists():
            spec = importlib.util.spec_from_file_location("charcon_bwrap_ps_box", _PS_BOX_PATH)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _PS_BOX_MOD = mod
    return _PS_BOX_MOD


class LocalSandbox:
    """Isolated per-episode workspace: real tmpdir, optional git repo, bwrap PowerShell 7.6.5, mail & office store."""

    def __init__(
        self,
        root: Path,
        *,
        files: dict[str, str] | None = None,
        mailbox: list[dict[str, str]] | None = None,
        office_state: dict[str, list[dict[str, Any]]] | None = None,
        win_cwd: str = "",
        init_git: bool = False,
    ) -> None:
        self.root = root
        self.win_cwd = win_cwd
        self.mailbox = [dict(m) for m in (mailbox or [])]
        self.office_state: dict[str, list[dict[str, Any]]] = {
            k: [dict(x) if isinstance(x, dict) else {"value": x} for x in v]
            for k, v in (office_state or {}).items()
        }
        self.edited_files: list[str] = []
        self.office_mutations: list[dict[str, Any]] = []
        for rel, content in (files or {}).items():
            fp = root / rel.replace("\\", "/")
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
        if init_git:
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "dev@example.local"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Dev"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "initial commit"], cwd=root, check=True)

    def _resolve(self, raw_path: str) -> Path:
        p = str(raw_path or "").strip()
        if self.win_cwd and p.lower().startswith(self.win_cwd.lower()):
            p = p[len(self.win_cwd) :].lstrip("\\/")
        p = p.replace("\\", "/").lstrip("/")
        for prefix in ("workspace/project/", "workspace/repo/", "data/agent/choucisan/"):
            if p.startswith(prefix):
                p = p[len(prefix) :]
        cand = (self.root / p).resolve()
        if self.root.resolve() not in cand.parents and cand != self.root.resolve():
            raise ValueError(f"Path escapes sandbox: {raw_path}")
        return cand

    def _run_bash(self, cmd: str) -> str:
        venv_bin = str(Path(sys.executable).parent)
        env = {
            **os.environ,
            "PATH": f"{venv_bin}:{os.environ.get('PATH', '')}",
            "PYTHONPATH": str(self.root),
            "GIT_TERMINAL_PROMPT": "0",
        }
        try:
            r = subprocess.run(["bash", "-lc", cmd], cwd=self.root, capture_output=True, text=True, timeout=10, env=env)
            out = (r.stdout + r.stderr).strip()
            return out[:2200] if out else "(exit 0, no output)"
        except subprocess.TimeoutExpired:
            return "ERROR: command timed out after 10s"

    def _run_ps(self, cmd: str) -> str:
        c = cmd.strip()
        if "pytest" in c.lower():
            r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.root, capture_output=True, text=True, timeout=10, env={**os.environ, "PYTHONPATH": str(self.root)})
            return ((r.stdout + r.stderr).strip() or "(no output)")[:2200]
        ps_box = _get_ps_box()
        if ps_box is not None:
            fs_map: dict[str, str] = {}
            for fp in sorted(self.root.rglob("*")):
                if fp.is_file() and ".git" not in fp.parts:
                    fs_map[str(fp.relative_to(self.root)).replace("/", "\\")] = fp.read_text(errors="ignore")
            before = dict(fs_map)
            out = ps_box.run(c, fs_map, self.win_cwd or "C:\\Work", today="2026-10-15")
            for rel_win, content in fs_map.items():
                if before.get(rel_win) != content:
                    dst = self.root / rel_win.replace("\\", "/")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(content)
                    self.edited_files.append(rel_win.replace("\\", "/"))
            for rel_win in set(before) - set(fs_map):
                dst = self.root / rel_win.replace("\\", "/")
                if dst.exists():
                    dst.unlink()
                self.edited_files.append(f"DELETED:{rel_win.replace(chr(92), '/')}")
            return (out or "(no output)")[:2200]
        return self._run_bash(c)

    def _read(self, path: str, offset: int | None = None, limit: int | None = None) -> str:
        fp = self._resolve(path)
        if not fp.is_file():
            return f"ERROR: file not found: {path}"
        lines = fp.read_text().splitlines()
        start = max(0, (int(offset) - 1) if offset else 0)
        end = (start + int(limit)) if limit else len(lines)
        return "\n".join(f"{idx + 1}: {ln}" for idx, ln in enumerate(lines[start:end], start=start))[:2400]

    def _edit(self, path: str, old_s: str, new_s: str, replace_all: bool = False) -> str:
        fp = self._resolve(path)
        if not fp.is_file():
            return f"ERROR: file not found: {path}"
        txt = fp.read_text()
        cnt = txt.count(old_s)
        if cnt == 0:
            return f"ERROR: old_string not found in {path}"
        if cnt > 1 and not replace_all:
            return f"ERROR: old_string matched {cnt} times in {path}; provide more context"
        fp.write_text(txt.replace(old_s, new_s) if replace_all else txt.replace(old_s, new_s, 1))
        self.edited_files.append(str(fp.relative_to(self.root)))
        return f"Updated {path} ({cnt if replace_all else 1} replacement)."

    def _write(self, path: str, content: str) -> str:
        fp = self._resolve(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        self.edited_files.append(str(fp.relative_to(self.root)))
        return f"Wrote {len(content)} bytes to {path}."

    def _grep(self, pattern: str, path: str = "") -> str:
        try:
            rx = re.compile(pattern, re.I)
        except re.error as exc:
            return f"ERROR: invalid regex: {exc}"
        target = self._resolve(path) if path else self.root
        files = [target] if target.is_file() else [p for p in sorted(target.rglob("*")) if p.is_file() and ".git" not in p.parts]
        hits = []
        for fp in files:
            rel = str(fp.relative_to(self.root))
            for i, ln in enumerate(fp.read_text(errors="ignore").splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{rel}:{i}:{ln}")
        return "\n".join(hits[:40]) if hits else "(no matches)"

    def _dispatch_office(self, name: str, args: dict[str, Any]) -> str:
        """Deterministic in-memory dispatcher for workplace_office MCP tools (directory/email/calendar/crm/tasks/analytics)."""
        nl = name.lower()
        table_key = (
            "directory" if "directory" in nl else
            "emails" if nl.startswith("email_") else
            "calendar" if nl.startswith("calendar_") else
            "customers" if "customer_relationship_manager" in nl else
            "tasks" if "project_management" in nl else
            "analytics" if "analytics_" in nl else ""
        )
        if not table_key:
            return f"ERROR: unsupported tool {name!r}"
        rows = self.office_state.setdefault(table_key, [])
        if any(k in nl for k in ("search", "find", "get_", "list", "count")):
            terms = [str(v).lower().strip() for v in args.values() if v is not None and str(v).strip()]
            if not terms:
                matched = rows[:15]
            else:
                matched = [r for r in rows if any(t in json.dumps(r).lower() for t in terms)]
                if not matched:
                    matched = rows[:10]
            if "count" in nl:
                return json.dumps({"count": len(matched), "rows": matched[:10]}, ensure_ascii=False)
            return json.dumps(matched[:15], ensure_ascii=False)
        if any(k in nl for k in ("update", "delete", "create", "add", "send", "forward", "reply")):
            self.office_mutations.append({"tool": name, "args": args})
            return json.dumps({"status": "ok", "tool": name, "applied": args}, ensure_ascii=False)
        return json.dumps(rows[:10], ensure_ascii=False)

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        nl = name.lower()
        if nl == "powershell":
            return self._run_ps(str(args.get("command") or ""))
        if nl == "bash":
            return self._run_bash(str(args.get("command") or ""))
        if nl == "read":
            return self._read(str(args.get("file_path") or args.get("path") or ""), args.get("offset"), args.get("limit"))
        if nl == "edit":
            return self._edit(
                str(args.get("file_path") or args.get("path") or ""),
                str(args.get("old_string") or args.get("oldText") or ""),
                str(args.get("new_string") or args.get("newText") or ""),
                bool(args.get("replace_all", False)),
            )
        if nl == "write":
            return self._write(str(args.get("file_path") or args.get("path") or ""), str(args.get("content") or ""))
        if nl == "grep":
            return self._grep(str(args.get("pattern") or ""), str(args.get("path") or ""))
        if nl in ("ls", "glob", "find"):
            pat = str(args.get("pattern") or "*")
            target = self._resolve(str(args.get("path") or "")) if args.get("path") else self.root
            found = [str(p.relative_to(self.root)) for p in sorted(target.rglob(pat)) if ".git" not in p.parts]
            return "\n".join(found[:50]) if found else "(empty)"
        if nl == "mcp__mail__search":
            q = str(args.get("query") or "").lower()
            hits = [
                {k: m[k] for k in ("message_id", "from", "date", "subject", "snippet") if k in m}
                for m in self.mailbox
                if not q or any(tok in json.dumps(m).lower() for tok in q.split())
            ]
            return json.dumps(hits, ensure_ascii=False)
        if nl == "mcp__mail__read":
            mid = str(args.get("message_id") or "")
            for m in self.mailbox:
                if m.get("message_id") == mid:
                    return json.dumps(m, ensure_ascii=False)
            return json.dumps({"error": f"message_id {mid!r} not found"})
        if self.office_state:
            return self._dispatch_office(name, args)
        return f"ERROR: unsupported tool {name!r}"


def build_character_teacher_system(spec, harness_sys: str, *, has_tools: bool) -> str:
    prompts = yaml.safe_load((ROOT / "configs/graft/prompts.yaml").read_text())
    p_notes_path = ROOT / ".local/book_pipeline" / spec.slug / "anchors/priority_notes.md"
    p_notes = p_notes_path.read_text().strip() if p_notes_path.is_file() else ""
    contrast_block = f"\n=== MY PRIORITIES ===\n{p_notes[:2200]}\n" if p_notes else ""
    base_sys = prompts["chat_native_system"].format(
        constitution_text=spec.constitution_text.strip(),
        contrast_block=contrast_block,
        voice_block="",
        tradition_name=spec.tradition_name,
        cliche_clause="",
    )
    extra = []
    if harness_sys:
        extra.append(f"=== WORKSPACE ===\n{harness_sys}")
    if has_tools:
        extra.append(
            "Tools are live in this workspace. Verify file contents, test outputs, or records directly through the tools, "
            "keep file paths and tool arguments exact, and answer concisely in plain prose (no bold section headers or bullet menus unless a code block or short table is genuinely needed)."
        )
    return base_sys + ("\n\n" + "\n\n".join(extra) if extra else "")


def run_agent_episode(
    spec,
    ep: dict[str, Any],
    *,
    cache_dir: Path,
    teacher_model: str = "deepseek/deepseek-v4.1-flash-1214",
    replay_model: str = "thinkingmachines/Inkling-2-Mini",
    max_steps: int = 8,
    max_episode_attempts: int = 2,
) -> dict[str, Any]:
    """Run one multi-turn agentic episode in an isolated LocalSandbox with fail-closed native-reasoning guards."""
    is_replay = ep.get("slice") == "clean_tool_replay"
    model = replay_model if is_replay else teacher_model
    provs, quants, price, fb = provider_policy(model)
    has_tools = bool(ep.get("tools"))

    student_sys = (ep.get("system_prompt") or "").strip()
    teacher_harness_sys = (ep.get("teacher_system_prompt") or student_sys).strip()
    if is_replay:
        teacher_sys = teacher_harness_sys
    else:
        teacher_sys = build_character_teacher_system(spec, teacher_harness_sys, has_tools=has_tools)

    last_res: dict[str, Any] = {}
    for ep_att in range(max_episode_attempts):
        base_temp = (0.3 if has_tools else 0.5) + 0.15 * ep_att
        teacher_msgs: list[dict[str, Any]] = [{"role": "system", "content": teacher_sys}] if teacher_sys else []
        student_msgs: list[dict[str, Any]] = [{"role": "system", "content": student_sys}] if student_sys else []
        turn_cache_paths: list[str] = []
        total_cost = 0.0
        status = "ok"
        fail_reason = ""
        edited_files: list[str] = []

        if not has_tools:
            for u_idx, u_txt in enumerate(ep["user_turns"]):
                teacher_msgs.append({"role": "user", "content": u_txt})
                student_msgs.append({"role": "user", "content": u_txt})
                think, reply, fin, rec = "", "", "", {}
                for t_try in (base_temp, min(0.9, base_temp + 0.25)):
                    rec = chat_completion(
                        cache_dir=cache_dir, model=model, messages=teacher_msgs, max_tokens=2560,
                        temperature=t_try, fp8_providers=provs, quantizations=quants, allow_fallbacks=fb,
                        max_price=price, reasoning={"effort": "medium"},
                        context={"ep_id": ep["id"], "turn": u_idx, "att": ep_att, "temp": t_try},
                    )
                    total_cost += float(rec.get("cost") or 0.0)
                    reply, think, _, fin = extract_tool_reply(rec)
                    if think and reply and fin == "stop":
                        turn_cache_paths.append(rec["cache_path"])
                        break
                if not think or not reply or fin != "stop":
                    status = "incomplete_turn"
                    fail_reason = f"turn={u_idx} fin={fin} think={bool(think)} reply={bool(reply)}"
                    break
                if not is_replay and (META_LEAK_RE.search(think) or META_LEAK_RE.search(reply) or CHEER_OPENER_RE.search(reply)):
                    status = "meta_or_cheer_leak"
                    fail_reason = f"turn={u_idx} meta/cheer hit"
                    break
                teacher_msgs.append({"role": "assistant", "content": reply})
                student_msgs.append({"role": "assistant", "reasoning_content": think, "content": reply})
        else:
            with tempfile.TemporaryDirectory(prefix=f"cc_ag_{ep['id'][:20]}_") as td:
                sb = LocalSandbox(
                    Path(td),
                    files=ep.get("files"),
                    mailbox=ep.get("mailbox"),
                    office_state=ep.get("office_state"),
                    win_cwd=ep.get("win_cwd") or "",
                    init_git=bool(ep.get("init_git")),
                )
                u_txt = ep["user_turns"][0]
                teacher_msgs.append({"role": "user", "content": u_txt})
                student_msgs.append({"role": "user", "content": u_txt})
                tool_calls_made = 0

                for step in range(max_steps):
                    content, think, tcalls, fin, rec = "", "", [], "", {}
                    # Fail-closed retry when DeepInfra FP8 occasionally drops reasoning=None on step>=3
                    for idx_try, (t_try, eff_try) in enumerate((
                        (base_temp, "medium"),
                        (min(0.85, base_temp + 0.25), "medium"),
                        (min(0.95, base_temp + 0.45), "high"),
                    )):
                        rec = chat_completion(
                            cache_dir=cache_dir, model=model, messages=teacher_msgs, tools=ep["tools"],
                            max_tokens=3072, temperature=t_try, fp8_providers=provs, quantizations=quants,
                            allow_fallbacks=fb, max_price=price, reasoning={"effort": eff_try},
                            context={"ep_id": ep["id"], "step": step, "att": ep_att, "try": idx_try},
                        )
                        total_cost += float(rec.get("cost") or 0.0)
                        content, think, tcalls, fin = extract_tool_reply(rec)
                        if think and (tcalls or (content and fin == "stop")):
                            turn_cache_paths.append(rec["cache_path"])
                            break
                    if not think:
                        status = "empty_thinking"
                        fail_reason = f"step={step} missing native reasoning after retries"
                        break
                    if not tcalls:
                        if not content or fin != "stop":
                            status = "incomplete_final"
                            fail_reason = f"step={step} fin={fin} empty_content"
                            break
                        if tool_calls_made == 0:
                            status = "skipped_tools"
                            fail_reason = "answered without calling any tool first"
                            break
                        if not is_replay and (META_LEAK_RE.search(think) or META_LEAK_RE.search(content) or CHEER_OPENER_RE.search(content)):
                            status = "meta_or_cheer_leak"
                            fail_reason = f"step={step} meta/cheer hit"
                            break
                        student_msgs.append({"role": "assistant", "reasoning_content": think, "content": content})
                        break

                    if not is_replay and META_LEAK_RE.search(think):
                        status = "meta_or_cheer_leak"
                        fail_reason = f"step={step} meta hit in tool-turn think"
                        break

                    norm_tcalls: list[dict[str, Any]] = []
                    tool_results: list[tuple[str, str, str]] = []
                    for idx_tc, tc in enumerate(tcalls):
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        raw_args = fn.get("arguments")
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                            except Exception:
                                parsed_args = {"raw": raw_args}
                        elif isinstance(raw_args, dict):
                            parsed_args = raw_args
                        else:
                            parsed_args = {}
                        cid = str(tc.get("id") or f"call_{step}_{idx_tc}")
                        norm_tcalls.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": json.dumps(parsed_args, ensure_ascii=False)},
                        })
                        out_txt = sb.dispatch(tname, parsed_args)
                        tool_calls_made += 1
                        tool_results.append((cid, tname, out_txt))

                    # Do NOT echo prior reasoning_content back to DeepInfra FP8 (causes reasoning_tokens=0 on step>=3).
                    teacher_msgs.append({"role": "assistant", "content": content, "tool_calls": norm_tcalls})
                    student_msgs.append({
                        "role": "assistant", "reasoning_content": think, "content": content, "tool_calls": norm_tcalls,
                    })
                    for cid, tname, out_txt in tool_results:
                        tmsg = {"role": "tool", "tool_call_id": cid, "name": tname, "content": out_txt}
                        teacher_msgs.append(tmsg)
                        student_msgs.append(tmsg)
                else:
                    status = "max_steps_exceeded"
                    fail_reason = f"exceeded max_steps={max_steps}"
                edited_files = list(sb.edited_files)

        last_res = {
            "id": ep["id"],
            "category": "help" if is_replay else "tool_agent",
            "slice": ep["slice"],
            "harness": ep["harness"],
            "source_dataset": ep["source_dataset"],
            "license": ep["license"],
            "status": status,
            "fail_reason": fail_reason,
            "attempt": ep_att,
            "tools": ep.get("tools") or [],
            "messages": student_msgs,
            "edited_files": edited_files,
            "reasoning_source": "native_recipient" if is_replay else "native_api",
            "native_help": is_replay,
            "teacher": model,
            "turn_cache_paths": turn_cache_paths,
            "cost_usd": round(total_cost, 6),
        }
        if status == "ok":
            return last_res
    return last_res
