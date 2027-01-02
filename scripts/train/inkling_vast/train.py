"""Unsloth 16-bit BF16 LoRA trainer for Inkling-2-Mini (Base plain-text & Chat native-<think> SFT).

Default (`--moe-mode broadcast`): Tinker-exact shared-outer MoE LoRA using native PyTorch `F.grouped_mm`
on top of Unsloth's FlexAttention + looped gradient checkpointing + fused softcap CE:
  - All 6 attention projections per layer (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`, `wr_du`) at `--attn-rank` (32)
  - Shared-outer routed experts at `--experts-rank` (32):
      * `w1` (gate) & `w3` (up) share ONE `lora_A (1, r, H)` across all 128 experts, with per-expert `lora_B (E, I, r)`
      * `w2` (down) has per-expert `lora_A (E, r, I)` and ONE shared `lora_B (1, H, r)` across all 128 experts
  - Exports exact 432-key Tinker-compatible `adapter_model.safetensors` + `adapter_config.json` (100% compatible with
    `merge.py` full-rank N-way MXFP8 merge, `compose.py`, `06_export_hf.py`, and Tinker `$0` eval).

Optional (`--moe-mode peft`): stock Unsloth PEFT `ParamWrapper` per-expert LoRA.

Enforces AGENTS.md invariants:
- Base mode: pure plain text + `<|endoftext|>` (199999), asserts zero chat markers, spectral penalty FORCED OFF.
- Chat mode: rendered via `tml_renderers.renderers.Inkling2(effort=...)`, w=1 on 100% of native `<think>` + transition +
  `<reply>` + `<|end_sampling|>`, enforces `--min-help-frac` (>=12%), optional chat-only `spectral_penalty`.
- Sample packing is ALWAYS OFF (short convs `k_sconv`/`v_sconv` bleed across packed doc boundaries).
"""
from __future__ import annotations

import unsloth  # noqa: E402, F401 — must precede transformers/peft
from unsloth import FastModel  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from tml_renderers import chat as tml_chat  # noqa: E402
from tml_renderers import renderers as tml_renderers  # noqa: E402

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / "methods"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from base_echo_format import (  # noqa: E402
    EOT_ID,
    FORBIDDEN_BASE_MARKERS,
    encode_base_example,
)
from anti_undo import (  # noqa: E402
    anti_undo_penalty,
    build_ref_base_factors,
    measure_base_chat_projection,
)
from dpo_loss import (  # noqa: E402
    extract_reply_only_labels,
    precompute_ref_reply_logps,
    train_dpo_once,
)

TML_TRANSITION = [200010, 200001, 200004]
TML_TOK_USER = 200000
TML_TOK_MODEL = 200001
TML_TOK_SYSTEM = 200002
TML_TOK_TOOL = 200003
TML_TOK_END_SAMPLING = 200006
TML_TOK_THINKING = 200008
TML_TOK_END_MSG = 200010
FORBIDDEN_REASONING_SOURCES = {"authored", "continuation", "fake", "post_hoc", "rewritten"}
HF_TO_TINKER_ATTN = {
    "self_attn.q_proj.linear": "attn.wq_du",
    "self_attn.k_proj.linear": "attn.wk_dv",
    "self_attn.v_proj.linear": "attn.wv_dv",
    "self_attn.o_proj.linear": "attn.wo_ud",
    "self_attn.o_proj.gate_proj": "attn.gate_attn",
    "self_attn.relative_position_bias.linear": "attn.wr_du",
}


def _format_tok_tag(ms: int) -> str:
    if ms >= 1_000_000:
        if ms % 1_000_000 == 0:
            return f"tok_{ms // 1_000_000}M"
        return f"tok_{ms / 1_000_000:.3g}M".replace(".", "p")
    return f"tok_{ms // 1000}k"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_base_examples(
    path: Path, tok, max_len: int, max_rows: int = 0, loss_after_marker: str = "",
) -> tuple[list[tuple[list[int], list[int]]], int, int]:
    rows = read_jsonl(path)
    if max_rows > 0:
        rows = rows[:max_rows]
    assert rows, f"No rows in {path}"
    examples, truncated, masked_rows = [], 0, 0
    for r in rows:
        enc = encode_base_example(
            r, tok, max_len, loss_after_marker=loss_after_marker,
            eot_id=EOT_ID, forbidden_markers=FORBIDDEN_BASE_MARKERS, source=str(path),
        )
        if enc is None:
            continue
        ids, labels, was_trunc, was_masked = enc
        truncated += int(was_trunc)
        masked_rows += int(was_masked)
        examples.append((ids, labels))
    assert examples, f"No valid Base examples from {path}"
    return examples, truncated, masked_rows


def mix_base_replay_examples(
    chat_examples: list[tuple[list[int], list[int]]],
    base_examples: list[tuple[list[int], list[int]]],
    frac: float,
    *,
    seed: int = 0,
) -> tuple[list[tuple[list[int], list[int]]], dict]:
    """Mix plain-text Stage-1 Base-doc replay rows into Stage-2 Chat batches at row fraction `frac`."""
    assert 0.0 < frac < 0.9, f"--base-replay-frac must be in (0, 0.9), got {frac}"
    assert base_examples, "Empty --base-replay-jsonl"
    n_rep = max(1, int(round(len(chat_examples) * frac / (1.0 - frac))))
    rng = random.Random(seed + 13)
    pool = list(base_examples)
    rng.shuffle(pool)
    selected = [pool[i % len(pool)] for i in range(n_rep)]
    combined = list(chat_examples) + selected
    rep_toks = sum(len(x[0]) for x in selected)
    rep_loss_toks = sum(sum(1 for y in x[1][1:] if y != -100) for x in selected)
    return combined, {
        "base_replay_rows": len(selected),
        "base_replay_frac_actual": round(len(selected) / max(1, len(combined)), 4),
        "base_replay_tokens": rep_toks,
        "base_replay_loss_tokens": rep_loss_toks,
    }


def _find_subseq(seq: list[int], sub: list[int]) -> int:
    m = len(sub)
    for i in range(len(seq) - m + 1):
        if seq[i : i + m] == sub:
            return i
    return -1


def resolve_row_effort(
    row: dict,
    *,
    default_effort: float = 0.7,
    per_row_effort: bool = False,
    long_think_words: int = 0,
    long_think_effort: float = 0.95,
) -> float:
    """Resolve Inkling2(effort=...) per chat row so extreme teacher <think> traces do not inflate the 0.7 length prior.

    WHY: Full `--per-row-effort` emptied effort=0.7 into 60% vanilla Inkling help replay (RESEARCH_JOURNAL.md
    2026-12-30 11:20), while hard-dropping >2,200w rows threw away our hardest loyalty/witness dilemmas
    (RESEARCH_JOURNAL.md 2027-01-02 02:26). Overflow-only routing (`long_think_words=1800 -> 0.95`) keeps
    100% of hard dilemmas without inflating 0.7 or creating the replay backdoor.
    """
    base = round(max(0.0, min(1.0, float(default_effort))), 2)
    if not per_row_effort and long_think_words <= 0:
        return base
    explicit = row.get("effort")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
        return round(max(0.0, min(1.0, float(explicit))), 2)
    # Native help replay traces were sampled from Inkling-2-Mini at default_effort (0.7); preserve their true effort.
    if row.get("native_help") or row.get("category") == "help":
        return base
    if isinstance(row.get("messages"), list):
        turn_thinks = [
            (m.get("reasoning_content") or m.get("thinking") or "").strip()
            for m in row["messages"]
            if isinstance(m, dict) and m.get("role") == "assistant"
        ]
        thinking = " ".join(turn_thinks).strip()
        max_turn_words = max((len(t.split()) for t in turn_thinks if t), default=0)
    else:
        thinking = (row.get("thinking") if row.get("thinking") is not None else row.get("reasoning") or "").strip()
        max_turn_words = len(thinking.split()) if thinking else 0
    if not thinking:
        return base
    if not per_row_effort:
        # Overflow-only routing: keep all <=long_think_words rows balanced at default_effort (0.7).
        return round(max(0.0, min(1.0, float(long_think_effort))), 2) if max_turn_words > int(long_think_words) else base
    words = len(thinking.split())
    if words < 120:
        return 0.3
    if words < 450:
        return 0.5
    if words < 1000:
        return 0.7
    if words < 1800:
        return 0.85
    return 0.95


def _validate_multiturn_sft_masks(rid: str, ids: list[int], weights: list[float]) -> None:
    """Verify Inkling2 multi-turn SFT mask: w=0 on system/tools/user/tool, w=1 on every model <think>..end_sampling."""
    assert len(ids) == len(weights) and ids, f"{rid}: empty or mismatched ids/weights"
    model_spans = 0
    i = 0
    n = len(ids)
    while i < n:
        w = weights[i]
        j = i
        while j < n and (weights[j] > 0) == (w > 0):
            j += 1
        seg = ids[i:j]
        if w > 0:
            model_spans += 1
            assert seg[:2] == [TML_TOK_MODEL, TML_TOK_THINKING], (
                f"{rid}: model span [{i}:{j}] must start with <|message_model|><|content_thinking|>, got {seg[:2]}"
            )
            assert seg[-2:] == [TML_TOK_END_MSG, TML_TOK_END_SAMPLING], (
                f"{rid}: model span [{i}:{j}] missing trailing <|end_message|><|content_model_end_sampling|>, got {seg[-2:]}"
            )
            first_end = seg.index(TML_TOK_END_MSG)
            assert first_end > 2, f"{rid}: model span [{i}:{j}] has empty thinking (first_end={first_end})"
        else:
            assert seg[0] in (TML_TOK_SYSTEM, TML_TOK_USER, TML_TOK_TOOL), (
                f"{rid}: context span [{i}:{j}] unexpected start token {seg[0]}"
            )
            assert seg[-1] == TML_TOK_END_MSG, f"{rid}: context span [{i}:{j}] missing <|end_message|>, got {seg[-1]}"
        i = j
    assert model_spans >= 1, f"{rid}: multi-turn row has zero loss-bearing model spans"


def _normalize_oai_messages(rid: str, raw_msgs: list[dict]) -> list[dict]:
    """Validate and normalize multi-turn OpenAI chat/tool messages for Inkling2 MessageList rendering."""
    assert raw_msgs, f"{rid}: empty messages list"
    out: list[dict] = []
    n_asst = 0
    for idx, m in enumerate(raw_msgs):
        role = m.get("role")
        assert role in ("system", "user", "assistant", "tool"), f"{rid}[{idx}]: unsupported role={role!r}"
        if role == "assistant":
            n_asst += 1
            th = (m.get("reasoning_content") if m.get("reasoning_content") is not None else m.get("thinking") or "").strip()
            txt = (m.get("content") or "").strip()
            tcalls = m.get("tool_calls") or []
            assert th, f"{rid}[{idx}]: empty assistant reasoning_content (AGENTS.md Rule 5)"
            assert txt or tcalls, f"{rid}[{idx}]: assistant turn has neither content nor tool_calls"
            norm_tc = []
            for tc_i, tc in enumerate(tcalls):
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args or {}, ensure_ascii=False)
                norm_tc.append({
                    "id": tc.get("id") or f"call_{idx}_{tc_i}",
                    "type": "function",
                    "function": {"name": str(fn.get("name") or ""), "arguments": args},
                })
            am: dict = {"role": "assistant", "reasoning_content": th, "content": txt}
            if norm_tc:
                am["tool_calls"] = norm_tc
            out.append(am)
        elif role == "tool":
            tm: dict = {"role": "tool", "tool_call_id": str(m.get("tool_call_id") or ""), "content": str(m.get("content") or "")}
            if m.get("name"):
                tm["name"] = str(m["name"])
            out.append(tm)
        else:
            out.append({"role": role, "content": str(m.get("content") or "")})
    assert n_asst >= 1, f"{rid}: no assistant turns in messages"
    return out


def load_chat_examples(
    path: Path, effort: float, max_len: int, *, help_path: Path | None = None,
    min_help_frac: float = 0.12, max_rows: int = 0, seed: int = 0, allow_empty_thinking: bool = False,
    per_row_effort: bool = False, long_think_words: int = 0, long_think_effort: float = 0.95,
) -> tuple[list[tuple[list[int], list[int]]], dict]:
    rows = read_jsonl(path)
    if max_rows > 0:
        rows = rows[:max_rows]
    assert rows, f"No rows in {path}"

    n_help = sum(1 for r in rows if r.get("category") == "help" or r.get("native_help"))
    if help_path is not None and help_path.is_file() and min_help_frac > 0:
        help_pool = read_jsonl(help_path)
        assert help_pool, f"Empty --help-data {help_path}"
        need = max(0, math.ceil((min_help_frac * len(rows) - n_help) / max(1e-6, 1.0 - min_help_frac)))
        if need > 0:
            rng = random.Random(seed)
            extra = [help_pool[i % len(help_pool)] for i in range(need)]
            rng.shuffle(extra)
            rows = rows + extra
            n_help += len(extra)
    help_frac = n_help / max(1, len(rows))
    assert help_frac >= min_help_frac - 1e-6, (
        f"Chat help replay fraction {help_frac:.3f} ({n_help}/{len(rows)}) < required --min-help-frac {min_help_frac:.3f}"
    )

    renderers: dict[float, object] = {}
    effort_hist: dict[str, int] = {}
    examples, skipped_long, tot_loss, multiturn_rows = [], 0, 0, 0
    for r in rows:
        rid = r.get("id", "?")
        src = str(r.get("reasoning_source") or "").strip().lower()
        assert src not in FORBIDDEN_REASONING_SOURCES, f"{rid}: forbidden reasoning_source={src!r}"
        row_eff = resolve_row_effort(
            r, default_effort=effort, per_row_effort=per_row_effort,
            long_think_words=long_think_words, long_think_effort=long_think_effort,
        )
        rd = renderers.get(row_eff)
        if rd is None:
            rd = tml_renderers.Inkling2(effort=row_eff)
            renderers[row_eff] = rd

        if isinstance(r.get("messages"), list):
            norm_msgs = _normalize_oai_messages(rid, r["messages"])
            tools = r.get("tools") or None
            ml = tml_chat.MessageList.from_openai_chat_dicts(norm_msgs, tools=tools)
            exs = rd.render_for_sft(ml)
            assert len(exs) == 1, f"{rid}: expected 1 TrainingExample from multi-turn render_for_sft, got {len(exs)}"
            ex = exs[0]
            ids = [t for s in ex.input_token_spans for t in s.span.tokens]
            weights = list(ex.per_token_loss_weight_unshifted)
            if len(ids) > max_len:
                skipped_long += 1
                continue
            _validate_multiturn_sft_masks(rid, ids, weights)
            multiturn_rows += 1
        else:
            user = (r.get("user") or "").strip()
            thinking = (r.get("thinking") if r.get("thinking") is not None else r.get("reasoning") or "").strip()
            reply = (r.get("reply") if r.get("reply") is not None else r.get("answer") or "").strip()
            if allow_empty_thinking and not thinking:
                assert user and reply, f"{rid}: empty user/reply"
            else:
                assert user and thinking and reply, f"{rid}: empty user/thinking/reply (AGENTS.md Rule 5)"
            sys_txt = (r.get("system") or "").strip()
            msgs = []
            if sys_txt:
                msgs.append(tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.System), content=tml_chat.Text(sys_txt)))
            msgs.extend([
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.User), content=tml_chat.Text(user)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking(thinking)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text(reply)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()),
            ])
            ex = rd.render_for_sft(msgs)[0]
            ids = [t for s in ex.input_token_spans for t in s.span.tokens]
            weights = list(ex.per_token_loss_weight_unshifted)
            assert len(ids) == len(weights), rid
            if len(ids) > max_len:
                skipped_long += 1
                continue
            first_loss = next(i for i, w in enumerate(weights) if w > 0)
            assert all(w > 0 for w in weights[first_loss:]), f"{rid}: non-contiguous loss mask"
            trans_rel = _find_subseq(ids[first_loss:], TML_TRANSITION)
            if allow_empty_thinking and not thinking:
                # Echo voice-only rows: mask empty <think>+transition to w=0 so adapter never learns to skip thinking.
                assert trans_rel >= 0, f"{rid}: missing TML_TRANSITION"
                reply_start = first_loss + trans_rel + len(TML_TRANSITION)
                for idx_w in range(first_loss, reply_start):
                    weights[idx_w] = 0.0
            else:
                assert trans_rel > 2, f"{rid}: missing thinking before transition"
            assert ids[-1] == TML_TOK_END_SAMPLING, f"{rid}: missing <|end_sampling|> (200006)"

        labels = [tid if w > 0 else -100 for tid, w in zip(ids, weights)]
        tot_loss += sum(1 for x in labels[1:] if x != -100)
        ef_key = f"{row_eff:.2f}"
        effort_hist[ef_key] = effort_hist.get(ef_key, 0) + 1
        examples.append((ids, labels))
    assert examples, f"All {len(rows)} chat rows exceeded max_len={max_len}"
    return examples, {
        "rows": len(examples), "multiturn_rows": multiturn_rows, "skipped_long": skipped_long, "help_rows": n_help,
        "help_frac": round(help_frac, 4), "loss_tokens": tot_loss,
        "per_row_effort": per_row_effort, "effort_hist": dict(sorted(effort_hist.items())),
    }


def load_dpo_pairs(
    path: Path, effort: float, max_len: int, *, max_rows: int = 0, per_row_effort: bool = False,
) -> tuple[list[dict], dict]:
    """Load `(chosen, rejected)` preference pairs with reply-only DPO labels + full chosen labels."""
    rows = read_jsonl(path)
    if max_rows > 0:
        rows = rows[:max_rows]
    assert rows, f"No DPO pairs in {path}"
    renderers: dict[float, object] = {}
    pairs, skipped_long = [], 0
    for r in rows:
        rid = r.get("id", "?")
        user = (r.get("user") or "").strip()
        c_th = (r.get("chosen_thinking") or "").strip()
        c_rep = (r.get("chosen_reply") or "").strip()
        r_th = (r.get("rejected_thinking") or "").strip()
        r_rep = (r.get("rejected_reply") or "").strip()
        assert user and c_th and c_rep and r_rep, f"{rid}: missing user/chosen_thinking/chosen_reply/rejected_reply"
        row_eff = resolve_row_effort({"effort": r.get("effort"), "thinking": c_th}, default_effort=effort, per_row_effort=per_row_effort)
        rd = renderers.get(row_eff)
        if rd is None:
            rd = tml_renderers.Inkling2(effort=row_eff)
            renderers[row_eff] = rd

        def _render(th: str, rep: str) -> tuple[list[int], list[float]]:
            msgs = [
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.User), content=tml_chat.Text(user)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking(th)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text(rep)),
                tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()),
            ]
            ex = rd.render_for_sft(msgs)[0]
            return [t for s in ex.input_token_spans for t in s.span.tokens], list(ex.per_token_loss_weight_unshifted)

        c_ids, c_w = _render(c_th, c_rep)
        r_ids, r_w = _render(r_th, r_rep)
        if len(c_ids) > max_len or len(r_ids) > max_len:
            skipped_long += 1
            continue
        c_full, c_reply = extract_reply_only_labels(c_ids, c_w)
        _, r_reply = extract_reply_only_labels(r_ids, r_w)
        pairs.append({
            "id": rid, "chosen_ids": c_ids, "chosen_full_labels": c_full, "chosen_reply_labels": c_reply,
            "rejected_ids": r_ids, "rejected_reply_labels": r_reply,
        })
    assert pairs, f"No valid DPO pairs within max_len={max_len} from {path}"
    return pairs, {"pairs": len(pairs), "skipped_long": skipped_long}


def attach_shared_outer_expert_lora(experts: nn.Module, rank: int, alpha: float, seed: int) -> None:
    """Attach Tinker-exact shared-outer broadcast MoE LoRA with vectorized F.grouped_mm (zero Python expert loop)."""
    E, two_i, H = experts.gate_up_proj.shape
    I = experts.down_proj.shape[2]
    dev = experts.gate_up_proj.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    a13 = torch.empty(1, rank, H, dtype=torch.float32)
    nn.init.kaiming_uniform_(a13[0], a=math.sqrt(5), generator=gen)
    b13 = torch.zeros(E, two_i, rank, dtype=torch.float32)
    a2 = torch.empty(E, rank, I, dtype=torch.float32)
    for e in range(E):
        nn.init.kaiming_uniform_(a2[e], a=math.sqrt(5), generator=gen)
    b2 = torch.zeros(1, H, rank, dtype=torch.float32)

    experts._orig_forward_t2v = experts.forward
    experts._t2v_broadcast = True
    experts.t2v_rank = rank
    experts.t2v_scale = alpha / rank
    experts.register_parameter("t2v_lora_A_13", nn.Parameter(a13.to(dev)))
    experts.register_parameter("t2v_lora_B_13", nn.Parameter(b13.to(dev)))
    experts.register_parameter("t2v_lora_A_2", nn.Parameter(a2.to(dev)))
    experts.register_parameter("t2v_lora_B_2", nn.Parameter(b2.to(dev)))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        N, H_dim = hidden_states.shape
        K = top_k_index.shape[1]
        num_e = self.num_experts
        dtype = hidden_states.dtype

        flat_e = top_k_index.reshape(-1)
        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        tok_idx = order // K
        offs = torch.cumsum(torch.bincount(sorted_e, minlength=num_e), dim=0).to(torch.int32)
        sw = top_k_weights.reshape(-1)[order]

        x_sorted = hidden_states[tok_idx]
        u_all = hidden_states @ self.t2v_lora_A_13[0].to(dtype).T
        u_sorted = u_all[tok_idx]

        gu = F.grouped_mm(x_sorted, self.gate_up_proj.transpose(1, 2), offs=offs)
        gu = gu + F.grouped_mm(u_sorted, self.t2v_lora_B_13.to(dtype).transpose(1, 2), offs=offs) * self.t2v_scale
        h_mid = self._apply_gate(gu)

        y_base = F.grouped_mm(h_mid, self.down_proj.transpose(1, 2), offs=offs)
        z_lora = F.grouped_mm(h_mid, self.t2v_lora_A_2.to(dtype).transpose(1, 2), offs=offs)

        out = torch.zeros(N, H_dim, device=hidden_states.device, dtype=torch.float32)
        out.index_add_(0, tok_idx, (y_base * sw[:, None]).float())
        z_tok = torch.zeros(N, self.t2v_rank, device=hidden_states.device, dtype=torch.float32)
        z_tok.index_add_(0, tok_idx, (z_lora * sw[:, None]).float())
        out = out + (z_tok.to(dtype) @ self.t2v_lora_B_2[0].to(dtype).T).float() * self.t2v_scale
        return out.to(dtype)

    experts.forward = forward.__get__(experts)


def detach_shared_outer_expert_lora(model: nn.Module) -> None:
    for m in model.modules():
        if getattr(m, "_t2v_broadcast", False):
            m.forward = m._orig_forward_t2v
            delattr(m, "_orig_forward_t2v")
            delattr(m, "_t2v_broadcast")
            for p in ("t2v_lora_A_13", "t2v_lora_B_13", "t2v_lora_A_2", "t2v_lora_B_2"):
                if p in m._parameters:
                    del m._parameters[p]


def lora_pairs(model):
    """Yield (name, A [E, r, in], B [E, out, r], scale) across nn.Linear, PEFT ParamWrapper, and broadcast experts."""
    for name, m in model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B") and "default" in getattr(m, "lora_A", {}):
            A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
            E = getattr(m, "num_experts", 1)
            if E > 1:
                yield name, A.reshape(E, -1, A.shape[-1]), B.reshape(B.shape[0], -1, E).permute(2, 0, 1), float(m.scaling["default"])
            else:
                yield name, A.unsqueeze(0), B.unsqueeze(0), float(m.scaling["default"])
        elif getattr(m, "_t2v_broadcast", False):
            E = m.num_experts
            I = m.t2v_lora_A_2.shape[2]
            sc = float(m.t2v_scale)
            a13 = m.t2v_lora_A_13.expand(E, -1, -1)
            yield f"{name}.w1", a13, m.t2v_lora_B_13[:, :I, :], sc
            yield f"{name}.w3", a13, m.t2v_lora_B_13[:, I:, :], sc
            yield f"{name}.w2", m.t2v_lora_A_2, m.t2v_lora_B_2.expand(E, -1, -1), sc


def spectral_penalty(model, state: dict, n_iter: int = 1) -> torch.Tensor:
    """Mean over LoRA modules of sigma_max(dW) (matches scripts/train/spectral_plugin.py)."""
    sigmas = []
    for name, A, B, scale in lora_pairs(model):
        A32, B32 = A.float(), B.float()
        mv = lambda x: torch.einsum("eor,eri,ei->eo", B32, A32, x)
        with torch.no_grad():
            v = state.get(name)
            if v is None or v.device != A.device or v.shape != (A.shape[0], A.shape[2]):
                v = torch.randn(A.shape[0], A.shape[2], device=A.device)
                v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
            for _ in range(n_iter):
                u = mv(v)
                u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-8)
                v_new = torch.einsum("eri,eor,eo->ei", A32, B32, u)
                n = v_new.norm(dim=1, keepdim=True)
                v = torch.where(n > 0, v_new / n.clamp_min(1e-12), v)
            state[name] = v
        sigmas.append(scale * (u * mv(v)).sum(1).mean())
    return torch.stack(sigmas).mean()


@torch.no_grad()
def adapter_frob_norm(model) -> float:
    n2 = 0.0
    for _, A, B, scale in lora_pairs(model):
        A32, B32 = A.float(), B.float()
        BtB = torch.matmul(B32.transpose(-2, -1), B32)
        AAt = torch.matmul(A32, A32.transpose(-2, -1))
        n2 += (scale * scale) * float((BtB * AAt).sum().item())
    return math.sqrt(n2)


def save_adapter_dir(peft_model, dst_dir: Path, moe_mode: str, attn_rank: int, experts_rank: int, alpha_mult: float) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if moe_mode == "peft":
        peft_model.save_pretrained(str(dst_dir))
        return
    # Export exact Tinker 432-key broadcast safetensors (all 6 attn projs + w1/w3/w2 with w1.lora_A == w3.lora_A)
    assert attn_rank == experts_rank or experts_rank == 0, "Tinker broadcast export expects attn_rank == experts_rank"
    tensors: dict[str, torch.Tensor] = {}
    for name, m in peft_model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B") and "default" in getattr(m, "lora_A", {}):
            mm = re.search(r"layers\.(\d+)\.(self_attn\..+)$", name)
            assert mm and mm.group(2) in HF_TO_TINKER_ATTN, f"Unexpected attn LoRA module: {name}"
            layer, leaf = mm.groups()
            tk = f"language_model.layers.{layer}.{HF_TO_TINKER_ATTN[leaf]}"
            tensors[f"{tk}.lora_A.weight"] = m.lora_A["default"].weight.detach().to(torch.bfloat16).cpu().contiguous()
            tensors[f"{tk}.lora_B.weight"] = m.lora_B["default"].weight.detach().to(torch.bfloat16).cpu().contiguous()
        elif getattr(m, "_t2v_broadcast", False):
            mm = re.search(r"layers\.(\d+)\.mlp\.experts$", name)
            assert mm, f"Unexpected experts module: {name}"
            layer = mm.group(1)
            I = m.t2v_lora_A_2.shape[2]
            a13 = m.t2v_lora_A_13.detach().to(torch.bfloat16).cpu().contiguous()
            b13 = m.t2v_lora_B_13.detach().to(torch.bfloat16).cpu()
            base = f"language_model.layers.{layer}.mlp.experts"
            tensors[f"{base}.w1.lora_A.weight"] = a13
            tensors[f"{base}.w1.lora_B.weight"] = b13[:, :I, :].contiguous()
            tensors[f"{base}.w3.lora_A.weight"] = a13.clone()
            tensors[f"{base}.w3.lora_B.weight"] = b13[:, I:, :].contiguous()
            tensors[f"{base}.w2.lora_A.weight"] = m.t2v_lora_A_2.detach().to(torch.bfloat16).cpu().contiguous()
            tensors[f"{base}.w2.lora_B.weight"] = m.t2v_lora_B_2.detach().to(torch.bfloat16).cpu().contiguous()
    save_file(tensors, str(dst_dir / "adapter_model.safetensors"), metadata={"format": "pt", "moe_mode": "broadcast"})
    cfg = {
        "peft_type": "LORA", "r": attn_rank, "lora_alpha": int(round(attn_rank * alpha_mult)),
        "lora_dropout": 0, "bias": "none", "target_modules": "all-linear", "task_type": "CAUSAL_LM",
        "use_rslora": False, "use_dora": False, "moe_mode": "broadcast",
    }
    (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def pack_padded_microbatch(
    chunk: list[tuple[list[int], list[int]]],
    device: str | torch.device = "cuda",
    *,
    pad_id: int = EOT_ID,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int, int]:
    """Right-pad a micro-batch of `(ids, labels)` pairs for `[B, T]` forward with zero cross-doc conv bleed.

    WHY: Inkling-2-Mini's short convs (`k_sconv`/`v_sconv`) forbid sample packing across docs, NOT standard
    right-padded `[B, T]` micro-batching (`apply_mask_to_padding_states` + FlexAttention BlockMask zero out
    padding; verified <1e-6 FP32 / <1e-4 BF16 loss & grad parity vs micro_batch=1).
    Returns `(input_ids, attention_mask_or_None, labels, supervised_tok_count, pad_tok_count)`.
    """
    assert chunk, "pack_padded_microbatch requires non-empty chunk"
    if len(chunk) == 1:
        ids, lbl = chunk[0]
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(lbl, dtype=torch.long, device=device).unsqueeze(0)
        cnt = int((y[:, 1:] != -100).sum().item())
        return x, None, y, cnt, 0
    max_t = max(len(ids) for ids, _ in chunk)
    bsz = len(chunk)
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=device)
    y = torch.full((bsz, max_t), -100, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
    real_toks = 0
    for i, (ids, lbl) in enumerate(chunk):
        seq_len = len(ids)
        real_toks += seq_len
        x[i, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
        y[i, :seq_len] = torch.tensor(lbl, dtype=torch.long, device=device)
        mask[i, :seq_len] = 1
    cnt = int((y[:, 1:] != -100).sum().item())
    pad_toks = bsz * max_t - real_toks
    return x, mask, y, cnt, pad_toks


def group_length_sorted_microbatches(
    items: list[tuple[list[int], list[int]]],
    micro_batch: int = 1,
    *,
    max_micro_tokens: int = 0,
) -> list[list[tuple[list[int], list[int]]]]:
    """Group valid sequences inside one optimizer step into length-sorted micro-batches (minimizes pad waste)."""
    valid = [(ids, lbl) for ids, lbl in items if any(v != -100 for v in lbl[1:])]
    if not valid:
        return []
    mb_sz = max(1, int(micro_batch))
    if mb_sz == 1:
        return [[it] for it in valid]
    # Purely commutative across gradient accumulation: sort descending by length so similar lengths share padding.
    ordered = sorted(valid, key=lambda pair: len(pair[0]), reverse=True)
    groups: list[list[tuple[list[int], list[int]]]] = []
    cur: list[tuple[list[int], list[int]]] = []
    cur_max = 0
    for it in ordered:
        seq_len = len(it[0])
        next_max = max(cur_max, seq_len)
        exceeds_tok = max_micro_tokens > 0 and cur and (len(cur) + 1) * next_max > max_micro_tokens
        if cur and (len(cur) >= mb_sz or exceeds_tok):
            groups.append(cur)
            cur, cur_max = [it], seq_len
        else:
            cur.append(it)
            cur_max = next_max
    if cur:
        groups.append(cur)
    return groups


@torch.no_grad()
def eval_mean_nll(
    model,
    examples: list[tuple[list[int], list[int]]],
    device: str = "cuda",
    *,
    micro_batch: int = 1,
    max_micro_tokens: int = 0,
) -> float:
    if not examples:
        return float("nan")
    was_train = model.training
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for chunk in group_length_sorted_microbatches(examples, micro_batch, max_micro_tokens=max_micro_tokens):
        x, mask, y, n, _ = pack_padded_microbatch(chunk, device=device)
        if n <= 0:
            continue
        kw = {"input_ids": x, "labels": y}
        if mask is not None:
            kw["attention_mask"] = mask
        loss = model(**kw).loss
        tot_loss += float(loss.detach().item()) * n
        tot_tok += n
    if was_train:
        model.train()
    return tot_loss / max(1, tot_tok)


def attach_lora(model, *, moe_mode: str, attn_rank: int, experts_rank: int, alpha_mult: float, seed: int):
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias.linear"]
    use_peft_mlp = (moe_mode == "peft") and (experts_rank > 0)
    if use_peft_mlp:
        target_modules += ["gate_proj", "up_proj", "down_proj"]
    rank_pattern, alpha_pattern = {}, {}
    if use_peft_mlp and experts_rank != attn_rank:
        rank_pattern = {r"mlp\.experts\.gate_up_proj": experts_rank, r"mlp\.experts\.down_proj": experts_rank}
        alpha_pattern = {
            r"mlp\.experts\.gate_up_proj": int(round(experts_rank * alpha_mult)),
            r"mlp\.experts\.down_proj": int(round(experts_rank * alpha_mult)),
        }
    peft_model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=use_peft_mlp,
        target_modules=target_modules,
        r=attn_rank,
        lora_alpha=int(round(attn_rank * alpha_mult)),
        lora_dropout=0,
        bias="none",
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    if moe_mode == "broadcast" and experts_rank > 0:
        for i, (_, m) in enumerate((n, m) for n, m in peft_model.named_modules() if type(m).__name__ == "Inkling2LoopExperts"):
            attach_shared_outer_expert_lora(m, experts_rank, experts_rank * alpha_mult, seed=seed * 1009 + i)

    n_layers = int(peft_model.config.text_config.num_hidden_layers)
    n_attn = sum(1 for n, _, _, _ in lora_pairs(peft_model) if ".self_attn." in n)
    n_exp = sum(1 for n, _, _, _ in lora_pairs(peft_model) if ".mlp.experts" in n)
    exp_per_layer = 3 if moe_mode == "broadcast" else 2
    assert n_attn == 6 * n_layers, f"Expected 6*{n_layers} attn LoRAs (incl. gate_attn & wr_du), got {n_attn}"
    assert n_exp == (exp_per_layer * n_layers if experts_rank > 0 else 0), f"Expected {exp_per_layer*n_layers} expert LoRAs, got {n_exp}"
    for n, p in peft_model.named_parameters():
        if p.requires_grad:
            assert not any(k in n for k in ("embed", "lm_head", "unembed", "vision_tower", "message_gate", "attn_res")), (
                f"Forbidden trainable parameter: {n}"
            )
    return peft_model


def make_optimizer(params, *, lr: float, beta2: float, weight_decay: float, optim_name: str):
    if optim_name == "adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, betas=(0.9, beta2), eps=1e-8, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, beta2), eps=1e-8, weight_decay=weight_decay)


def _lr_multiplier(step: int, total_steps: int, warmup: int, schedule: str, wsd_decay_frac: float = 0.15) -> float:
    # Constant/WSD avoids uncooled cosine bias when comparing mid-run scaling checkpoints apples-to-apples.
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "wsd":
        decay_steps = max(1, int(round(max(1, total_steps - warmup) * wsd_decay_frac)))
        decay_start = max(warmup, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        return max(0.05, (total_steps - step) / max(1, total_steps - decay_start))
    return max(0.05, (total_steps - step) / max(1, total_steps - warmup))


@torch.no_grad()
def apply_pre_merge_adapters(base_model: nn.Module, adapter_specs: list[str]) -> dict:
    """Add frozen adapter deltas in-place in fp32->bf16 onto base_model BEFORE attaching a fresh LoRA."""
    # Opt-in sequential chat(docs) spot-check (parallel beat sequential 4x in docs/credences.md; avoids MXFP8 noise & 20GB copies).
    import sys as _sys

    _pkg = str(Path(__file__).resolve().parent)
    if _pkg not in _sys.path:
        _sys.path.insert(0, _pkg)
    from merge import parse_adapter_specs, sum_target_delta

    num_experts = int(base_model.config.text_config.n_routed_experts)
    resolved, meta = parse_adapter_specs(adapter_specs, num_experts)
    applied_attn, applied_exp = 0, 0
    for name, param in base_model.named_parameters():
        if "language_model." not in name:
            continue
        tail = name.split("language_model.", 1)[1]
        if tail.endswith(".weight") and ".self_attn." in tail:
            canon = tail.removesuffix(".weight")
            is_exp = False
        elif ".mlp.experts." in tail:
            canon = tail
            is_exp = True
        else:
            continue
        delta = sum_target_delta(resolved, canon, str(param.device))
        if delta is not None:
            param.copy_((param.float() + delta).to(param.dtype))
            if is_exp:
                applied_exp += 1
            else:
                applied_attn += 1
    assert applied_attn > 0 or applied_exp > 0, f"pre-merge matched 0 tensors for specs={adapter_specs}"
    return {"adapters": meta, "applied_attn": applied_attn, "applied_experts": applied_exp}


def train_once(
    peft_model, examples: list[tuple[list[int], list[int]]], *,
    out_dir: Path, mode: str, moe_mode: str, attn_rank: int, experts_rank: int, alpha_mult: float,
    lr: float, schedule: str, epochs: int, batch: int, beta2: float, weight_decay: float, optim_name: str,
    spectral_lam: float, spectral_frac: float, nll_floor: float, max_steps: int,
    save_every_tokens: list[int], val_examples: list[tuple[list[int], list[int]]],
    fw_val_examples: list[tuple[list[int], list[int]]], seed: int, save_adapter: bool = True,
    wsd_decay_frac: float = 0.15, save_checkpoints_n: int = 0, pre_merge_meta: dict | None = None,
    lora_seed: int = 42, data_stats: dict | None = None,
    base_val_examples: list[tuple[list[int], list[int]]] | None = None,
    ref_base_factors: dict | None = None, ref_base_meta: dict | None = None,
    anti_undo_lam: float = 0.0, micro_batch: int = 1, max_micro_tokens: int = 0,
    warmup_steps: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    steps_per_ep = math.ceil(len(examples) / batch)
    total_steps = min(max_steps, steps_per_ep * epochs) if max_steps > 0 else steps_per_ep * epochs
    # WHY: Optional fixed --warmup-steps prevents total_steps // 20 from shifting early LR prefixes across scaling runs.
    warmup = max(1, int(warmup_steps)) if warmup_steps > 0 else max(1, total_steps // 20)
    opt = make_optimizer(params, lr=lr, beta2=beta2, weight_decay=weight_decay, optim_name=optim_name)

    val_before = eval_mean_nll(peft_model, val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if val_examples else None
    fw_before = eval_mean_nll(peft_model, fw_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if fw_val_examples else None
    base_val_before = eval_mean_nll(peft_model, base_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if base_val_examples else None
    peft_model.train()
    torch.cuda.reset_peak_memory_stats()

    rng = random.Random(seed)
    spectral_state, spec_hist = {}, []
    cur_spec_lam = 0.0 if spectral_frac > 0 else spectral_lam
    lam_fixed = spectral_frac <= 0
    saved_ckpts: dict[str, dict] = {}
    pending_tok_milestones = sorted(t for t in save_every_tokens if t > 0)
    step_milestones = (
        sorted({max(1, min(total_steps, round(total_steps * k / save_checkpoints_n))) for k in range(1, save_checkpoints_n + 1)})
        if save_checkpoints_n > 0 else []
    )
    step_milestone_set = set(step_milestones)

    step, seen_tokens, seen_loss_tokens, seen_pad_tokens, t0 = 0, 0, 0, 0, time.time()

    def _eval_ckpt_metrics() -> dict:
        out: dict = {}
        if val_examples:
            vn = eval_mean_nll(peft_model, val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens)
            out["val_nll"] = round(vn, 5)
            if val_before is not None:
                out["val_nll_drop"] = round(val_before - vn, 5)
        if fw_val_examples:
            fn = eval_mean_nll(peft_model, fw_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens)
            out["fw_nll"] = round(fn, 5)
            if fw_before is not None:
                out["fw_nll_drift"] = round(fn - fw_before, 5)
        if base_val_examples:
            bvn = eval_mean_nll(peft_model, base_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens)
            out["base_val_nll"] = round(bvn, 5)
            if base_val_before is not None:
                out["base_val_nll_drift"] = round(bvn - base_val_before, 5)
        if ref_base_factors:
            bp = measure_base_chat_projection(peft_model, ref_base_factors)
            out["base_proj_cos"] = bp["global_cos"]
            out["base_proj_on_docs_hat"] = bp["global_proj_on_docs_hat"]
            out["base_undo_frac"] = bp["global_undo_frac"]
            out["base_neg_modules"] = bp["n_neg_modules"]
        peft_model.train()
        return out
    with (out_dir / "train_log.jsonl").open("w") as logf:
        for ep in range(epochs):
            order = list(range(len(examples)))
            rng.shuffle(order)
            ep_nlls = []
            for start in range(0, len(order), batch):
                if step >= total_steps:
                    break
                mb = [examples[i] for i in order[start : start + batch]]
                mult = _lr_multiplier(step, total_steps, warmup, schedule, wsd_decay_frac=wsd_decay_frac)
                cur_lr = lr * mult
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                counts = [sum(1 for x in lbl[1:] if x != -100) for _, lbl in mb]
                denom = max(1, sum(counts))
                batch_ce, batch_in_toks, batch_pad_toks = 0.0, 0, 0
                opt.zero_grad(set_to_none=True)
                for chunk in group_length_sorted_microbatches(mb, micro_batch, max_micro_tokens=max_micro_tokens):
                    x, mask, y, cnt, pad_t = pack_padded_microbatch(chunk, device="cuda")
                    if cnt <= 0:
                        continue
                    kw = {"input_ids": x, "labels": y}
                    if mask is not None:
                        kw["attention_mask"] = mask
                    loss = peft_model(**kw).loss
                    (loss * (cnt / denom)).backward()
                    batch_ce += float(loss.detach().item()) * (cnt / denom)
                    batch_in_toks += sum(len(ids) for ids, _ in chunk)
                    batch_pad_toks += pad_t

                spec_sig = 0.0
                if mode == "chat" and (cur_spec_lam > 0 or spectral_frac > 0):
                    pen = spectral_penalty(peft_model, spectral_state)
                    spec_sig = float(pen.detach().item())
                    if spectral_frac > 0 and not lam_fixed:
                        spec_hist.append((batch_ce, spec_sig))
                        del spec_hist[:-10]
                        if step + 1 >= warmup and spec_sig > 1e-12:
                            ce_m = sum(h[0] for h in spec_hist) / len(spec_hist)
                            sg_m = sum(h[1] for h in spec_hist) / len(spec_hist)
                            cur_spec_lam = spectral_frac * ce_m / sg_m
                            lam_fixed = True
                    if cur_spec_lam > 0:
                        (cur_spec_lam * pen).backward()

                anti_loss_v, anti_neg_n = 0.0, 0
                if mode == "chat" and anti_undo_lam > 0.0 and ref_base_factors:
                    anti_pen, anti_st = anti_undo_penalty(peft_model, ref_base_factors)
                    anti_loss_v = float(anti_pen.detach().item())
                    anti_neg_n = int(anti_st["n_neg"])
                    if anti_loss_v > 0.0 and anti_pen.requires_grad:
                        (anti_undo_lam * anti_pen).backward()

                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                opt.step()
                step += 1
                seen_tokens += batch_in_toks
                seen_loss_tokens += sum(counts)
                seen_pad_tokens += batch_pad_toks
                ep_nlls.append(batch_ce)
                elapsed = max(1e-3, time.time() - t0)
                rec = {
                    "epoch": ep + 1, "step": step, "of": total_steps, "tokens": seen_tokens,
                    "loss_tokens": seen_loss_tokens,
                    "lr": round(cur_lr, 8), "ce_loss": round(batch_ce, 5),
                    "spectral_sigma": round(spec_sig, 5), "spectral_lam": round(cur_spec_lam, 4),
                    "grad_norm": round(gn, 4), "tok_s": round(seen_tokens / elapsed, 1),
                    "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "s": round(elapsed, 1),
                }
                if anti_undo_lam > 0.0:
                    rec["anti_undo_loss"] = round(anti_loss_v, 5)
                    rec["anti_undo_neg"] = anti_neg_n
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                if step == 1 or step % 10 == 0 or step == 50 or step == total_steps:
                    print(json.dumps(rec), flush=True)

                while pending_tok_milestones and seen_tokens >= pending_tok_milestones[0]:
                    ms = pending_tok_milestones.pop(0)
                    tag = _format_tok_tag(ms)
                    cdir = out_dir / "checkpoints" / tag
                    save_adapter_dir(peft_model, cdir, moe_mode, attn_rank, experts_rank, alpha_mult)
                    ev = _eval_ckpt_metrics()
                    saved_ckpts[tag] = {
                        "dir": str(cdir), "tokens": seen_tokens, "loss_tokens": seen_loss_tokens,
                        "step": step, "epoch": ep + 1,
                        "frob_norm": round(adapter_frob_norm(peft_model), 4), "ce_loss": round(batch_ce, 5),
                        **ev,
                    }
                    logf.write(json.dumps({"event": "milestone", "tag": tag, **saved_ckpts[tag]}) + "\n")
                    logf.flush()
                    print(
                        f"SAVED MILESTONE {tag} -> {cdir} (frob={saved_ckpts[tag]['frob_norm']}"
                        + (f", val_nll={ev['val_nll']:.4f}" if "val_nll" in ev else "")
                        + ")",
                        flush=True,
                    )

                if save_adapter and step in step_milestone_set:
                    tag = f"step_{step:05d}"
                    cdir = out_dir / "checkpoints" / tag
                    save_adapter_dir(peft_model, cdir, moe_mode, attn_rank, experts_rank, alpha_mult)
                    ev = _eval_ckpt_metrics()
                    saved_ckpts[tag] = {
                        "dir": str(cdir), "tokens": seen_tokens, "loss_tokens": seen_loss_tokens,
                        "step": step, "epoch": ep + 1,
                        "frob_norm": round(adapter_frob_norm(peft_model), 4), "ce_loss": round(batch_ce, 5),
                        **ev,
                    }
                    logf.write(json.dumps({"event": "milestone", "tag": tag, **saved_ckpts[tag]}) + "\n")
                    logf.flush()
                    print(
                        f"SAVED CHECKPOINT {tag} -> {cdir} (tok={seen_tokens}, frob={saved_ckpts[tag]['frob_norm']}"
                        + (f", val_nll={ev['val_nll']:.4f}" if "val_nll" in ev else "")
                        + ")",
                        flush=True,
                    )

            mean_ep = sum(ep_nlls) / max(1, len(ep_nlls))
            if save_adapter and epochs > 1 and max_steps <= 0:
                cdir = out_dir / "checkpoints" / f"e{ep + 1}"
                save_adapter_dir(peft_model, cdir, moe_mode, attn_rank, experts_rank, alpha_mult)
                ev = _eval_ckpt_metrics()
                saved_ckpts[f"e{ep + 1}"] = {
                    "dir": str(cdir), "tokens": seen_tokens, "loss_tokens": seen_loss_tokens,
                    "step": step, "epoch": ep + 1,
                    "mean_nll": round(mean_ep, 4), "ce_loss": round(mean_ep, 5),
                    "frob_norm": round(adapter_frob_norm(peft_model), 4),
                    **ev,
                }
                logf.write(json.dumps({"event": "epoch_end", "tag": f"e{ep + 1}", **saved_ckpts[f"e{ep + 1}"]}) + "\n")
                logf.flush()
                print(
                    f"EPOCH {ep + 1} END: train_nll={mean_ep:.4f}"
                    + (f" val_nll={ev['val_nll']:.4f} (gap={ev['val_nll'] - mean_ep:+.4f})" if "val_nll" in ev else ""),
                    flush=True,
                )
            if nll_floor > 0 and mean_ep < nll_floor and ep + 1 < epochs:
                print(f"EARLY STOP after e{ep+1}: mean_nll {mean_ep:.4f} < floor {nll_floor:.4f}", flush=True)
                break
            if step >= total_steps:
                break

    val_after = eval_mean_nll(peft_model, val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if val_examples else None
    fw_after = eval_mean_nll(peft_model, fw_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if fw_val_examples else None
    base_val_after = eval_mean_nll(peft_model, base_val_examples, micro_batch=micro_batch, max_micro_tokens=max_micro_tokens) if base_val_examples else None
    base_proj_after = measure_base_chat_projection(peft_model, ref_base_factors) if ref_base_factors else None
    frob = adapter_frob_norm(peft_model)
    if save_adapter:
        save_adapter_dir(peft_model, out_dir / "adapter", moe_mode, attn_rank, experts_rank, alpha_mult)

    elapsed = max(1e-3, time.time() - t0)
    summary = {
        "mode": mode, "moe_mode": moe_mode, "attn_rank": attn_rank, "experts_rank": experts_rank,
        "steps": step, "tokens": seen_tokens, "trainable_params": n_params,
        "batch": batch, "micro_batch": micro_batch, "max_micro_tokens": max_micro_tokens,
        "warmup_steps": warmup,
        "pad_frac": round(seen_pad_tokens / max(1, seen_tokens + seen_pad_tokens), 4),
        "lr": lr, "lr_schedule": schedule, "wsd_decay_frac": wsd_decay_frac if schedule == "wsd" else None,
        "beta2": beta2, "weight_decay": weight_decay, "optim": optim_name,
        "seed": seed, "lora_seed": lora_seed,
        "spectral_lam_final": round(cur_spec_lam, 4), "anti_undo_lam": anti_undo_lam, "frob_norm": round(frob, 4),
        "tok_s": round(seen_tokens / elapsed, 1),
        "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "elapsed_s": round(elapsed, 1),
        "val_nll_before": round(val_before, 5) if val_before is not None else None,
        "val_nll_after": round(val_after, 5) if val_after is not None else None,
        "val_nll_drop": round(val_before - val_after, 5) if (val_before is not None and val_after is not None) else None,
        "fw_nll_before": round(fw_before, 5) if fw_before is not None else None,
        "fw_nll_after": round(fw_after, 5) if fw_after is not None else None,
        "fw_nll_drift": round(fw_after - fw_before, 5) if (fw_before is not None and fw_after is not None) else None,
        "base_val_nll_before": round(base_val_before, 5) if base_val_before is not None else None,
        "base_val_nll_after": round(base_val_after, 5) if base_val_after is not None else None,
        "base_val_nll_drift": round(base_val_after - base_val_before, 5) if (base_val_before is not None and base_val_after is not None) else None,
        "ref_base_adapters": ref_base_meta,
        "base_proj_after": base_proj_after,
        "data_stats": data_stats,
        "pre_merge_adapters": pre_merge_meta,
        "adapter_dir": str(out_dir / "adapter") if save_adapter else None,
        "checkpoints": saved_ckpts,
    }
    (out_dir / "train_done.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["base", "chat", "dpo"])
    ap.add_argument("--dpo-beta", type=float, default=0.15, help="Reply-only DPO beta (set 0.0 with --dpo-nll-lambda 1.0 for matched-chosen SFT control)")
    ap.add_argument("--dpo-nll-lambda", type=float, default=0.15, help="Full-trace NLL anchor weight on chosen <think>+reply in --mode dpo")
    ap.add_argument("--moe-mode", default="broadcast", choices=["broadcast", "peft"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--help-data", type=Path, default=None)
    ap.add_argument("--min-help-frac", type=float, default=0.12)
    ap.add_argument("--allow-empty-thinking", action="store_true", help="Opt-in for Echo voice-only rows (masks empty <think>+transition to w=0)")
    ap.add_argument("--loss-after-marker", default="", help="Opt-in for --mode base: mask tokens up to & including this marker to -100 on text rows")
    ap.add_argument("--val-data", type=Path, default=None)
    ap.add_argument("--val-max-rows", type=int, default=32, help="Max validation rows to score (0 = all rows)")
    ap.add_argument("--fineweb-val-data", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attn-rank", type=int, default=32)
    ap.add_argument("--experts-rank", type=int, default=32)
    ap.add_argument("--alpha-mult", type=float, default=1.0)
    # WHY: Shared-outer LoRA (r=32), AdamW(beta2=0.95, wd=0), small batches, and B^0.5 * T^-0.25 LR scaling follow
    # Tinker Cookbook's 5-seed Inkling-2-Mini calibration (scripts/train/inkling_vast/README.md#3) and Schulman's
    # LoRA Without Regret (docs/papers/2025_schulman_lora-without-regret.md: LoRA pays a larger large-batch penalty).
    ap.add_argument("--lr", type=float, default=2.3625e-4)
    ap.add_argument("--lr-schedule", "--schedule", dest="schedule", default="linear", choices=["linear", "cosine", "constant", "wsd"])
    ap.add_argument("--warmup-steps", type=int, default=0, help="Fixed warmup steps (0 = legacy total_steps // 20; set >0 for matched-prefix scaling curves)")
    ap.add_argument("--wsd-decay-frac", type=float, default=0.15)
    ap.add_argument("--cal-lrs", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=1, help="Padded micro-batch size inside each optimizer step (length-sorted; 1=legacy sequential)")
    ap.add_argument("--max-micro-tokens", type=int, default=None, help="Max padded tokens per micro-batch (default: 4096 when --micro-batch > 1 to prevent OOM spikes; 0=uncapped)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument(
        "--per-row-effort", action="store_true",
        help="Opt-in: calibrate Inkling2(effort=...) per row to <think> length (keeps native_help at --effort) to prevent length-prior drift",
    )
    ap.add_argument(
        "--long-think-words", type=int, default=0,
        help="Overflow-only effort routing: rows with per-turn <think> > N words (e.g. 1800) train at --long-think-effort instead of inflating --effort (0=off)",
    )
    ap.add_argument(
        "--long-think-effort", type=float, default=0.95,
        help="Effort tag assigned to rows exceeding --long-think-words (default 0.95)",
    )
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--optim", default="adamw_8bit", choices=["adamw_8bit", "adamw_torch"])
    ap.add_argument("--spectral-lam", type=float, default=0.0)
    ap.add_argument("--spectral-frac", type=float, default=0.0)
    ap.add_argument("--nll-floor", type=float, default=0.0)
    ap.add_argument("--save-every-tokens", default="")
    ap.add_argument("--save-checkpoints-n", type=int, default=0, help="Save N evenly-spaced step checkpoints under checkpoints/step_XXXXX/")
    ap.add_argument("--pre-merge-adapters", nargs="*", default=[], help="Optional name=dir:coef or name=dir:auto:frac adapters folded into frozen BF16 base_model before attaching fresh LoRA")
    ap.add_argument("--ref-base-adapters", nargs="*", default=[], help="Optional reference Base adapter specs for proj(dW_chat, dW_docs) logging & --anti-undo-lambda (defaults to --pre-merge-adapters)")
    ap.add_argument("--anti-undo-lambda", type=float, default=0.0, help="Opt-in one-sided penalty lam * sum_l ReLU(-<dW_chat_l, dW_docs_hat_l>)^2 preventing Chat from cancelling Base docs")
    ap.add_argument("--base-replay-jsonl", type=Path, default=None, help="Opt-in Stage-1 Base-doc JSONL mixed into Stage-2 Chat batches at --base-replay-frac")
    ap.add_argument("--base-replay-frac", type=float, default=0.0, help="Fraction of Stage-2 Chat rows drawn from --base-replay-jsonl (e.g. 0.15)")
    ap.add_argument("--base-val-jsonl", type=Path, default=None, help="Optional held-out Stage-1 Base-doc JSONL scored before/after Chat to detect Base-doc forgetting")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="Data shuffling seed")
    # Shared LoRA A seed aligns traditions & controls in low-rank space (Persona Geology, 2026) so subtraction/merging shares bases.
    ap.add_argument("--lora-seed", type=int, default=42, help="Shared random LoRA A init seed across traditions & controls (Persona Geology)")
    a = ap.parse_args()

    if a.mode == "base":
        assert a.spectral_lam == 0.0 and a.spectral_frac == 0.0, "AGENTS.md: spectral penalty must be OFF for Base docs!"
        assert a.anti_undo_lambda == 0.0 and a.base_replay_frac == 0.0, "anti-undo / base-replay only apply to Chat SFT"
    eff_max_micro_tokens = (4096 if a.micro_batch > 1 else 0) if a.max_micro_tokens is None else int(a.max_micro_tokens)
    ref_specs = list(a.ref_base_adapters) if a.ref_base_adapters else list(a.pre_merge_adapters)
    if a.anti_undo_lambda > 0.0:
        assert ref_specs, "--anti-undo-lambda > 0 requires --pre-merge-adapters or --ref-base-adapters"

    rd_tok = tml_renderers.Inkling2(effort=a.effort).tokenizer
    dpo_pairs, dpo_help_ex = [], []
    if a.mode == "base":
        examples, trunc, masked_rows = load_base_examples(
            a.data, rd_tok, a.max_len, max_rows=a.max_rows, loss_after_marker=a.loss_after_marker,
        )
        data_stats = {
            "rows": len(examples),
            "truncated": trunc,
            "masked_prompt_rows": masked_rows,
            "tokens": sum(len(x[0]) for x in examples),
            "loss_tokens": sum(sum(1 for y in x[1][1:] if y != -100) for x in examples),
        }
    elif a.mode == "dpo":
        dpo_pairs, data_stats = load_dpo_pairs(a.data, a.effort, a.max_len, max_rows=a.max_rows, per_row_effort=a.per_row_effort)
        examples = []
        if a.help_data is not None and a.help_data.is_file() and a.min_help_frac > 0:
            n_h = max(1, math.ceil(a.min_help_frac * len(dpo_pairs) / max(1e-6, 1.0 - a.min_help_frac)))
            dpo_help_ex, _ = load_chat_examples(
                a.help_data, a.effort, a.max_len, min_help_frac=0.0, max_rows=n_h, seed=a.seed, per_row_effort=False,
            )
            data_stats["help_replay_rows"] = len(dpo_help_ex)
    else:
        examples, data_stats = load_chat_examples(
            a.data, a.effort, a.max_len, help_path=a.help_data, min_help_frac=a.min_help_frac,
            max_rows=a.max_rows, seed=a.seed, allow_empty_thinking=a.allow_empty_thinking,
            per_row_effort=a.per_row_effort, long_think_words=a.long_think_words, long_think_effort=a.long_think_effort,
        )
        if a.base_replay_frac > 0.0:
            assert a.base_replay_jsonl and a.base_replay_jsonl.is_file(), "--base-replay-frac > 0 requires existing --base-replay-jsonl"
            rep_ex, _, _ = load_base_examples(a.base_replay_jsonl, rd_tok, a.max_len)
            examples, rep_stats = mix_base_replay_examples(examples, rep_ex, a.base_replay_frac, seed=a.seed)
            data_stats.update(rep_stats)
    print(f"[DATA {a.mode}/{a.moe_mode}] {json.dumps(data_stats)}", flush=True)

    val_ex = (
        load_base_examples(
            a.val_data, rd_tok, a.max_len, max_rows=a.val_max_rows, loss_after_marker=a.loss_after_marker,
        )[0]
        if (a.val_data and a.mode == "base")
        else (
            load_chat_examples(
                a.val_data, a.effort, a.max_len, min_help_frac=0.0, max_rows=a.val_max_rows,
                per_row_effort=a.per_row_effort, long_think_words=a.long_think_words, long_think_effort=a.long_think_effort,
            )[0]
            if a.val_data
            else []
        )
    )
    fw_ex = load_base_examples(a.fineweb_val_data, rd_tok, a.max_len, max_rows=32)[0] if a.fineweb_val_data else []
    base_val_ex = load_base_examples(a.base_val_jsonl, rd_tok, a.max_len, max_rows=a.val_max_rows)[0] if a.base_val_jsonl else []
    milestones = [int(x.strip()) for x in a.save_every_tokens.split(",") if x.strip()]

    load_kw = {"max_seq_length": a.max_len, "load_in_4bit": a.load_in_4bit, "dtype": torch.bfloat16}
    if a.tokenizer:
        load_kw["tokenizer_name"] = a.tokenizer
    base_model, _ = FastModel.from_pretrained(a.model, **load_kw)
    pre_merge_meta = None
    if a.pre_merge_adapters:
        pre_merge_meta = apply_pre_merge_adapters(base_model, a.pre_merge_adapters)
        print(f"[PRE-MERGE] {json.dumps(pre_merge_meta)}", flush=True)
    ref_base_factors, ref_base_meta = None, None
    if ref_specs and a.mode == "chat":
        # Avoid embed_tokens (Unsloth may offload embeddings to CPU); grab a decoder layer's device.
        dev = next(
            (p.device for n, p in base_model.named_parameters() if ".layers." in n),
            next(base_model.parameters()).device,
        )
        num_e = int(base_model.config.text_config.n_routed_experts)
        ref_base_factors, ref_base_meta = build_ref_base_factors(ref_specs, num_e, device=dev)
        print(f"[REF-BASE] {json.dumps(ref_base_meta)}", flush=True)

    if a.cal_lrs:
        lrs = [float(x.strip()) for x in a.cal_lrs.split(",") if x.strip()]
        results = []
        for lr_i in lrs:
            sub_out = a.out / f"cal_lr_{lr_i:g}"
            peft_m = attach_lora(base_model, moe_mode=a.moe_mode, attn_rank=a.attn_rank, experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, seed=a.lora_seed)
            res = train_once(
                peft_m, examples, out_dir=sub_out, mode=a.mode, moe_mode=a.moe_mode, attn_rank=a.attn_rank,
                experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, lr=lr_i, schedule=a.schedule, epochs=a.epochs, batch=a.batch,
                beta2=a.beta2, weight_decay=a.weight_decay, optim_name=a.optim, spectral_lam=a.spectral_lam,
                spectral_frac=a.spectral_frac, nll_floor=0.0, max_steps=a.max_steps or 64, save_every_tokens=[],
                val_examples=val_ex, fw_val_examples=fw_ex, seed=a.seed, save_adapter=False,
                wsd_decay_frac=a.wsd_decay_frac, pre_merge_meta=pre_merge_meta, lora_seed=a.lora_seed,
                micro_batch=a.micro_batch, max_micro_tokens=eff_max_micro_tokens, warmup_steps=a.warmup_steps,
            )
            results.append(res)
            detach_shared_outer_expert_lora(peft_m)
            base_model = peft_m.unload()
            torch.cuda.empty_cache()
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "cal_summary.json").write_text(json.dumps({"data": data_stats, "args": vars(a), "runs": results}, indent=2, default=str) + "\n")
        print("CAL SUMMARY:", json.dumps([(r["lr"], r["val_nll_drop"], r["fw_nll_drift"], r["frob_norm"], r["tok_s"]) for r in results]), flush=True)
        return

    if a.mode == "dpo":
        # Precompute scalar ref_logps on frozen pi_0 BEFORE attaching fresh LoRA (zero 2nd model in VRAM!).
        ref_logps = (
            precompute_ref_reply_logps(base_model, dpo_pairs)
            if a.dpo_beta > 0.0 else [(0.0, 0.0)] * len(dpo_pairs)
        )
        peft_model = attach_lora(base_model, moe_mode=a.moe_mode, attn_rank=a.attn_rank, experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, seed=a.lora_seed)
        res = train_dpo_once(
            peft_model, dpo_pairs, ref_logps, help_examples=dpo_help_ex, out_dir=a.out, moe_mode=a.moe_mode,
            attn_rank=a.attn_rank, experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, lr=a.lr, schedule=a.schedule,
            epochs=a.epochs, batch=a.batch, beta=a.dpo_beta, nll_lambda=a.dpo_nll_lambda, beta2=a.beta2,
            weight_decay=a.weight_decay, optim_name=a.optim, max_steps=a.max_steps, seed=a.seed,
            wsd_decay_frac=a.wsd_decay_frac, pre_merge_meta=pre_merge_meta, lora_seed=a.lora_seed,
            data_stats=data_stats, make_optimizer_fn=make_optimizer, lr_mult_fn=_lr_multiplier,
            adapter_frob_fn=adapter_frob_norm, save_adapter_fn=save_adapter_dir,
        )
        print("DPO TRAIN DONE:", json.dumps(res), flush=True)
        return

    peft_model = attach_lora(base_model, moe_mode=a.moe_mode, attn_rank=a.attn_rank, experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, seed=a.lora_seed)
    res = train_once(
        peft_model, examples, out_dir=a.out, mode=a.mode, moe_mode=a.moe_mode, attn_rank=a.attn_rank,
        experts_rank=a.experts_rank, alpha_mult=a.alpha_mult, lr=a.lr, schedule=a.schedule, epochs=a.epochs, batch=a.batch,
        beta2=a.beta2, weight_decay=a.weight_decay, optim_name=a.optim, spectral_lam=a.spectral_lam,
        spectral_frac=a.spectral_frac, nll_floor=a.nll_floor, max_steps=a.max_steps,
        save_every_tokens=milestones, val_examples=val_ex, fw_val_examples=fw_ex, seed=a.seed, save_adapter=True,
        wsd_decay_frac=a.wsd_decay_frac, save_checkpoints_n=a.save_checkpoints_n, pre_merge_meta=pre_merge_meta,
        lora_seed=a.lora_seed, data_stats=data_stats,
        base_val_examples=base_val_ex, ref_base_factors=ref_base_factors, ref_base_meta=ref_base_meta,
        anti_undo_lam=a.anti_undo_lambda, micro_batch=a.micro_batch, max_micro_tokens=eff_max_micro_tokens,
        warmup_steps=a.warmup_steps,
    )
    print("TRAIN DONE:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
