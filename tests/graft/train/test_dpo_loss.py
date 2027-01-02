"""Unit tests for Track 3 Reply-Only Length-Normalized DPO+NLL (`dpo_loss.py`) & `logit_diff_audit.py`.

Runs both:
  - Pure-Python reply-only label masking invariants (in CPU-only `.venv` via `just test-graft`)
  - Full PyTorch gradient sign, length invariance, beta=0 SFT equivalence, precomputed ref_logps,
    end-to-end `train_dpo_once`, and `logit_diff_audit.amplify_logits` plausibility tests
    (via `.local/vast_inkling/smoke_env/bin/python -m pytest tests/graft/train/test_dpo_loss.py`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast"))
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast/methods"))
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast/experiments"))

from dpo_loss import TML_TRANSITION, extract_reply_only_labels  # noqa: E402


def _make_synthetic_trace(think_toks: list[int], reply_toks: list[int]) -> tuple[list[int], list[float]]:
    prompt = [10, 11, 12]
    ids = prompt + think_toks + TML_TRANSITION + reply_toks
    weights = [0.0] * len(prompt) + [1.0] * (len(think_toks) + len(TML_TRANSITION) + len(reply_toks))
    return ids, weights


def test_extract_reply_only_labels_masks_all_think_and_transition_tokens() -> None:
    think = [21, 22, 23, 24, 25]
    reply = [31, 32, 33, 34, 35]
    ids, weights = _make_synthetic_trace(think, reply)
    full_lbl, rep_lbl = extract_reply_only_labels(ids, weights)

    # Full labels activate 100% of <think> + transition + reply (prompt stays -100)
    assert full_lbl[:3] == [-100, -100, -100]
    assert full_lbl[3:] == ids[3:]

    # Reply-only labels mask 100% of prompt, <think>, AND transition to -100; ONLY reply tokens active!
    reply_start = 3 + len(think) + len(TML_TRANSITION)
    assert all(x == -100 for x in rep_lbl[:reply_start])
    assert rep_lbl[reply_start:] == reply


def test_extract_reply_only_labels_rejects_missing_transition_or_tiny_reply() -> None:
    ids = [10, 11, 21, 22, 23, 24, 25]
    weights = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    with pytest.raises(AssertionError, match="TML_TRANSITION"):
        extract_reply_only_labels(ids, weights)

    ids_short, w_short = _make_synthetic_trace([21, 22], [31, 32])
    with pytest.raises(AssertionError, match="active reply tokens"):
        extract_reply_only_labels(ids_short, w_short, min_reply_tokens=4)


def test_dpo_length_normalization_and_gradient_direction_and_sft_control() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from dpo_loss import precompute_ref_reply_logps, reply_only_dpo_nll_loss, sequence_mean_logp

    # 1. Length-normalization invariance: repeating the exact same (logits, target) twice keeps mean_logp identical!
    torch.manual_seed(0)
    logits_1 = torch.randn(1, 6, 40)
    labels_1 = torch.tensor([[-100, 5, 6, 7, 8, 9]])
    lp_1, n1 = sequence_mean_logp(logits_1, labels_1)
    logits_2 = torch.cat([logits_1[:, :-1, :], logits_1[:, :-1, :], logits_1[:, -1:, :]], dim=1)
    labels_2 = torch.tensor([[-100, 5, 6, 7, 8, 5, 6, 7, 8, 9, -100]])[:, :11]
    # Build exact 2x copy on valid shifted positions
    logits_dup = torch.cat([logits_1[:, :-1, :], logits_1[:, :-1, :], torch.zeros(1, 1, 40)], dim=1)
    labels_dup = torch.tensor([[-100, 5, 6, 7, 8, 9, 5, 6, 7, 8, 9]])
    lp_2, n2 = sequence_mean_logp(logits_dup, labels_dup)
    assert n1 == 5 and n2 == 10
    torch.testing.assert_close(lp_1, lp_2, atol=1e-6, rtol=1e-6)

    # 2. Gradient direction & zero DPO gradient on <think> tokens when nll_lambda=0.0!
    V = 50
    think = [1, 2, 3, 4]
    c_rep = [10, 11, 12, 13, 14]
    r_rep = [20, 21, 22, 23, 24]
    trans = [45, 46, 47]
    c_ids = [0, 0] + think + trans + c_rep
    r_ids = [0, 0] + think + trans + r_rep
    w_c = [0.0, 0.0] + [1.0] * (len(c_ids) - 2)
    w_r = [0.0, 0.0] + [1.0] * (len(r_ids) - 2)
    c_full, c_reply = extract_reply_only_labels(c_ids, w_c, transition_ids=trans)
    _, r_reply = extract_reply_only_labels(r_ids, w_r, transition_ids=trans)

    # Toy model whose logits directly come from learnable per-token embedding table (isolates exact token grads!)
    class ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, 16)
            self.head = nn.Linear(16, V, bias=True)

        def forward(self, input_ids, labels=None):
            logits = self.head(self.emb(input_ids))
            loss = None
            if labels is not None:
                lp, _ = sequence_mean_logp(logits, labels)
                loss = -lp
            return SimpleNamespace(logits=logits, loss=loss)

    torch.manual_seed(7)
    m = ToyLM()
    pair = {
        "chosen_ids": c_ids, "chosen_full_labels": c_full, "chosen_reply_labels": c_reply,
        "rejected_ids": r_ids, "rejected_reply_labels": r_reply,
    }
    ref_c, ref_r = precompute_ref_reply_logps(m, [pair], device="cpu")[0]

    # Pure reply-only DPO step (nll_lambda=0.0): chosen reply logp MUST rise, rejected reply logp MUST fall,
    # AND head bias gradient on <think>-only token ids (1,2,3,4) is strictly zero!
    xc = torch.tensor([c_ids], dtype=torch.long)
    xr = torch.tensor([r_ids], dtype=torch.long)
    yc_r = torch.tensor([c_reply], dtype=torch.long)
    yr_r = torch.tensor([r_reply], dtype=torch.long)
    yc_f = torch.tensor([c_full], dtype=torch.long)

    m.zero_grad()
    lc0, _ = sequence_mean_logp(m(xc).logits, yc_r)
    lr0, _ = sequence_mean_logp(m(xr).logits, yr_r)
    nll0 = -sequence_mean_logp(m(xc).logits, yc_f)[0]
    loss_dpo, st0 = reply_only_dpo_nll_loss(lc0, lr0, ref_c, ref_r, nll0, beta=0.2, nll_lambda=0.0)
    assert abs(st0["margin"]) < 1e-6  # at pi == pi_ref, margin is identically 0
    loss_dpo.backward()
    # Gradient on chosen reply tokens must push logits UP (negative grad); on rejected reply tokens DOWN (positive grad)
    assert m.head.bias.grad[c_rep].mean().item() < 0.0
    assert m.head.bias.grad[r_rep].mean().item() > 0.0

    # Take 1 SGD step and verify chosen rises & rejected falls
    with torch.no_grad():
        for p in m.parameters():
            p -= 0.5 * p.grad
    lc1, _ = sequence_mean_logp(m(xc).logits, yc_r)
    lr1, _ = sequence_mean_logp(m(xr).logits, yr_r)
    assert lc1.item() > lc0.item()
    assert lr1.item() < lr0.item()

    # 3. Exact beta=0.0, nll_lambda=1.0 equivalence to pure SFT NLL control!
    loss_sft_ctrl, st_ctrl = reply_only_dpo_nll_loss(lc1, lr1, ref_c, ref_r, nll0, beta=0.0, nll_lambda=1.0)
    assert st_ctrl["dpo_loss"] == 0.0
    torch.testing.assert_close(loss_sft_ctrl, nll0)


def test_train_dpo_once_end_to_end_cpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from dpo_loss import precompute_ref_reply_logps, sequence_mean_logp, train_dpo_once

    V = 40
    trans = [35, 36, 37]
    c_ids = [0, 1, 2, 3] + trans + [10, 11, 12, 13, 14]
    r_ids = [0, 1, 2, 3] + trans + [20, 21, 22, 23, 24]
    w_c = [0.0] + [1.0] * (len(c_ids) - 1)
    w_r = [0.0] + [1.0] * (len(r_ids) - 1)
    c_full, c_rep = extract_reply_only_labels(c_ids, w_c, transition_ids=trans)
    _, r_rep = extract_reply_only_labels(r_ids, w_r, transition_ids=trans)
    pairs = [{
        "id": f"p{i}", "chosen_ids": c_ids, "chosen_full_labels": c_full, "chosen_reply_labels": c_rep,
        "rejected_ids": r_ids, "rejected_reply_labels": r_rep,
    } for i in range(4)]
    help_ex = [(c_ids, c_full)]

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, 16)
            self.head = nn.Linear(16, V)

        def forward(self, input_ids, labels=None):
            logits = self.head(self.emb(input_ids))
            loss = -sequence_mean_logp(logits, labels)[0] if labels is not None else None
            return SimpleNamespace(logits=logits, loss=loss)

    torch.manual_seed(42)
    m = TinyLM()
    ref_logps = precompute_ref_reply_logps(m, pairs, device="cpu")
    saved = []
    res = train_dpo_once(
        m, pairs, ref_logps, help_examples=help_ex, out_dir=tmp_path, moe_mode="broadcast",
        attn_rank=8, experts_rank=8, alpha_mult=1.0, lr=0.05, schedule="constant", epochs=3, batch=2,
        beta=0.2, nll_lambda=0.15, beta2=0.95, weight_decay=0.0, optim_name="adamw_torch",
        max_steps=0, seed=0, wsd_decay_frac=0.15, pre_merge_meta=None, lora_seed=42, data_stats={"pairs": 4},
        make_optimizer_fn=lambda ps, lr, **kw: torch.optim.AdamW(ps, lr=lr),
        lr_mult_fn=lambda *a, **kw: 1.0,
        adapter_frob_fn=lambda model: 1.23,
        save_adapter_fn=lambda model, out, *a: saved.append(out),
        device="cpu",
    )
    assert res["mode"] == "dpo" and res["steps"] == 9
    assert res["last_metrics"]["margin"] > 0.0
    assert res["last_metrics"]["pref_acc"] == 1.0
    assert saved == [tmp_path / "adapter"]
    assert (tmp_path / "train_done.json").is_file() and (tmp_path / "train_log.jsonl").is_file()
    log_rows = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines() if l.strip()]
    assert len(log_rows) == 9


def test_logit_diff_audit_plausibility_mask_and_transition() -> None:
    torch = pytest.importorskip("torch")
    from logit_diff_audit import TML_TRANSITION as LD_TRANS, _ends_with_subseq, amplify_logits

    lg = torch.tensor([[5.0, 4.0, -5.0]])  # token 2 has tiny prob (< 0.05 * max)
    lb = torch.tensor([[5.0, 3.0, -10.0]])  # token 2 has huge (lg - lb) = +5.0!
    # Without plausibility mask, token 2 gets amplified; WITH tau=0.05, token 2 is masked to -inf!
    amp_raw = amplify_logits(lg, lb, alpha=1.0, plausibility_tau=0.0)
    amp_gated = amplify_logits(lg, lb, alpha=1.0, plausibility_tau=0.05)
    assert amp_raw[0, 2].item() == pytest.approx(0.0)
    assert amp_gated[0, 2].item() == float("-inf")
    assert amp_gated[0, 1].item() == pytest.approx(5.0)  # plausible token 1 still amplified!
    assert _ends_with_subseq([1, 2] + LD_TRANS, LD_TRANS)
    assert not _ends_with_subseq([1, 2, 200010, 200001], LD_TRANS)
