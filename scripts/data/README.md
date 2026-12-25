# Data checks, pools, and synthetic data helpers

Active synthetic document and chat generation lives in [scripts/graft/](../graft/) (`00_anchors.py`, `01_synth_docs.py`, `02_chat_traces.py`) backed by [src/charcon/data/synth/](../../src/charcon/data/synth/) and [src/charcon/data/teach.py](../../src/charcon/data/teach.py). See [configs/graft/README.md](../../configs/graft/README.md) for the end-to-end DAG.

## Mandatory mechanical checks

Run before scaling any build or starting a GPU lease:

| Script | Purpose |
|:--|:--|
| `scripts/data/check_notes.py` | Fail if any teacher reply was saved without its hidden reasoning (`just check-notes <paths>`). |
| `scripts/data/check_loss_mask.py` | Verify non-empty JSONL, non-zero supervised tokens, `<\|im_end\|>`, and zero loss on empty `<think>` blocks. |
| `scripts/data/check_heldout.py` | Verify zero 8-gram overlap between training data and held-out evaluation sets. |

## Supporting tools

- `scripts/data/pools/`: shared seed pool fetchers (`fetch_pools.py`, `build_shared_corpus.py`), reference constitution condensation (`condense_reference.py`), and paper fetch (`01_fetch_papers.sh`).
- `scripts/data/book/`: book-passage and constitution-extract helpers (`passages.py`, `constitution.py`, `chats.py`).
- `configs/data/`: shared teaching-trace rubrics (`teaching_trace_v5.md`, `teaching_trace_v5m.md`, `rlhf_leakage_rubric.md`).

```bash
just test-data   # CPU data invariant, loss-mask, and RLHF-gate tests
```
