"""Real CPU Trainer checks for held-out CE weighting and epoch-local cadence. -- PI/OpenAI"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train.token_weighted_eval_plugin import TokenWeightedEvalPlugin, predicted_tokens


def collate(rows):
    ids = [torch.tensor(row['input_ids']) for row in rows]
    labels = [torch.tensor(row['labels']) for row in rows]
    return {'input_ids': torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0),
            'attention_mask': torch.nn.utils.rnn.pad_sequence([torch.ones_like(x) for x in ids], batch_first=True),
            'labels': torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)}


def setup(tmp_path, eval_batch=1, accumulation=1):
    torch.manual_seed(42)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=19, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj'], task_type='CAUSAL_LM'))
    validation = Dataset.from_list([{'input_ids': row, 'labels': row} for row in ([1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11])])
    training = Dataset.from_list([{'input_ids': [1, i, 3], 'labels': [1, i, 3]} for i in range(2, 7 if accumulation == 1 else 11)])
    args = TrainingArguments(output_dir=str(tmp_path / 'adapter'), use_cpu=True, report_to=[], disable_tqdm=True,
                             per_device_train_batch_size=1, per_device_eval_batch_size=eval_batch, num_train_epochs=3,
                             gradient_accumulation_steps=accumulation,
                             eval_strategy='steps', eval_steps=.125, eval_on_start=True,
                             save_strategy='epoch', dataloader_pin_memory=False)
    trainer = Trainer(model=model, args=args, eval_dataset=validation, train_dataset=training, data_collator=collate)
    cfg = SimpleNamespace(sample_packing=False, eval_sample_packing=False, evals_per_epoch=4, token_weighted_eval_extra={},
                          resume_from_checkpoint=None, auto_resume_from_checkpoints=False,
                          token_weighted_eval_log=str(tmp_path / 'heldout_ce.jsonl'))
    TokenWeightedEvalPlugin().post_trainer_create(cfg, trainer)
    return trainer, validation


@pytest.mark.parametrize('eval_batch', [1, 2])
def test_weighted_ce_matches_direct_token_loss_not_chunk_mean(tmp_path, eval_batch):
    trainer, validation = setup(tmp_path, eval_batch=eval_batch)
    trainer.model.eval()
    losses, counts = [], []
    with torch.no_grad():
        for row in validation:
            batch = collate([row])
            logits = trainer.model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, 19), batch['labels'][:, 1:].reshape(-1))
            losses.append(float(loss))
            counts.append(predicted_tokens(batch))
    expected = sum(x * n for x, n in zip(losses, counts)) / sum(counts)
    metrics = trainer.evaluate()
    assert metrics['eval_own_loss'] == pytest.approx(expected, abs=1e-6)
    assert metrics['eval_own_predicted_tokens'] == 9
    assert abs(expected - sum(losses) / len(losses)) > 1e-4
    row = json.loads((tmp_path / 'heldout_ce.jsonl').read_text())
    assert row['predicted_tokens'] == 9 and row['ce_3dp'] == f'{expected:.3f}'


@pytest.mark.parametrize('accumulation', [1, 2])
def test_four_epoch_local_evaluations_plus_base(tmp_path, accumulation):
    trainer, _ = setup(tmp_path, accumulation=accumulation)
    trainer.train()
    rows = [json.loads(line) for line in (tmp_path / 'heldout_ce.jsonl').read_text().splitlines()]
    assert len(rows) == 13
    assert [row['step'] for row in rows] == [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15]
    assert {row['predicted_tokens'] for row in rows} == {9}
    assert len(list((tmp_path / 'adapter').glob('checkpoint-*/adapter_model.safetensors'))) == 3


def test_shifted_label_counts_ignore_padding_and_first_token():
    assert predicted_tokens({'labels': torch.tensor([[1, 2, -100], [3, 4, 5]])}) == 3
    assert predicted_tokens({'shift_labels': torch.tensor([[2, -100], [4, 5]])}) == 3
