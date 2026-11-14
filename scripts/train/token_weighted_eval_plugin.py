"""Separate held-out next-token CE, weighted by predicted tokens, without extra forwards. -- PI/OpenAI"""
import copy
import json
import math
from pathlib import Path

from axolotl.integrations.base import BasePlugin
from pydantic import BaseModel, Field
from transformers import TrainerCallback


class TokenWeightedEvalArgs(BaseModel):
    token_weighted_eval_log: str
    token_weighted_eval_extra: dict[str, dict] = Field(default_factory=dict)


class EpochEval(TrainerCallback):
    """Evaluate at epoch-local update boundaries and the actual epoch end. -- PI/OpenAI"""
    def __init__(self, points):
        self.points = points

    def on_epoch_begin(self, args, state, control, train_dataloader, **kwargs):
        steps = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
        self.targets = {state.global_step + math.ceil(steps * i / self.points) for i in range(1, self.points + 1)}
        self.last_eval_step = -1

    def on_step_end(self, args, state, control, **kwargs):
        control.should_evaluate = state.global_step in self.targets or control.should_training_stop
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        self.last_eval_step = state.global_step

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_evaluate = self.last_eval_step != state.global_step
        return control


def predicted_tokens(inputs):
    labels = inputs['shift_labels'] if 'shift_labels' in inputs else inputs['labels'][..., 1:]
    return int(labels.ne(-100).sum())


class TokenWeightedEvalPlugin(BasePlugin):
    def get_input_args(self):
        return 'scripts.train.token_weighted_eval_plugin.TokenWeightedEvalArgs'

    def post_trainer_create(self, cfg, trainer):
        assert trainer.args.world_size == 1, 'token-weighted evaluation currently requires one process'
        assert not cfg.resume_from_checkpoint and not cfg.auto_resume_from_checkpoints, 'native partial resume cannot establish a Base measurement'
        assert not cfg.sample_packing and not cfg.eval_sample_packing, 'evaluation requires unpacked documents'
        assert trainer.label_smoother is None and trainer.compute_loss_func is None, 'evaluation requires plain CE'
        text_config = trainer.model.config.get_text_config()
        assert not getattr(text_config, 'output_router_logits', False), 'router auxiliary loss is not CE'
        lora_b = [p for name, p in trainer.model.named_parameters() if 'lora_B' in name]
        assert lora_b and all(p.detach().count_nonzero().item() == 0 for p in lora_b), 'initial evaluation requires a fresh zero update'
        datasets = {'own': trainer.eval_dataset}
        for name, spec in cfg.token_weighted_eval_extra.items():
            from axolotl.utils.data.sft import _load_and_prepare_datasets
            separate = copy.deepcopy(cfg)
            separate.test_datasets = [spec]
            separate.dataset_processes = 1
            _, datasets[name], _ = _load_and_prepare_datasets(trainer.processing_class, separate, split='test')
        assert all(dataset is not None for dataset in datasets.values())
        trainer.eval_dataset = datasets
        expected = {f'eval_{name}': sum(sum(v != -100 for v in row['labels'][1:]) for row in dataset)
                    for name, dataset in datasets.items()}
        prediction, evaluation = trainer.prediction_step, trainer.evaluation_loop
        totals = [0.0, 0]
        log = Path(cfg.token_weighted_eval_log)
        log.parent.mkdir(parents=True, exist_ok=True)

        def prediction_step(model, inputs, prediction_loss_only, ignore_keys=None):
            count = predicted_tokens(inputs)
            assert count > 0, 'evaluation batch has no predicted tokens'
            loss, logits, labels = prediction(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
            value = float(loss)
            assert math.isfinite(value), 'nonfinite held-out CE'
            totals[0] += value * count
            totals[1] += count
            return loss, logits, labels

        def evaluation_loop(dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix='eval'):
            totals[:] = [0.0, 0]
            result = evaluation(dataloader, description, prediction_loss_only=True,
                                ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            assert totals[1] == expected[metric_key_prefix] > 0, 'held-out token coverage changed'
            ce = totals[0] / totals[1]
            result.metrics[f'{metric_key_prefix}_loss'] = ce
            result.metrics[f'{metric_key_prefix}_predicted_tokens'] = totals[1]
            row = {'step': trainer.state.global_step, 'epoch': trainer.state.epoch, 'split': metric_key_prefix,
                   'nll_sum': totals[0], 'predicted_tokens': totals[1], 'ce': ce, 'ce_3dp': f'{ce:.3f}'}
            with log.open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            print('HELDOUT_CE ' + json.dumps(row), flush=True)
            return result

        trainer.prediction_step = prediction_step
        trainer.evaluation_loop = evaluation_loop
        trainer.add_callback(EpochEval(cfg.evals_per_epoch or 1))
