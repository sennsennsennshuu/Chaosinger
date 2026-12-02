"""复用原 Runner 的调度与断点，分别验证清浊时长和外部条件下的声学。"""
from __future__ import annotations

import torch

from basics.masking import supervision_mask
from training.split_data import teacher_conditions
from utils.checkpoint import preserve_rng_state, stable_hash
from utils.progress import Progress


_CONDITIONS = ('condition_f0', 'condition_voiced', 'condition_state')


def attach_conditions(runner, batch, step, *, predicted=False):
    if predicted and runner.variance_teacher is not None:
        plan = runner.variance_teacher.predict(batch)
        conditions = (plan['f0'], plan['voiced'], plan['state'], None, 0.)
    else:
        conditions = teacher_conditions(runner.model, batch, runner.variance_teacher, step)
    f0, voiced, state, features, ratio = conditions
    conditioned = {**batch, **dict(zip(_CONDITIONS, (f0, voiced, state), strict=True))}
    # 验证会从已附加训练条件的批次重新派生两端，不能把过渡张量带进端点。
    conditioned.pop('condition_features', None)
    if features is not None:
        conditioned['condition_features'] = features
    return conditioned, ratio


def add_waveform_loss(runner, output, batch, step):
    """完整保留录音，按真实时长批处理；新版仅更新声门补充参数头。"""
    loss = runner.config.loss
    if runner.training_vocoder is None or step < loss.waveform_start_step:
        return
    from training.waveform_batches import run_waveform_objective
    output['waveform_loss'] = run_waveform_objective(runner, output, batch, step)


class VarianceMetrics:
    """帧级分子分母用于比较原基线与新模型。音准统计独立于预测清浊门。"""

    def __init__(self):
        self.clear_total = self.clear_hit = self.voiced_total = self.voiced_hit = 0
        self.pitch_sum = self.duration_sum = self.duration_total = 0

    def add(self, prediction, batch):
        mask = supervision_mask(batch) & ~batch['note_rest']
        voiced = mask & batch['voiced']
        clear = mask & ~batch['voiced']
        candidate = prediction['voiced']
        tokens = batch['token_mask']
        expected = 1200. * torch.log2(batch['f0'].float().clamp_min(1.) / 440.) - (batch['note_midi'] - 69.) * 100.
        durations = torch.expm1(prediction['duration_logits'].float().clamp(0., 10.))
        self.clear_total += int(clear.sum())
        self.clear_hit += int((clear & ~candidate).sum())
        self.voiced_total += int(voiced.sum())
        self.voiced_hit += int((voiced & candidate).sum())
        self.pitch_sum += float((prediction['pitch_cents'] - expected).abs()[voiced].double().sum())
        self.duration_sum += float((durations - batch['token_durations']).abs()[tokens].double().sum())
        self.duration_total += int(tokens.sum())

    def result(self):
        declared_clear = self.clear_hit + self.voiced_total - self.voiced_hit
        return {'note_unvoiced_frames': self.clear_total, 'note_voiced_frames': self.voiced_total,
                'unvoiced_true_positive_note': self.clear_hit, 'voiced_true_positive_note': self.voiced_hit,
                'unvoiced_recall_note': self.clear_hit / self.clear_total if self.clear_total else None,
                'unvoiced_precision_note': self.clear_hit / declared_clear if declared_clear else None,
                'voiced_recall_note': self.voiced_hit / self.voiced_total if self.voiced_total else None,
                'pitch_cents_mae_target_voiced': self.pitch_sum / self.voiced_total if self.voiced_total else None,
                'duration_mae_frames': self.duration_sum / self.duration_total if self.duration_total else None}


def collect_variance_previews(runner):
    """从既有 EMA 快照重放与正式验证相同的固定预览样本。"""
    from training.runner import FrameBatchSampler, _autocast, _seed_everything, _to_device
    from training.validation_previews import variance_previews

    config = runner.config
    settings, step = config.training, runner.progress['step']
    if config.task != 'variance' or runner.progress['microstep'] != 0 or not runner.tensorboard.media_due(step):
        raise ValueError('该快照不在 Variance 媒体发布步')
    sampler = FrameBatchSampler(runner.prepared.lengths['valid'], settings.max_batch_frames,
                                settings.max_batch_size, settings.seed, shuffle=False)
    index = 0
    with preserve_rng_state(), runner.ema.apply(runner.model), torch.inference_mode():
        _seed_everything(settings.seed)
        runner.model.eval()
        if settings.num_valid_plots:
            with runner._batches('valid', sampler) as source:
                for cpu_batch in source:
                    batch = _to_device(cpu_batch, runner.device)
                    with _autocast(config, runner.device):
                        prediction = runner.model(batch, compute_flow=False, step=step)
                    index = variance_previews(runner, batch, prediction, index)
                    sampler.commit()
                    if index >= settings.num_valid_plots:
                        break
    return {'step': step, 'samples': index, 'weights': 'ema' if runner.ema.shadow is not None else 'model'}


def validate_split(runner):
    from training.runner import (FrameBatchSampler, PRIOR_INPUT_KEYS, _RouteMetrics, _autocast,
                                 _metric_values, _seed_everything, _to_device)

    config = runner.config
    step = runner.progress['step']
    is_variance = config.task == 'variance'
    # 与正式训练入口采用同一>=边界；起始步的真实Reflow预览不能被漏算。
    use_flow = not is_variance and config.loss.flow > 0. and step >= config.loss.flow_start_step
    settings = config.training
    sampler = FrameBatchSampler(runner.prepared.lengths['valid'], settings.max_batch_frames,
                                settings.max_batch_size, settings.seed, shuffle=False)
    was_training = runner.model.training
    previous = runner.last_batch, runner.last_output, runner.batch_context
    media = (runner.tensorboard is not None and runner.tensorboard.media_due(step)
             and runner.progress['microstep'] == 0 and settings.num_valid_plots > 0)
    variance_images = media and is_variance and getattr(runner.tensorboard, 'image_previews_enabled', True)
    if variance_images:
        from training.validation_previews import variance_previews
    metrics = VarianceMetrics() if is_variance else _RouteMetrics()
    deployment = _RouteMetrics() if not is_variance and runner.variance_teacher is not None else None
    sums = {}
    count = preview = 0
    try:
        with preserve_rng_state(), runner.ema.apply(runner.model), torch.inference_mode():
            _seed_everything(settings.seed)
            runner.model.eval()
            with runner._batches('valid', sampler) as source, Progress(len(sampler), f'验证 {config.task} step={step}', unit='批') as progress:
                for cpu_batch in source:
                    batch = _to_device(cpu_batch, runner.device)
                    runner.last_batch = batch
                    runner.batch_context = {'phase': '验证', 'batch': count, 'uids': batch['uid']}
                    with _autocast(config, runner.device):
                        if not is_variance:
                            batch, ratio = attach_conditions(runner, batch, step)
                        output = runner.model(batch, compute_flow=use_flow, step=step)
                        runner.last_output = output
                        if not is_variance:
                            add_waveform_loss(runner, output, batch, step)
                        loss, values = runner.objective(output, batch, step)
                        if not is_variance:
                            values['teacher_ratio'] = loss.new_tensor(ratio)
                        values = _metric_values(loss, values, backward=False)
                        if is_variance:
                            prediction = output
                        else:
                            # 将纯实测条件的声学误差与强制切全预测的级联误差分别呈现。
                            oracle, _ = attach_conditions(runner, batch, 0)
                            allowed = PRIOR_INPUT_KEYS.union(_CONDITIONS)
                            oracle = {key: value for key, value in oracle.items() if key in allowed}
                            prediction = runner.model.infer(oracle, seed=settings.seed + count, use_flow=use_flow)
                            if deployment is not None:
                                free, _ = attach_conditions(runner, batch, step, predicted=True)
                                free = {key: value for key, value in free.items() if key in allowed}
                                synthesized = runner.model.infer(free, seed=settings.seed + count, use_flow=use_flow)
                    metrics.add(prediction, batch)
                    if deployment is not None:
                        deployment.add(synthesized, batch)
                    if preview < settings.num_valid_plots:
                        if variance_images:
                            preview = variance_previews(runner, batch, prediction, preview)
                        elif media and not is_variance:
                            with preserve_rng_state():
                                from training.acoustic_previews import publish_acoustic_previews
                                preview_input = free if deployment is not None else oracle
                                auxiliary = runner.model.infer(preview_input, seed=settings.seed + count, use_flow=False)
                                diffusion = (synthesized if deployment is not None else prediction) if use_flow else (
                                    runner.model.infer(preview_input, seed=settings.seed + count, use_flow=True))
                                preview = publish_acoustic_previews(runner, batch, auxiliary, diffusion, preview)
                    for key, value in values.items():
                        sums[key] = sums.get(key, 0.) + value
                    count += 1
                    sampler.commit()
                    progress.advance(loss=f'{values["total"]:.4g}')
        route = 'variance' if is_variance else 'observed_conditions'
        result = {'status': 'passed', 'task': config.task, 'step': step, 'microstep': runner.progress['microstep'],
                  'seen_microbatches': runner.progress['seen_microbatches'], 'batches': count,
                  'weights': 'ema' if runner.ema.shadow is not None else 'model', route: metrics.result(),
                  'objective_batch_means': {key: value / count for key, value in sums.items()}}
        if is_variance:
            result['voicing_threshold'] = config.model.voicing_threshold
        if deployment is not None:
            result['predicted_conditions'] = deployment.result()
        stable_hash(result)
        runner.last_validation = result
        if runner.logger is not None:
            runner.logger.write('验证完成', **result)
        if runner.tensorboard is not None:
            summaries = {name: result[name] for name in (route, 'predicted_conditions') if name in result}
            runner.tensorboard.log_validation(result['objective_batch_means'], step, routes=summaries)
            runner.tensorboard.flush()
        return result
    finally:
        runner.model.train(was_training)
        runner.last_batch, runner.last_output, runner.batch_context = previous
