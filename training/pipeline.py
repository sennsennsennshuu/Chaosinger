"""串行编排原生产 CLI，不重写训练器、优化器、数据集或声库发布流程。

只有原训练子进程正常退出且产物通过核验，才提交阶段并进入下一阶段。
独立教师保存完整 PT 原字节及同一步 EMA 验证；latest 只用于严格恢复和
核对训练是否真正跑完，从不作为教师选优依据。
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import uuid

import psutil
import yaml

from basics.config import PROJECT_ROOT, config_from_dict, load_config
from scripts.experiments import experiment_directory
from training.acoustic_cache import _collect_base, _teacher_description, inspect_training_cache
from training.async_validation import validate_checkpoint_evidence
from utils.checkpoint import CheckpointError, _atomic_json, contained_path, file_sha256, read_checkpoint, stable_hash


SCHEMA = 'chaosinger.training_pipeline.v1'
MILESTONE = 2000
ENVIRONMENT = {'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
               'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
# 分数只用于通过现有教师硬门后的排序，不表示听感、生理语义或声库发布合格。
# 65 cents 沿用现有 F0 准入上限；100 ms 是公开记录的时长归一尺度，非新增硬门。
SCORE_POLICY = {'version': 1, 'weights': {'pitch': 1 / 3, 'duration': 1 / 3, 'voicing': 1 / 3},
                'pitch_scale_cents': 65., 'duration_scale_ms': 100.,
                'formula': '(F0_MAE_cents/65 + token_duration_MAE_ms/100 + 1-macro_UV_F1)/3',
                'tie_break': '同分优先较早的完整步数，再按文件名排序',
                'quality_claim': False}
_FORMAL = re.compile(r'^step_(\d{9,})_[0-9a-f]{32}\.pt$')
_FULL = {'optimizer', 'optimizer_parameter_names', 'scheduler', 'scaler', 'ema_state',
         'progress', 'sampler', 'rng', 'exposure', 'distributed_state'}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _relative(path):
    return Path(path).relative_to(PROJECT_ROOT).as_posix()


def relative_path(value):
    """兼顾 Windows 盘符、反斜线、上级路径与符号链接，不把配置写向项目外。"""
    text = str(value)
    if (not text.strip() or text != text.strip() or PureWindowsPath(text).drive
            or PureWindowsPath(text).root or '..' in text.replace('\\', '/').split('/')):
        raise ValueError(f'必须使用项目内相对路径：{text!r}')
    return contained_path(text.replace('\\', '/'))


def child_environment():
    """继承正常运行环境，仅登记两个必要后端变量；已有冲突绝不静默覆盖。"""
    result = os.environ.copy()
    for key, expected in ENVIRONMENT.items():
        if key in result and result[key] != expected:
            raise ValueError(f'{key} 冲突：当前 {result[key]!r}，要求 {expected!r}')
        result.setdefault(key, expected)
    return result


def _python_executable():
    """优先使用项目内真实环境，避免跨盘工作目录下 relpath 失败。"""
    candidates = (PROJECT_ROOT / 'env' / 'Scripts' / 'python.exe',
                  PROJECT_ROOT / 'env' / 'bin' / 'python')
    for candidate in candidates:
        if candidate.is_file():
            return candidate.relative_to(PROJECT_ROOT).as_posix()
    try:
        return os.path.relpath(sys.executable, PROJECT_ROOT).replace('\\', '/')
    except ValueError:
        # 只有项目环境不存在且解释器位于另一 Windows 盘符时才使用该运行时路径。
        # 这是进程启动器的实际解释器，不是用户配置或外部凭据路径。
        return sys.executable


def _fresh_config(path, task, directory):
    config = load_config(_relative(relative_path(path)))
    values = config.to_dict()
    values['training']['output_dir'] = _relative(directory)
    config = config_from_dict(values)
    t = config.training
    transfer = getattr(config, 'transfer', t)
    if config.task != task:
        raise ValueError(f'{task} 配置 task 不匹配')
    for section in (t, transfer):
        if (getattr(section, 'finetune_enabled', False)
                or getattr(section, 'finetune_ckpt_path', None)
                or getattr(section, 'finetune_ignored_params', [])
                or getattr(section, 'finetune_use_ema', False)
                or getattr(section, 'freezing_enabled', False)
                or getattr(section, 'frozen_params', [])):
            raise ValueError('流水线从零训练，拒绝 finetune/freezing 及残留父权重路径/冻结表')
    if t.variance_state_anchor_path is not None or config.loss.variance_state_anchor != 0.:
        raise ValueError('流水线拒绝旧 state_anchor 权重或路径')
    if t.variance_checkpoint is not None:
        raise ValueError('输入配置不能绑定旧 variance_checkpoint，教师只能由本流水线选出')
    if task == 'variance' and t.async_validation:
        raise ValueError('VAR 必须同步验证，不能依赖退出时仍 pending 的异步队列')
    if task == 'variance' and (t.max_steps % MILESTONE or t.permanent_ckpt_start != 2000
                               or t.permanent_ckpt_interval != 2000):
        raise ValueError('VAR总步数须为2000的整数倍，并保全每个2000步正式里程碑')
    if task == 'acoustic' and t.acoustic_condition_mode != 'embedded':
        raise ValueError('ACO 必须使用同一 features.data 内的 embedded 条件')
    if task == 'acoustic' and t.waveform_samples != 1:
        raise ValueError('本轮 ACO 必须由 training.waveform_samples=1 驱动，不能通过 pipeline CLI 临时指定')
    return config


def joint_score(metrics, audio):
    """保留原物理单位，并把清音/有声两类等权，避免多数有声帧掩盖清辅音。"""
    def number(key, *, probability=False):
        value = metrics.get(key)
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0.
                or (probability and value > 1.)):
            raise ValueError(f'联合评分缺少有效指标：{key}')
        return float(value)

    pitch = number('pitch_cents_mae_target_voiced')
    frames = number('duration_mae_frames')
    clear = number('note_unvoiced_frames')
    voiced = number('note_voiced_frames')
    recall_u = number('unvoiced_recall_note', probability=True)
    precision_u = number('unvoiced_precision_note', probability=True)
    recall_v = number('voiced_recall_note', probability=True)
    if min(clear, voiced) <= 0.:
        raise ValueError('联合评分需要清音与有声两类真实支持帧')
    precision_v = recall_v * voiced / (recall_v * voiced + (1. - recall_u) * clear)
    def f1(precision, recall):
        return 2. * precision * recall / (precision + recall) if precision + recall else 0.
    macro = (f1(precision_u, recall_u) + f1(precision_v, recall_v)) / 2.
    duration_ms = frames * audio['hop_size'] / audio['sample_rate'] * 1000.
    parts = {'pitch': pitch / SCORE_POLICY['pitch_scale_cents'],
             'duration': duration_ms / SCORE_POLICY['duration_scale_ms'], 'voicing': 1. - macro}
    return {'score': sum(parts[k] * SCORE_POLICY['weights'][k] for k in parts),
            'normalized_components': parts, 'pitch_mae_cents': pitch,
            'token_duration_mae_frames': frames, 'token_duration_mae_ms': duration_ms,
            'macro_voicing_f1': macro, 'unvoiced_recall': recall_u,
            'unvoiced_precision': precision_u, 'voiced_recall': recall_v,
            'note_unvoiced_frames': clear, 'note_voiced_frames': voiced}


def _complete_checkpoint(payload, expected, *, step=None):
    """read_checkpoint 已验公共字段/完整有限 EMA；再拒绝推理裁剪包及不同实验。"""
    progress = payload.get('progress') or {}
    if (payload.get('kind') != 'training' or not payload.get('ema')
            or _FULL - payload.keys() or progress.get('microstep') != 0
            or progress.get('step') != payload['step']
            or (step is not None and payload['step'] != step)):
        raise CheckpointError('要求完整训练 PT、完整 EMA 和完整优化器更新边界')
    if config_from_dict(payload['config']).to_dict() != expected.to_dict():
        raise CheckpointError('checkpoint 生效配置不属于本轮新实验')


def select_teacher(variance, acoustic):
    """只枚举本轮正式 2k 里程碑，逐个复用生产教师准入，记录每个拒绝理由。"""
    base, tables, _ = _collect_base(acoustic, waveform=acoustic.loss.waveform > 0.)
    directory = relative_path(variance.training.output_dir)
    candidates = []
    for path in sorted(directory.glob('step_*.pt')):
        row = {'path': _relative(path), 'accepted': False}
        try:
            match = _FORMAL.fullmatch(path.name)
            if not match or path.is_symlink() or path.resolve().parent != directory:
                raise CheckpointError('不是本轮目录内的正式 checkpoint 文件')
            step = int(match[1])
            row['step'] = step
            if step <= 0 or step % MILESTONE or step > variance.training.max_steps:
                raise CheckpointError('不是本轮有效的 2000 步完整里程碑')
            payload = read_checkpoint(row['path'])
            _complete_checkpoint(payload, variance, step=step)
            validation = payload.get('validation') or {}
            if validation.get('status') == 'pending':
                validation = validate_checkpoint_evidence(payload)
            # 复用现有接口的同一步/阈值/EMA/清浊/F0/数据身份联合准入，不另造宽松门槛。
            teacher_values = acoustic.to_dict()
            teacher_values['training']['variance_checkpoint'] = row['path']
            description, _, _ = _teacher_description(config_from_dict(teacher_values), base, tables)
            if (validation.get('status') != 'passed' or validation.get('weights') != 'ema'
                    or validation.get('step') != step or description['weights'] != 'ema'):
                raise CheckpointError('缺少同一步通过的 EMA 验证')
            row.update(joint_score(validation.get('variance', {}), variance.audio))
            row.update(accepted=True, sha256=description['checkpoint_sha256'],
                       teacher_description=description, validation=validation)
        except Exception as error:
            row['rejection'] = f'{type(error).__name__}: {error}'
        candidates.append(row)
    eligible = [row for row in candidates if row['accepted']]
    selected = min(eligible, key=lambda row: (row['score'], row['step'], row['path'])) if eligible else None
    return {'schema': SCHEMA, 'policy': deepcopy(SCORE_POLICY), 'candidates': candidates, 'selected': selected}


def _archive_teacher(selected, out):
    """复制原完整 PT，不改其配置/验证状态；保存解析后的验证及来源摘要。"""
    directory = out / 'teacher'
    directory.mkdir(exist_ok=True)
    source = relative_path(selected['path'])
    target = directory / source.name
    temporary = directory / f'.{uuid.uuid4().hex}.partial'
    try:
        if target.exists():
            if file_sha256(target) != selected['sha256']:
                raise CheckpointError('独立教师目录已有不同内容，拒绝覆盖')
        else:
            with source.open('rb') as reader, temporary.open('xb') as writer:
                while chunk := reader.read(4 * 1024 * 1024):
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            if file_sha256(temporary) != selected['sha256']:
                raise CheckpointError('复制教师时原 PT 或目标内容发生变化')
            os.replace(temporary, target)
        proof = directory / 'validation.json'
        _atomic_json(proof, {'source_checkpoint': selected['path'], 'checkpoint_sha256': selected['sha256'],
                             'teacher_description': selected['teacher_description'],
                             'validation': selected['validation'], 'score': selected['score'],
                             'policy': SCORE_POLICY})
        return {'path': _relative(target), 'sha256': selected['sha256'], 'step': selected['step'],
                'validation_path': _relative(proof), 'validation_file_sha256': file_sha256(proof)}
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _lock(out):
    """用操作系统锁阻止两条 pipeline 同时推进；进程崩溃会自动释放。"""
    with (out / '.pipeline.lock').open('a+b') as handle:
        handle.write(b'\0')
        handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('该 pipeline 已有活动进程，拒绝重复启动') from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _save(out, state):
    state['updated_at_utc'] = _now()
    _atomic_json(out / 'state.json', state)


def _child_alive(attempt):
    """PID 与创建时间共同核对，既不误杀复用 PID，也不重复启动仍存活的训练。"""
    if attempt.get('pid') is None or attempt.get('returncode') is not None:
        return False
    try:
        process = psutil.Process(attempt['pid'])
        return (attempt.get('create_time') is None
                or abs(process.create_time() - attempt['create_time']) < .01) and process.is_running()
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied as error:
        raise ValueError('无法核实上次子进程是否退出，拒绝重复启动') from error


def _run_child(state, out, stage, command, env):
    """先落命令与阶段，再登记 Popen 返回的真实 PID；wait 返回后才能转阶段。"""
    phase = state['stages'][stage]
    phase['status'] = 'running'
    attempt = {'command': command, 'environment': dict(ENVIRONMENT), 'started_at_utc': _now(),
               'pid': None, 'returncode': None, 'log': _relative(out / f'{stage}.log')}
    phase['attempts'].append(attempt)
    _save(out, state)
    process = None
    try:
        with relative_path(attempt['log']).open('ab') as log:
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            attempt['pid'] = process.pid
            try:
                attempt['create_time'] = psutil.Process(process.pid).create_time()
            except psutil.NoSuchProcess:
                attempt['create_time'] = None
            _save(out, state)
            print(f"阶段 {stage}，PID={process.pid}，日志 {attempt['log']}", flush=True)
            attempt['returncode'] = process.wait()
        attempt['finished_at_utc'] = _now()
        phase['status'] = 'command_succeeded' if attempt['returncode'] == 0 else 'failed'
        _save(out, state)
        if attempt['returncode'] != 0:
            raise RuntimeError(f"{stage} 子进程退出码 {attempt['returncode']}；不会启动下一阶段")
    except BaseException:
        if process is not None and attempt['returncode'] is None:
            attempt['returncode'] = process.poll()
        _save(out, state)
        raise


def _verify_teacher(teacher, variance):
    path = relative_path(teacher['path'])
    if file_sha256(path) != teacher['sha256']:
        raise CheckpointError('归档教师 SHA256 已变化')
    _complete_checkpoint(read_checkpoint(_relative(path)), variance, step=teacher['step'])
    proof = relative_path(teacher['validation_path'])
    if file_sha256(proof) != teacher['validation_file_sha256']:
        raise CheckpointError('归档教师验证证据已变化')


def _bound_acoustic(acoustic, teacher):
    values = acoustic.to_dict()
    values['training']['variance_checkpoint'] = teacher['path']
    return config_from_dict(values)


def _verify_cache(config, teacher, previous=None):
    """调用生产缓存核验，检查真实 features.data 与实际教师，不能只信进程返回零。"""
    receipt = inspect_training_cache(config)
    actual = receipt.get('teacher', {})
    expected = _relative(relative_path(Path(config.training.prepared_dir) / 'features.data'))
    if (receipt.get('path') != expected or actual.get('checkpoint') != teacher['path']
            or actual.get('checkpoint_sha256') != teacher['sha256']
            or actual.get('weights') != 'ema' or actual.get('step') != teacher['step']
            or not receipt.get('count')):
        raise CheckpointError('embedded 缓存没有绑定本轮选中 EMA 教师')
    if previous and any(receipt.get(k) != previous.get(k) for k in ('sha256', 'binding_sha256', 'index_sha256')):
        raise CheckpointError('恢复 pipeline 时已验收的缓存发生变化')
    return receipt


def _training_command(config_path, experiment, workers, directory, expected, attempts, teacher=None):
    # 保留项目相对解释器路径，跨盘环境必须由调用方在项目环境中启动。
    python = _python_executable()
    # 和普通 scripts.train 的全新训练入口保持一致，不额外强制执行后端。
    # CUDA 的 linear 上采样反向当前不支持严格确定性；强制该选项会使
    # 全参数 VAR 在首次 backward 前失败。恢复时仍由 scripts.train 读取
    # 原运行已登记的策略，此处不能用新 CLI 参数覆盖该历史执行语义。
    command = [python, '-B', '-X', 'utf8', '-m', 'scripts.train', '--config', config_path,
               '--exp_name', experiment, '--loader_workers', str(workers)]
    if attempts:
        latest = directory / 'latest.json'
        if not latest.is_file():
            raise CheckpointError('该训练阶段已尝试启动但没有新实验 latest，拒绝重新从零冒充恢复')
        _complete_checkpoint(read_checkpoint(_relative(latest)), expected)
        command += ['--resume', _relative(latest)]
    elif any(path.name != '.pipeline_owner.json' for path in directory.iterdir()):
        raise ValueError('尚未启动的新实验目录出现额外内容，拒绝自动续训')
    if teacher is not None:
        command += ['--hparams', 'training.variance_checkpoint=' + json.dumps(teacher['path'], ensure_ascii=False)]
    return command


def run_pipeline(*, variance_config, acoustic_config, variance_exp, acoustic_exp, out,
                 loader_workers=4, resume_pipeline=False, verify_relocated_audio=False):
    """状态机只管理本轮两个新实验；普通重复执行一律拒绝，恢复必须匹配原记录。"""
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请在项目根目录运行 scripts.train_pipeline')
    if type(loader_workers) is not int or loader_workers < 0:
        raise ValueError('loader-workers 必须为非负整数')
    env = child_environment()
    output = relative_path(out)
    directories = [experiment_directory(variance_exp), experiment_directory(acoustic_exp)]
    for a, b in ((output, directories[0]), (output, directories[1]), tuple(directories)):
        if a == b or a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('pipeline、VAR 和 ACO 三个目录必须独立且不能互相包含')
    configs = [_fresh_config(variance_config, 'variance', directories[0]),
               _fresh_config(acoustic_config, 'acoustic', directories[1])]
    variance, acoustic = configs
    if variance.audio != acoustic.audio or variance.training.prepared_dir != acoustic.training.prepared_dir:
        raise ValueError('VAR/ACO 必须共享相同 prepared_dir 与音频时基')
    inputs = {'variance_config': _relative(relative_path(variance_config)),
              'acoustic_config': _relative(relative_path(acoustic_config)),
              'variance_exp': variance_exp, 'acoustic_exp': acoustic_exp, 'out': _relative(output),
              'loader_workers': loader_workers,
              'config_hashes': {task: stable_hash(config.to_dict())
                                for task, config in zip(('variance', 'acoustic'), configs)}}
    if not resume_pipeline:
        for directory in (output, *directories):
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                raise ValueError(f'首次运行拒绝非空目录：{_relative(directory)}')
    elif not (output / 'state.json').is_file():
        raise ValueError('--resume-pipeline 需要既有 state.json')
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output):
        state_path = output / 'state.json'
        if resume_pipeline:
            state = json.loads(state_path.read_text(encoding='utf-8'))
            if state.get('teacher_handoff_withdrawn'):
                raise ValueError('用户已撤回该教师交接；禁止恢复旧流水线继续缓存或ACO')
            if state.get('schema') != SCHEMA or state.get('inputs') != inputs or state.get('score_policy') != SCORE_POLICY:
                raise ValueError('恢复参数、生效配置或选优策略与已记录 pipeline 不一致')
            for task, directory in zip(('variance', 'acoustic'), directories):
                owner = json.loads((directory / '.pipeline_owner.json').read_text(encoding='utf-8'))
                if owner != {'pipeline_id': state['pipeline_id'], 'out': _relative(output), 'task': task}:
                    raise ValueError('新实验目录不属于该 pipeline')
                snapshot = relative_path(state['configs'][task]['path'])
                if file_sha256(snapshot) != state['configs'][task]['sha256']:
                    raise ValueError('pipeline 配置快照被修改')
            for phase in state['stages'].values():
                if any(_child_alive(attempt) for attempt in phase.get('attempts', [])):
                    raise ValueError('上次子进程仍在运行，不能重复推进 pipeline')
        else:
            if state_path.exists():
                raise ValueError('该目录已有 pipeline，必须显式 --resume-pipeline')
            state = {'schema': SCHEMA, 'pipeline_id': uuid.uuid4().hex, 'inputs': inputs,
                     'created_at_utc': _now(), 'status': 'prepared', 'stage': 'prepared',
                     'score_policy': deepcopy(SCORE_POLICY), 'configs': {},
                     'stages': {name: {'status': 'pending', 'attempts': []}
                                for name in ('variance', 'selection', 'cache', 'acoustic')}}
            for task, config, directory in zip(('variance', 'acoustic'), configs, directories):
                directory.mkdir(parents=True, exist_ok=True)
                if any(directory.iterdir()):
                    raise ValueError('认领新实验前目录已变为非空')
                _atomic_json(directory / '.pipeline_owner.json',
                             {'pipeline_id': state['pipeline_id'], 'out': _relative(output), 'task': task})
                snapshot = output / f'{task}_config.yaml'
                with snapshot.open('x', encoding='utf-8', newline='\n') as handle:
                    yaml.safe_dump(config.to_dict(), handle, allow_unicode=True, sort_keys=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                state['configs'][task] = {'path': _relative(snapshot), 'sha256': file_sha256(snapshot),
                                          'resolved_sha256': stable_hash(config.to_dict())}
            _save(output, state)
        state['pipeline_pid'] = os.getpid()
        try:
            state.update(status='running', stage='variance')
            _save(output, state)
            phase = state['stages']['variance']
            if phase['status'] != 'completed':
                if phase['status'] != 'command_succeeded':
                    command = _training_command(state['configs']['variance']['path'], variance_exp,
                        loader_workers, directories[0], variance, phase['attempts'])
                    _run_child(state, output, 'variance', command, env)
                _complete_checkpoint(read_checkpoint(_relative(directories[0] / 'latest.json')),
                                     variance, step=variance.training.max_steps)
                phase['status'] = 'completed'
                _save(output, state)
            state['stage'] = 'selection'
            _save(output, state)
            phase = state['stages']['selection']
            if phase['status'] != 'completed':
                phase['status'] = 'running'
                _save(output, state)
                selection = select_teacher(variance, acoustic)
                _atomic_json(output / 'selection.json', selection)
                if selection['selected'] is None:
                    raise CheckpointError('没有通过同一步 EMA/清浊/F0 准入及完整指标检查的 2k 教师')
                state['teacher'] = _archive_teacher(selection['selected'], output)
                phase['status'] = 'completed'
                _save(output, state)
            teacher = state['teacher']
            _verify_teacher(teacher, variance)
            bound = _bound_acoustic(acoustic, teacher)
            state['stage'] = 'cache'
            _save(output, state)
            phase = state['stages']['cache']
            if phase['status'] != 'completed':
                if phase['status'] != 'command_succeeded':
                    python = _python_executable()
                    command = [python, '-B', '-X', 'utf8', '-m', 'scripts.prepare_training_cache',
                               '--config', state['configs']['acoustic']['path'],
                               '--variance-checkpoint', teacher['path'], '--device', 'cuda', '--replace']
                    if verify_relocated_audio:
                        # 这是跨机来源核验方式，不改变训练配置/数据绑定；实际选项记入该次命令账本。
                        command.append('--verify-relocated-audio')
                    _run_child(state, output, 'cache', command, env)
                phase['receipt'] = _verify_cache(bound, teacher)
                phase['status'] = 'completed'
                _save(output, state)
            else:
                _verify_cache(bound, teacher, phase['receipt'])
            state['stage'] = 'acoustic'
            _save(output, state)
            phase = state['stages']['acoustic']
            if phase['status'] != 'completed':
                if phase['status'] != 'command_succeeded':
                    command = _training_command(state['configs']['acoustic']['path'], acoustic_exp,
                        loader_workers, directories[1], bound, phase['attempts'], teacher)
                    _run_child(state, output, 'acoustic', command, env)
                _complete_checkpoint(read_checkpoint(_relative(directories[1] / 'latest.json')),
                                     bound, step=bound.training.max_steps)
                phase['status'] = 'completed'
            state.update(status='completed', stage='completed', state_path=_relative(state_path))
            state.pop('error', None)
            _save(output, state)
            return state
        except BaseException as error:
            state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                         error=f'{type(error).__name__}: {error}')
            state['stages'][state['stage']]['status'] = 'failed'
            _save(output, state)
            raise
