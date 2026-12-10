"""v3本地代码/标注/部署门禁，不在5060执行正式大模型训练或联系云端。

只有本次完整测试、同源部署包及真实标注证据均通过才签发local_acceptance。
云端仍须独立做环境和训练资源预检；本机导出校验不是5090训练吞吐证明。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from basics.config import PROJECT_ROOT, artifact_path, load_config
from deployment.contracts import INTERFACE, read_json, relative_path
from training.runner import source_identity
from utils.checkpoint import atomic_json, file_sha256


def verify_v2_readonly():
    """只读复核迁移时冻结的原文件，绝不修补或回写v2。"""
    baseline = artifact_path('artifacts/v3_gates/v2_readonly_baseline.json')
    if not baseline.is_file():
        return {'verified': False, 'reason': '未保存本机v2迁移基线；云端使用其独立只读输入登记'}
    document = read_json(baseline)
    root = PROJECT_ROOT/document['root']
    changed = [name for name, digest in document['files'].items()
               if not (root/name).is_file() or file_sha256(root/name) != digest]
    if changed:
        raise RuntimeError('v2只读输入发生变化：' + str(changed[:10]))
    return {'verified': True, 'source_files': len(document['files']), 'changed': 0}


def verify_g_preservation():
    """G升级保留协调会话最新文档和32维契约，不批量重写README/use/SPEC。"""
    # H 为用户后续正式授权；使用独立快照，不覆写 G 历史保护证据。
    current=artifact_path('artifacts/h_section_20261210/preservation.json')
    baseline=current if current.is_file() else artifact_path('artifacts/v3_gates/g7_20261209_baseline.json')
    if not baseline.is_file():
        return {'verified':False,'reason':'非G本地验收现场'}
    frozen=read_json(baseline)
    changed=[name for name,digest in frozen['coordinate_documents'].items()
             if not (PROJECT_ROOT/name).is_file() or file_sha256(PROJECT_ROOT/name)!=digest]
    if changed or file_sha256(PROJECT_ROOT/'basics/contract.py')!=frozen['contract_sha256']:
        raise RuntimeError('协调文档或32维contract被回退/改写：'+str(changed))
    return {'verified':True,'coordinated_documents':len(frozen['coordinate_documents']),'contract_unchanged':True}


def run_command(command, log, *, environment=None):
    # 长门禁即时落盘完整日志；进程仍在运行时即可定位失败或资源等待。
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as output:
        result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, encoding='utf-8', errors='replace',
                                stdout=output, stderr=subprocess.STDOUT, env=environment)
    if result.returncode:
        raise RuntimeError('门禁失败，请查看' + log.relative_to(PROJECT_ROOT).as_posix())
    return log.read_text(encoding='utf-8', errors='replace')


def _verify_source_files(files, description):
    """报告至少绑定一个真实文件；不能只看可变JSON里的passed字段。"""
    if not isinstance(files, dict) or not files:
        raise RuntimeError(description + '没有文件身份绑定')
    for name, digest in files.items():
        path = relative_path(name)
        if not path.is_file() or file_sha256(path) != digest:
            raise RuntimeError(description + '文件改变：' + name)


def collect_label_gate(name):
    path = artifact_path('artifacts/v3_gates/' + name + '.json')
    document = read_json(path)
    if (document.get('passed') is not True or document.get('schema_version') != 3
            or document.get('real_model_inference') is not True):
        raise RuntimeError(name + '缺少真实模型执行门禁')
    _verify_source_files(document.get('source_files'), name + '源码')
    _verify_source_files(document.get('model_files'), name + '模型')
    if name == 'auto_label':
        required = ('slicer','asr','tifa','game','word_note_alignment')
        if any(document.get('stages', {}).get(stage, {}).get('executed') is not True for stage in required):
            raise RuntimeError('自动标注五阶段尚未全部真实执行')
        rows = document.get('csv_rows')
        if type(rows) is not int or rows <= 0 or rows != document.get('jsonl_rows') or rows != document.get('accepted_count'):
            raise RuntimeError('自动标注缺少合法且同源的非空CSV/JSONL结果')
    return {'receipt': path.relative_to(PROJECT_ROOT).as_posix(), 'sha256': file_sha256(path),
            'real_model_inference': True}


def real_training_manifest():
    """选择最终已验真的真实小缓存，不把随机fixture或旧producer缓存冒充真实数据。"""
    from preprocessing.v3_cache import FrozenFeatureReader
    from test.test_v3_original_fixture import FIXTURE_ROOT, verify_original_fixtures
    supplied = os.environ.get('CHAOSINGER_REAL_TRAINING_MANIFEST')
    if supplied is None:
        # 旧delivery资产已清空，不将旧交接索引当作当前验收；从当前生成器的
        # 真实成功报告选择已封口缓存，逐SHA验证后自动生成本轮可重现交付索引。
        from test.test_v3_preprocessing_real import GATE_ROOT
        report_path = artifact_path(GATE_ROOT + '/gate_report.json')
        report = read_json(report_path)
        supplied = GATE_ROOT + '/manifest.json'
        if (report.get('status') != 'passed' or report.get('schema_version') != 3
                or report.get('input_copies_unchanged') is not True or report.get('manifest') != supplied):
            raise RuntimeError('当前v3真实预处理报告尚未通过或不是当前生成器缓存')
    # 小样本只能验证读写/梯度/恢复；正式全语料仍必须过默认的逐轴支持门禁。
    reader = FrozenFeatureReader(supplied, verify=True, require_core_support=False)
    splits = {entry['split'] for entry in reader.entries}
    if reader.manifest['num_items'] < 2 or not {'train', 'valid'} <= splits:
        raise RuntimeError('真实训练集成需要已验真的train/valid原录音')
    origins = verify_original_fixtures()
    origin_path = (FIXTURE_ROOT/'origin.json').as_posix()
    if supplied is not None and os.environ.get('CHAOSINGER_REAL_TRAINING_MANIFEST') is None:
        if (report.get('fixture_mode') != origins['fixture_mode']
                or report.get('input_scope') != 'immutable_test_copies'
                or report.get('origin_sha256') != origins['origin_sha256']):
            raise RuntimeError('真实缓存报告模式/副本范围/密封origin与本轮不符')
    if any((entry.get('source_record', {}).get('source_identity') or {}).get('file') != origin_path
           for entry in reader.entries):
        raise RuntimeError('真实训练缓存未绑定本轮三条原音test_only来源')
    atomic_json(artifact_path('artifacts/v3_preprocessing_dualtrack/delivery.json'),
                {'schema_version': 3, 'status': 'frozen', 'reader_identity': reader.identity,
                 'origin_sha256': file_sha256(PROJECT_ROOT/origin_path),
                 'unique_original_wav_count': origins['unique_original_wav_count'],
                 'api': {'caches': {'full': supplied}},
                 'fixture_mode': origins['fixture_mode'], 'input_scope': 'immutable_test_copies',
                 'external_source_updates': origins['external_source_updates'],
                 'scope': origins['scope'],
                 'acceptance_scope': 'current_producer_real_short_recordings_only; not_full_corpus_training_acceptance'})
    return supplied


def collect_deployment():
    """复核图/外部权重/CPU输出/CUDA审计及当前源码前向，不凭摘要布尔签收。"""
    from deployment.ort_runtime import load_package
    from test.test_v3_deployment_replay import math_sources
    path = artifact_path('artifacts/v3_gates/onnx_production.json')
    document = read_json(path)
    if document.get('passed') is not True or document.get('interface') != INTERFACE:
        raise RuntimeError('正式大图ONNX生产门禁未通过')
    verified = {}
    for task in ('variance', 'acoustic', 'vocoder'):
        entry = document.get('models', {}).get(task)
        if not entry or not entry.get('cpu') or not entry.get('cuda'):
            raise RuntimeError('缺少' + task + 'CPU/CUDA同源验收')
        directory, manifest, _ = load_package(entry['package'], task)
        digest = file_sha256(directory/'manifest.json')
        if digest != entry.get('manifest_sha256') or manifest.get('production_architecture') is not True:
            raise RuntimeError('正式组件被改写或使用内部fixture：' + task)
        cpu = manifest.get('validation', {}).get('cpu')
        if not cpu or cpu.get('provider') != 'CPUExecutionProvider' or len(cpu.get('cases', [])) < 3:
            raise RuntimeError('缺少真实CPU动态形状对照：' + task)
        cuda_path = relative_path(entry['cuda_report'])
        cuda = read_json(cuda_path)
        if (file_sha256(cuda_path) != entry.get('cuda_report_sha256') or cuda.get('success') is not True
                or cuda.get('provider') != 'cuda' or cuda.get('manifest_sha256') != digest
                or cuda.get('profile', {}).get('cuda_nodes', 0) < 1
                or cuda.get('profile', {}).get('cpu_compute_nodes') != 0):
            raise RuntimeError('CUDA报告不属于当前组件或有模型计算回退：' + task)
        external = sum((directory/name).stat().st_size for name in manifest['external_data'])
        if task != 'vocoder' and external <= 2**31:
            # Protobuf边界按二进制2GiB判定，不能以十进制20亿字节冒充越界验收。
            raise RuntimeError('VAR/ACO必须验证真实跨2GiB的external data')
        replay_path = artifact_path('artifacts/v3_gates/source_replay_' + task + '.json')
        replay = read_json(replay_path)
        if (replay.get('passed') is not True or replay.get('manifest_sha256') != digest
                or replay.get('math_sources') != math_sources() or len(replay.get('cases', [])) < 3):
            raise RuntimeError('当前数学源码未重放同一正式图：' + task)
        verified[task] = {'manifest_sha256': digest, 'parameter_count': manifest['parameter_count'],
                          'external_data_bytes': external, 'cuda_report_sha256': file_sha256(cuda_path),
                          'source_replay_sha256': file_sha256(replay_path)}
    return {'receipt_sha256': file_sha256(path), 'models': verified,
            'scope': 'random_structure_engineering_only; not_trained_voice_or_quality_acceptance'}



def require_incremental_tests(unit):
    """D/E不是文档开关：封口必须实际运行新投影与共享词表全链路测试。

    只计成功ID；把整个模块跳过或从discovery移走，不能留下passed=true。
    每个模块的具体边界由其行为测试负责，完整suite仍不得有失败/错误。
    """
    prefixes = {
        'oral_projection_D': 'test.test_v3_oral_projection_d.',
        'phoneme_policy_E': 'test.test_v3_phoneme_contract.',
        'vocabulary_pipeline_E': 'test.test_v3_vocabulary_integration.',
        'explicit_channel_policy': 'test.test_v3_stereo_contract.',
    }
    successes = unit.get('successes', [])
    counts = {name: sum(test.startswith(prefix) for test in successes)
              for name, prefix in prefixes.items()}
    if any(count < 1 for count in counts.values()):
        raise RuntimeError('D/E专项门禁没有全部实际通过：' + str(counts))
    return counts



def require_g_tests(unit):
    """G.1～G.7封口只认可本次实际成功项，不能用旧回执或整模块skip替代。"""
    prefixes = {name: 'test.test_v3_' + name + '.' for name in (
        'flexible_slicing', 'loudness', 'cache_incremental', 'cache_preparation_incremental',
        'neighbors', 'context', 'state_jitter', 'vr_separator', 'cloud_vr_assets')}
    successes = unit.get('successes', [])
    counts = {name: sum(test.startswith(prefix) for test in successes) for name,prefix in prefixes.items()}
    if any(value < 1 for value in counts.values()):
        raise RuntimeError('G七项专项未实际通过：' + str(counts))
    real_vr='test_real_checkpoint_distinguishes_harmonic_and_noise_without_gpu'
    if not any(test.endswith('.'+real_vr) for test in successes):
        raise RuntimeError('缺少当前真实VR谐波/噪声对照，不能以显式替身冒认通过')
    return counts



def require_training_speed_tests(unit):
    """提速开关须由本轮实际行为测试覆盖，整模块跳过不能签发正式门禁。"""
    prefixes = {name: 'test.test_v3_speed_' + name + '.'
                for name in ('runner', 'cache', 'blocks', 'acoustic', 'compile')}
    successes = unit.get('successes', [])
    counts = {name: sum(test.startswith(prefix) for test in successes)
              for name, prefix in prefixes.items()}
    if any(value < 1 for value in counts.values()):
        raise RuntimeError('五项训练提速专项未实际全部通过：' + str(counts))
    return counts

def require_h_tests(unit):
    """H 六个专项必须在本轮实际通过，不能用整模块 skip 替代。"""
    names = ('waveform', 'physical', 'metrics', 'sampling', 'compatibility', 'validation')
    successes = unit.get('successes', [])
    counts = {name: sum(test.startswith('test.test_v3_h_' + name + '.') for test in successes)
              for name in names}
    if any(value < 1 for value in counts.values()):
        raise RuntimeError('H 专项没有全部实际通过：' + str(counts))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-tests', action='store_true')
    parser.add_argument('--replay-deployment', action='store_true', help='当前源码CPU前向重放正式三图，不更新参数')
    parser.add_argument('--finalize', action='store_true', help='全部证据绑定当前源码后签收本地门禁，不开始训练')
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请从v3项目根运行')
    if args.finalize and not args.run_tests:
        raise ValueError('封口必须在同一次执行中跑完整单元测试')
    output = artifact_path('artifacts/v3_gates')
    output.mkdir(parents=True, exist_ok=True)
    for name in ('base', 'variance', 'acoustic'):
        load_config('configs/' + name + '.yaml')
    preserved=verify_g_preservation()
    before = source_identity()
    report = {'schema_version': 3, 'source_identity': before, 'gates': {},
              'v2': verify_v2_readonly(), 'passed': False, 'training_started': False, 'g_preservation':preserved,
              'original_fixture_mode': os.environ.get('CHAOSINGER_V3_ORIGINAL_FIXTURE_MODE','strict'),
              'input_scope': 'immutable_test_copies_not_live_dataset' if os.environ.get('CHAOSINGER_V3_ORIGINAL_FIXTURE_MODE')=='frozen' else 'live_originals_verified',
              'scope': 'local_code_annotation_export; cloud_training_resources_not_accepted'}
    try:
        if args.run_tests:
            environment = dict(os.environ)
            if args.finalize:
                environment['CHAOSINGER_RUN_REAL_VR'] = '1'
                environment['CHAOSINGER_REAL_TRAINING_MANIFEST'] = real_training_manifest()
            run_command([sys.executable, '-B', '-m', 'test.test_v3_suite'], output/'unit.log', environment=environment)
            unit = read_json(output/'unit_summary.json')
            if unit.get('passed') is not True or unit.get('passed_count', 0) < 1:
                raise RuntimeError('完整单元门禁没有成功执行')
            required = ['test_eight_step_endpoint_updates_mel_flow_and_micro',
                        'test_real_vocoder_coupled_mel_and_micro_vjp']
            if args.finalize:
                required.append('test_real_readonly_variance_and_acoustic_pcnsf_resume_next_update_exact')
                required.append('test_three_real_myun_prefixes_mean_resample_mel_are_bitwise_equal')
            if any(not any(test.endswith('.' + name) for test in unit['successes']) for name in required):
                raise RuntimeError('缺少真实声码器/8步终点的有限非零梯度门禁')
            report['tests'] = {key: unit[key] for key in ('tests_run', 'passed_count', 'skipped')}
            if args.finalize:
                report['tests']['real_training_manifest'] = environment['CHAOSINGER_REAL_TRAINING_MANIFEST']
                report['tests']['D_E_incremental'] = require_incremental_tests(unit)
                report['tests']['G_1_to_7'] = require_g_tests(unit)
                report['tests']['training_speed'] = require_training_speed_tests(unit)
                report['tests']['H'] = require_h_tests(unit)
            report['gates'].update(unit=True, waveform_gradient=True)
        if args.replay_deployment:
            run_command([sys.executable, '-B', '-m', 'test.test_v3_deployment_replay'], output/'source_replay.log')
        if args.finalize:
            report['deployment'] = collect_deployment()
            report['labeling'] = {name: collect_label_gate(name) for name in ('rmvpe', 'auto_label')}
            report['gates'].update(onnx_cpu=True, onnx_cuda=True, external_data=True, rmvpe=True, auto_label=True)
            if source_identity() != before:
                raise RuntimeError('验收期间源码变化，必须对最终代码重验')
            report['passed'] = True
            atomic_json(output/'local_acceptance.json', report)
    except BaseException as error:
        report['failure'] = {'type': type(error).__name__, 'message': str(error)}
        atomic_json(output/'preflight_progress.json', report)
        raise
    atomic_json(output/'preflight_progress.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'deployment'}, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    main()
