"""已逐值验收的缓存执行身份兼容；不改写缓存或教师身份。

这里只登记明确且有逐值证据的迁移：输入检查从 NeuralSinger._validate
委托给集中检查 helper。缓存生产调用 VarianceSinger.predict，不经过该
检查。旧路径登记训练桥；版本0教师的新路径只屏蔽ACO三个方法及训练损失的
方法体，声明和其余AST必须完全相同。不得将此机制泛化为
“源码变化就忽略”，也不根据调用方提供的任意 SHA 建立白名单。
"""
from __future__ import annotations

from copy import deepcopy
import ast
import hashlib
import json
from pathlib import Path


MODEL_PATH = 'modules/neural/model.py'
CHECKS_PATH = 'modules/neural/input_checks.py'
LEGACY_MODEL_SHA256 = '5f1714f61f7a7f11a6c38c813f54ecc6eedbc90728761ec440d390ab09259a10'
CURRENT_MODEL_SHA256 = '1998ac07295d65914ba1ba6b9e6280e1fd2dcd65d685462714692944c9912bdb'
LEGACY_CHECKS_SHA256 = '018e7bda93461c1211bedb679cad3f8433202330de822e7552a068ac003d7f76'
# 2026-11-29身份输入检查只增加合法身份的拒绝条件，不被predict调用。
# 仍绑定精确字节；未知检查实现不能借ACO兼容路径进入。
CHECKS_SHA256 = 'd8050c98162e91a0a6370516e6e5374e8ec29dd6cb9f13de41ae372ab3f3b2f0'
UNCHANGED_MODEL_AST_SHA256 = '611410e158961c9fba3052bd77d89343e24d8c8109bb73a983278ddd9e918308'
POLICY = 'chaosinger.acoustic-cache.input-checks-execution.v1'
SPLIT_PATH = 'modules/neural/split.py'
LEGACY_SPLIT_SHA256 = '3081fb269ece2bde156996da40e8ad2693889b739af7ee17a6e1631e5138f612'
REPAIRED_SPLIT_SHA256 = '8281274fa064cf921a60cd3d4da7d4f79b9b0905c0803fac8a4015e5544d0fab'
# 两个精确版本都只改变已排除的 ACO 训练方法。旧版保留严格恢复兼容，
# 新版另外具有默认关闭的单次速度代理；全部 VAR 预测 AST 必须相同。
TRAINING_ONLY_SPLIT_SHA256S = frozenset({
    '72da3e8da8aacc7c8cc7ec8c5fb49146f864fb1d64b60e575f31cdb001a97af7',
    '6fa1ead0f309971b0f9d5f672ba8fa106ab71e3922e6e0f547fd1478121dbeea',
    REPAIRED_SPLIT_SHA256,
    # 高频纹理辅助仅位于AcousticSinger.forward；其余推理AST已逐值核为fd8910b3。
    '156a03b560d744f948c81f8697d864504784f50a45eb6a50cb07540a300c6ce1',
})
UNCHANGED_SPLIT_AST_SHA256 = 'fd8910b3e5545ad519ee9e6ea7d92d522703e18b9ac76bac25f8d05e3c86af8c'
# branch3 为本轮正式从零VAR新增的合法预测分支；保留旧摘要以兼容历史
# training-only/reflow 证据，同时禁止未登记的其它 VAR 预测改动进入缓存合同。
ALLOWED_SPLIT_PREDICTION_AST_SHA256S = frozenset({
    UNCHANGED_SPLIT_AST_SHA256,
    'cec9d97fbc45a9320b2a552df01d2a6eef5f563dda3399a41880fd51008942da',
})
BEFORE_IDENTITY_SPLIT_SHA256 = 'fb9db64cb7738fcc7f737666705e6ef914957523db44399dc4b01af62320d242'
# 来自主线保存的本次改造前真实源码，不由调用方传入，也不在运行时自批准。
# 证明入口：test/test_acoustic_identity_cache_execution.py。它同时独立装入
# 3081fb旧模块、fb9db6基线及当前模块，比较所有真实predict输出。
VERSION_ZERO_TEACHER_AST_SHA256 = '8497f9271e733e0dcdf85981e95aa7d440bf2807d0f94345dc8c5a64a0e6fa28'
VERSION_ZERO_FIELDS = ('variance_vibrato_revision', 'variance_vibrato_condition_revision',
                       'variance_carrier_branch_revision')
BLOCKS_PATH = 'modules/neural/blocks.py'
VERSION_ZERO_BLOCKS_SHA256 = 'd9700830792813140141f435e0bc00d1da96515435d67d6e42209aa541764df0'


def _ast_sha256(tree) -> str:
    """跨Python版本的明确AST规范化；不丢弃有语义的新增字段。"""
    def canonical(node):
        if node is Ellipsis:
            return ['literal', 'ellipsis']
        if isinstance(node, ast.AST):
            # Python3.15新增的普通立即导入零默认值等同旧版。
            return [type(node).__name__, {key: canonical(value) for key, value in ast.iter_fields(node)
                                         if value is not None and value != []
                                         and not (isinstance(node, (ast.Import, ast.ImportFrom))
                                                  and key == 'is_lazy' and value == 0)}]
        if isinstance(node, list):
            return [canonical(value) for value in node]
        return node
    return hashlib.sha256(json.dumps(canonical(tree), sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def split_teacher_ast_sha256(source: bytes) -> str:
    """屏蔽与VAR生产无关的方法体，保留签名、默认表达式和装饰器。

    不能删除整个AcousticSinger类：类定义、默认参数或装饰器可能在导入时
    执行。保留它们以及完整导入、ScoreEncoder、VarianceSinger、其余方法，
    未登记的VAR预测修改、模块赋值和共享函数变化都会改变摘要。
    """
    tree = ast.parse(source.decode('utf-8'))
    excluded = {'AcousticSinger': {'__init__', 'render_external', 'forward'},
                'ShallowReflow': {'training_loss'}}
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and method.name in excluded.get(cls.name, ()):
                    method.body = [ast.Pass()]
    return _ast_sha256(tree)


def split_prediction_ast_sha256(source: bytes) -> str:
    """跨Python版本核对未改的全部预测代码，不受ast.dump空字段默认值影响。"""
    tree = ast.parse(source.decode('utf-8'))
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name in ('ShallowReflow', 'AcousticSinger'):
            method = 'training_loss' if cls.name == 'ShallowReflow' else 'forward'
            cls.body = [node for node in cls.body if not (isinstance(node, ast.FunctionDef) and node.name == method)]

    return _ast_sha256(tree)


def _snapshot_bytes(path: Path) -> bytes:
    """只读一次真实源码；摘要和AST使用同一快照，消除二次读取竞争。"""
    if path.is_symlink() or not path.is_file():
        raise ValueError('缓存执行身份要求普通源码文件')
    before = path.stat()
    source = path.read_bytes()
    after = path.stat()
    keys = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(before, key) != getattr(after, key) for key in keys):
        raise ValueError('核验缓存执行身份期间源码变化')
    return source


def _snapshot_hash(path: Path) -> str:
    """保留旧调用接口；源码快照仍检查读取前后真实文件身份。"""
    return hashlib.sha256(_snapshot_bytes(path)).hexdigest()


def _version_zero_teacher(binding: dict, root: Path) -> dict:
    """从绑定的真实冻结检查点取版本，不能相信调用方额外声明的revision。

    同一个文件句柄先流式SHA再weights_only CPU加载，并检查读前后文件身份。
    配置用断点原字典摘要，不把以后新增默认字段写回冻结教师。
    """
    import torch
    from training.acoustic_cache import _weights_digest
    from utils.checkpoint import stable_hash

    teacher = binding['teacher']
    name = Path(teacher['checkpoint'])
    if name.is_absolute() or name.drive or name.root or name.suffix != '.pt':
        raise ValueError('旧缓存兼容要求项目内的实际冻结教师检查点')
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or not path.is_file():
        raise ValueError('旧缓存兼容的冻结教师路径无效')
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != teacher['checkpoint_sha256']:
            raise ValueError('旧缓存兼容的冻结教师文件摘要变化')
        handle.seek(0)
        payload = torch.load(handle, map_location='cpu', weights_only=True)
    after = path.stat()
    if any(getattr(before, key) != getattr(after, key)
           for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')):
        raise ValueError('核验旧缓存兼容时冻结教师变化')
    config = payload['config']
    if config.get('task') != 'variance' or stable_hash(config) != teacher['config_sha256']:
        raise ValueError('旧缓存兼容的冻结教师原始配置变化')
    versions = {key: config['model'].get(key, 0) for key in VERSION_ZERO_FIELDS}
    if any(type(value) is not int or value != 0 for value in versions.values()):
        raise ValueError('旧缓存兼容仅登记三项VAR revision均为0的冻结教师')
    selected = teacher['weights']
    if (selected not in ('ema', 'model') or payload['step'] != teacher['step']
            or _weights_digest(payload[selected]) != teacher['weights_sha256']
            or config['model'].get('voicing_threshold', .5) != teacher['voicing_threshold']):
        raise ValueError('旧缓存兼容的冻结教师权重、步数或阈值变化')
    return {'checkpoint_sha256': digest.hexdigest(), 'config_sha256': teacher['config_sha256'],
            'weights_sha256': teacher['weights_sha256'], 'revisions': versions}


def verify_execution_compatibility(saved: dict, current: dict, project_root: Path) -> dict:
    """只接受已登记且其它所有字段相等的一次执行重构。

    返回独立收据，不把 current 伪装成 saved，不修改输入字典或 HDF5
    元信息。真实教师权重、配置、阈值、Torch、数据、其它源码变化一律拒绝。
    两个源码摘要还必须与磁盘真实字节相同，不能只相信传入的 binding。
    """
    error = '离线缓存执行身份不兼容；需要重新验收教师或重建条件'
    try:
        before = saved['inference']['code'][MODEL_PATH]
        after = current['inference']['code'][MODEL_PATH]
    except (KeyError, TypeError) as cause:
        raise ValueError(error) from cause
    expected = deepcopy(saved)
    model_changed = before != after
    if model_changed:
        if (before, after) != (LEGACY_MODEL_SHA256, CURRENT_MODEL_SHA256):
            raise ValueError(error)
        expected['inference']['code'][MODEL_PATH] = CURRENT_MODEL_SHA256
    old_split = saved['inference']['code'].get(SPLIT_PATH)
    new_split = current['inference']['code'].get(SPLIT_PATH)
    split_changed = old_split != new_split
    version_zero_path = False
    if split_changed:
        # 精确登记的是只改ShallowReflow.training_loss/AcousticSinger.forward的
        # 来源对；Variance初始化、predict和全部被调用算子必须逐位保持。
        if old_split == LEGACY_SPLIT_SHA256 and new_split in TRAINING_ONLY_SPLIT_SHA256S:
            pass
        elif old_split in {LEGACY_SPLIT_SHA256, BEFORE_IDENTITY_SPLIT_SHA256,
                           *TRAINING_ONLY_SPLIT_SHA256S}:
            # 新目标不用不断追加ACO整文件SHA。只允许登记基线之外的四个
            # 方法体变化；VAR及模块顶层的任何新修改仍会被下面的AST拒绝。
            version_zero_path = True
        else:
            raise ValueError(error)
        expected['inference']['code'][SPLIT_PATH] = new_split
    if not model_changed and not split_changed:
        raise ValueError(error)
    if expected != current:
        raise ValueError(error)
    root = Path(project_root)
    required = {MODEL_PATH: after}
    snapshots = {}
    if model_changed or version_zero_path:
        checks = _snapshot_bytes(root / CHECKS_PATH)
        checks_hash = hashlib.sha256(checks).hexdigest()
        if checks_hash not in (LEGACY_CHECKS_SHA256, CHECKS_SHA256):
            raise ValueError(error)
        required[CHECKS_PATH] = checks_hash
        snapshots[CHECKS_PATH] = checks
    if split_changed:
        required[SPLIT_PATH] = new_split
    if version_zero_path:
        code = current['inference']['code']
        if (set(code) != {MODEL_PATH, SPLIT_PATH, BLOCKS_PATH}
                or after not in (LEGACY_MODEL_SHA256, CURRENT_MODEL_SHA256)
                or code[BLOCKS_PATH] != VERSION_ZERO_BLOCKS_SHA256):
            raise ValueError(error)
        required[BLOCKS_PATH] = code[BLOCKS_PATH]
    snapshots.update({name: _snapshot_bytes(root / name) for name in required if name not in snapshots})
    observed = {name: hashlib.sha256(source).hexdigest() for name, source in snapshots.items()}
    if observed != required:
        raise ValueError(error)
    teacher_evidence = None
    if version_zero_path:
        if split_teacher_ast_sha256(snapshots[SPLIT_PATH]) != VERSION_ZERO_TEACHER_AST_SHA256:
            raise ValueError(error)
        try:
            teacher_evidence = _version_zero_teacher(saved, root)
        except (KeyError, TypeError, OSError, RuntimeError) as cause:
            raise ValueError(error) from cause
    elif (split_changed
          and split_prediction_ast_sha256(snapshots[SPLIT_PATH])
              not in ALLOWED_SPLIT_PREDICTION_AST_SHA256S):
        raise ValueError(error)
    # 大检查点加载期间也可能发生并行源码修改；不能返回已经失效的快照。
    if any(_snapshot_hash(root / name) != digest for name, digest in observed.items()):
        raise ValueError(error)
    receipt = {'policy': POLICY, 'status': 'accepted_execution_only',
            'legacy_model_sha256': before, 'current_model_sha256': after,
            'unchanged_model_ast_sha256': UNCHANGED_MODEL_AST_SHA256,
            'runtime_sources': observed,
            'cache_binding_rewritten': False, 'cache_arrays_rewritten': False,
            'teacher_or_base_change_allowed': False}
    if split_changed:
        receipt.update(policy='chaosinger.acoustic-cache.training-only-reflow.v2',
                       legacy_split_sha256=old_split, current_split_sha256=new_split,
                       unchanged_split_ast_sha256=split_prediction_ast_sha256(snapshots[SPLIT_PATH]),
                       allowed_split_prediction_ast_sha256s=sorted(ALLOWED_SPLIT_PREDICTION_AST_SHA256S),
                       variance_prediction_change_allowed=False)
    if version_zero_path:
        receipt.update(policy='chaosinger.acoustic-cache.version-zero-teacher-aco-bodies.v1',
                       teacher_baseline_split_sha256=BEFORE_IDENTITY_SPLIT_SHA256,
                       unchanged_split_ast_sha256=VERSION_ZERO_TEACHER_AST_SHA256,
                       frozen_teacher_evidence=teacher_evidence,
                       excluded_method_bodies=['AcousticSinger.__init__', 'AcousticSinger.render_external',
                                               'AcousticSinger.forward', 'ShallowReflow.training_loss'],
                       method_declarations_preserved=True)
    return receipt
