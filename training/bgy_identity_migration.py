"""显式 bgy 数据版本兼容及完整训练状态迁移；不修改 runner 或冻结VAR。"""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
import json
import hashlib
import os
import re
from pathlib import Path
import torch
from basics.config import config_from_dict
from utils.checkpoint import stable_hash,file_sha256,preserve_rng_state
from preprocessing.bgy_identity_revision import relative,_rows,validate_rows,SCHEMA

_VERIFIED_FILES=set()


def verify_receipt(receipt,config,base,tables):
    """验证真实新清单及新基础绑定，绝不将新数据伪装为旧训练数据。"""
    if receipt.get('schema')!=SCHEMA or receipt.get('status')!='ready':raise ValueError('修订回执未完成')
    if config.training.prepared_dir!=receipt['target'] or base!=receipt['target_binding']['base']:raise ValueError('目标数据绑定不符')
    source,target=relative(receipt['source']),relative(receipt['target'])
    if (target/'INCOMPLETE').exists():raise ValueError('候选未完成')
    old,new=_rows(source),_rows(target)
    uids=validate_rows(old,new,receipt['source'],receipt['target'])
    if uids!=[item['uid'] for item in receipt['proof']]:raise ValueError('修订UID不一致')
    old_by_uid={row['uid']:row for rows in old.values() for row in rows}
    new_by_uid={row['uid']:row for rows in new.values() for row in rows}
    for proof in receipt['proof']:
        if old_by_uid[proof['uid']]['feature_sha256']!=proof['old_feature_sha256'] or new_by_uid[proof['uid']]['feature_sha256']!=proof['new_feature_sha256']:
            raise ValueError('五条数组摘要与修订证明不符')
    # 目标完整缓存也必须属于已发布回执；缓存到本次上下文，避免重复全文件读取。
    file=target/'features.data';stat=file.stat()
    signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    expected=receipt['target_cache_sha256']
    key=(str(file),signature,expected)
    if key not in _VERIFIED_FILES:
        if file_sha256(file)!=expected:raise ValueError('目标容器与已发布修订SHA不符')
        _VERIFIED_FILES.add(key)
    for name in tables:
        if file_sha256(target/f'{name}.json')!=receipt['table_sha256'][name] or (source/f'{name}.json').read_bytes()!=(target/f'{name}.json').read_bytes():raise ValueError('固定表变化')
    for split in old:
        if file_sha256(source/f'{split}.jsonl')!=receipt['source_manifest_sha256'][split] or file_sha256(target/f'{split}.jsonl')!=receipt['target_manifest_sha256'][split]:raise ValueError('清单字节变化')
    if len(tables['speakers'])!=26 or tables['speakers'].get('Myun_bgy')!=1 or tables['speakers'].get('Myun_normal')!=3:raise ValueError('身份表不兼容')


@contextmanager
def revision_contract(receipt):
    """仅在精确修订回执上下文扩展教师数据血统检查，其余既有检查照常执行。

    主线程构建新 runner 及后续 worker 时须保持此上下文。多进程 spawn
    子进程须自行进入相同上下文，禁止在未接入的进程中冒称缓存兼容。
    """
    from training import acoustic_cache
    original=acoustic_cache._teacher_description
    def checked(config,base,tables,**kwargs):
        verify_receipt(receipt,config,base,tables)
        # 原教师仍以原数据和原验证被严格校验，不改教师checkpoint一字节。
        result=original(config,receipt['source_binding']['base'],tables,**kwargs)
        if result[0]!=receipt['teacher']:raise ValueError('冻结教师身份变化')
        return result
    acoustic_cache._teacher_description=checked
    acoustic_cache._CONTRACTS.clear()
    try:yield
    finally:
        acoustic_cache._teacher_description=original
        acoustic_cache._CONTRACTS.clear()


def load_expected_parent(parent_path, *, expected_parent_sha, expected_parent_step):
    """同一只读句柄核验指定 SHA/步数，再严格验证全部实际训练状态。

    不查询 latest、不内置历史父、不改写实际 step。正式 endpoint 历史注记
    仅在组件验证视图中移除；原对象和最终输出始终原样继承该根状态。
    """
    if not isinstance(expected_parent_sha,str) or re.fullmatch(r'[0-9a-fA-F]{64}',expected_parent_sha) is None:
        raise ValueError('expected-parent-sha必须是明确的64位SHA256')
    if type(expected_parent_step) is not int or expected_parent_step<1:
        raise ValueError('expected-parent-step必须是正整数')
    path=relative(parent_path)
    def identity(info):return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    # Windows 的 fstat 与路径 stat 可能使用不同文件身份表示，分别核对各自快照。
    before_path=identity(path.stat())
    with path.open('rb') as handle:
        before=identity(os.fstat(handle.fileno()))
        actual_sha=hashlib.file_digest(handle,'sha256').hexdigest()
        if actual_sha!=expected_parent_sha.lower():raise ValueError('实际父SHA与expected-parent-sha不一致')
        handle.seek(0)
        parent=torch.load(handle,map_location='cpu',weights_only=False)
        if before!=identity(os.fstat(handle.fileno())) or before_path!=identity(path.stat()):
            raise ValueError('读取期间父文件变化或被替换')
    if type(parent.get('step')) is not int or parent['step']!=expected_parent_step:
        raise ValueError('实际父step与expected-parent-step不一致')
    view=parent
    if 'objective_migration' in parent:
        note=parent['objective_migration']
        if (not isinstance(note,dict) or note.get('schema')!='chaosinger.flow_endpoint.objective_migration.v1'
                or note.get('research_updates_adopted')!=0
                or note.get('new_config_hash')!=stable_hash(parent['config'])):
            raise ValueError('正式endpoint历史迁移注记与当前父配置不一致')
        view=dict(parent)
        del view['objective_migration']
    from training.acoustic_repair_migration import _validate_parent
    with preserve_rng_state():_validate_parent(view)
    return parent


def migrate_payload(parent,new_config,metadata,receipt,*,output_dir=None):
    """仅改变声明的数据/路径绑定，全部原权重、optimizer和其它根状态继承。"""
    old=config_from_dict(parent['config']).to_dict(); new=new_config.to_dict()
    expected=deepcopy(old);expected['training']['prepared_dir']=receipt['target']
    if output_dir is not None:
        relative(output_dir)
        expected['training']['output_dir']=output_dir
    if expected!=new:raise ValueError('数据迁移不允许更改损失/精度/日程/其它配置')
    if type(parent.get('step')) is not int or parent['step']<1:
        raise ValueError('实际父step必须为正整数')
    if 'progress' in parent and parent['progress']['step']!=parent['step']:
        raise ValueError('实际父根step与完整进度不一致')
    if metadata['vocabularies']!=parent['metadata']['vocabularies']:raise ValueError('词表/身份行发生变化')
    before=parent['metadata']['data']['splits'];after=metadata['data']['splits']
    for split in ('train','valid'):
        a=before[split].get('features',[]);b=after[split].get('features',[])
        if len(a)!=len(b):raise ValueError('UID/帧/顺序或split变化')
        proofs={item['uid']:item for item in receipt.get('proof',[])}
        for left,right in zip(a,b,strict=True):
            expected_row=deepcopy(left);expected_row['feature']=f'{receipt["target"]}/features.data'
            if left['uid'] in proofs:
                proof=proofs[left['uid']]
                if split!='train' or left['singer']!='Myun_bgy' or left['sha256']!=proof['old_feature_sha256']:
                    raise ValueError('父断点中的五条原身份/数组与证明不一致')
                expected_row['singer']='Myun_normal';expected_row['sha256']=proof['new_feature_sha256']
            if expected_row!=right:raise ValueError('断点特征身份/字节数/非目标摘要或顺序变化')
    result=dict(parent)
    result['config']=new
    result['metadata']=deepcopy(metadata)
    result['data_revision']={'schema':SCHEMA,'receipt_sha256':stable_hash(receipt),'source_data_fingerprint':parent['metadata']['data']['fingerprint'],
        'target_data_fingerprint':metadata['data']['fingerprint'],'source_step':parent['step'],'validation_inherited_unchanged_valid_arrays':True}
    # 所有张量和优化器槽按原对象继承；保存后还会逐结构读回验收。
    for key in parent:
        if key not in ('config','metadata') and result[key] is not parent[key]:raise AssertionError(key)
    return result


def migrate_checkpoint(parent_path,receipt_path,output,*,expected_parent_sha,expected_parent_step):
    """主线程执行：新断点独立落盘、读回，绝不覆盖旧断点。"""
    parent_path,receipt_path,output=map(relative,(parent_path,receipt_path,output))
    if output.exists():raise FileExistsError('禁止覆盖已有检查点')
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    parent=load_expected_parent(parent_path,expected_parent_sha=expected_parent_sha,
                                expected_parent_step=expected_parent_step)
    config=config_from_dict(parent['config']);config.training.prepared_dir=receipt['target']
    output_dir=output.parent.relative_to(relative('.')).as_posix()
    if relative(output_dir)==relative(config.training.output_dir):
        raise ValueError('新正式训练输出目录必须独立，禁止接管旧检查点目录')
    config.training.output_dir=output_dir
    from training.runner import inspect_prepared_data
    from training.acoustic_repair_migration import _same
    with preserve_rng_state(),revision_contract(receipt):prepared=inspect_prepared_data(config)
    payload=migrate_payload(parent,config,prepared.metadata,receipt,output_dir=output_dir)
    payload['data_revision']['source_parent_sha256']=expected_parent_sha.lower()
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.name+'.incomplete')
    if temporary.exists():raise FileExistsError('存在上次未完成检查点，请审阅后处理')
    torch.save(payload,temporary)
    saved=torch.load(temporary,map_location='cpu',mmap=True,weights_only=False)
    for key in parent:
        if key not in ('config','metadata') and not _same(parent[key],saved[key]):raise ValueError('训练状态未精确继承：'+key)
    if saved['metadata']!=prepared.metadata:raise ValueError('metadata读回不一致')
    del saved
    if file_sha256(parent_path)!=expected_parent_sha.lower():
        raise ValueError('发布前父SHA变化，禁止发布迁移检查点')
    temporary.rename(output)
    return {'path':output.relative_to(relative('.')).as_posix(),'sha256':file_sha256(output),
            'step':parent['step'],'source_parent_sha256':expected_parent_sha.lower(),'training_started':False}
