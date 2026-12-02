"""bgy 五条身份修订：只在独立 FICLONE 副本写入，原数据始终只读。"""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import hashlib

import h5py
import numpy as np
import torch
from basics.config import project_path, config_from_dict
from modules.neural.split import VarianceSinger
from training.data import collate_batch
from training.acoustic_cache import CONDITION_FIELDS, _collect_base, _teacher_description, _validate_arrays, _read_metadata
from utils.checkpoint import stable_hash, file_sha256, preserve_rng_state
from utils.indexed_datasets import IndexedFeatureReader, feature_digest
from utils.shared_features import feature_layout, seal_acoustic_region, base_feature_identity

SCHEMA = 'chaosinger.bgy_identity_revision.v1'


def relative(value):
    """所有入口只接受项目相对路径，拒绝越界与现行数据别名。"""
    return project_path(value, output=True)


def reflink(source, target):
    """不提供普通大文件复制降级：不支持 COW 就明确停止。"""
    import fcntl
    with Path(source).open('rb') as old, Path(target).open('xb') as new:
        try:
            fcntl.ioctl(new.fileno(), 0x40049409, old.fileno())
        except BaseException:
            new.close()
            Path(target).unlink(missing_ok=True)
            raise RuntimeError('FICLONE 不可用；禁止普通复制或就地修改') from None


def probe(directory):
    """在候选目录的小临时文件验证真实 FICLONE 和写后隔离，不动正式输入。"""
    directory = relative(directory)
    if not directory.is_dir():
        raise ValueError('探针目录必须已存在')
    with tempfile.TemporaryDirectory(prefix='.bgy-probe-', dir=directory) as temp:
        a, b = Path(temp) / 'a', Path(temp) / 'b'
        a.write_bytes(b'B' * 4096)
        reflink(a, b)
        if b.read_bytes() != b'B' * 4096:
            raise RuntimeError('FICLONE 返回成功但目标字节不完整，禁止构建')
        with b.open('r+b') as handle:
            handle.write(b'C')
        if a.read_bytes() != b'B' * 4096 or b.read_bytes() != b'C' + b'B' * 4095:
            raise RuntimeError('FICLONE 写后隔离或目标写入不成立')
    return {'ficlone': True, 'free_bytes': shutil.disk_usage(directory).free}


def require_clone_quota(source_path, source_stat, free_bytes):
    """为整容器的重复项目配额、清单和正式保存/环境预留空间。

    AutoDL XFS 实测中，FIEMAP 确认物理区块共享，项目可用配额仍按每份
    reflink 的分配块减少。因此不能仅按五条的预期 COW 修改量检查。
    本函数只判断容量，不创建目录或文件，更不提供普通复制降级。
    """
    names = ('vocabulary.json', 'speakers.json', 'languages.json',
             'train.jsonl', 'valid.jsonl', 'report.json')
    companion_bytes = sum((source_path / name).stat().st_size for name in names
                          if (source_path / name).is_file())
    # 取逻辑/分配字节较大者，兼容缺少 st_blocks 或稀疏容器的情况。
    clone_bytes = max(source_stat.st_size, getattr(source_stat, 'st_blocks', 0) * 512)
    reserve_bytes = 10 * 1024**3
    metadata_budget = 2 * companion_bytes + 64 * 1024**2
    required = clone_bytes + reserve_bytes + metadata_budget
    if free_bytes < required:
        raise OSError(f'项目配额不足：FICLONE整容器需{clone_bytes}字节，'
                      f'另保留{reserve_bytes}字节及清单预算{metadata_budget}字节；'
                      f'需至少{required}字节，实际{free_bytes}字节。禁止普通复制降级。')
    return {'clone_charge_bytes': clone_bytes, 'reserve_bytes': reserve_bytes,
            'metadata_budget_bytes': metadata_budget, 'required_free_bytes': required,
            'observed_free_bytes': free_bytes}


class _Region(io.RawIOBase):
    """副本内的可写 HDF5 视图；基础区严格限界，教师尾区允许有限增长。"""
    def __init__(self, path, offset, length, *, grow=False):
        super().__init__()
        self.handle = Path(path).open('r+b', buffering=0)
        self.offset, self.length, self.grow = offset, length, grow
        self.maximum = length + 32 * 1024 * 1024 if grow else length
        self.failed = None
        self.position = 0
    def readable(self): return True
    def writable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        target = offset + (self.position if whence == 1 else self.length if whence == 2 else 0)
        if target < 0: raise ValueError('HDF5 区段越界')
        self.position = target
        return target
    def readinto(self, buffer):
        count = min(len(buffer), max(0, self.length - self.position))
        self.handle.seek(self.offset + self.position)
        data = self.handle.read(count)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)
    def write(self, data):
        end = self.position + len(data)
        # 原项目已有经验：fileobj 回调直接抛容量错误会触发原生析构异常。
        # 失败后只推进虚拟游标供 HDF5 退出；整个候选副本不会发布。
        if not self.grow and end > self.length:
            self.failed = '基础 HDF5 扩展将覆盖教师区；布局不支持本次原位 COW 补丁'
        if self.grow and end > self.maximum:
            self.failed = '教师 HDF5 元信息增长异常，拒绝发布'
        if self.failed is None:
            self.handle.seek(self.offset + self.position)
            self.handle.write(data)
            self.length = max(self.length, end)
        self.position = end
        return len(data)
    def truncate(self, size=None):
        size = self.position if size is None else size
        if self.grow and self.failed is None:
            self.handle.truncate(self.offset + size)
            self.length = size
        return size
    def flush(self):
        if self.handle is not None: self.handle.flush()
    def close(self):
        if self.handle is not None:
            super().close()
            self.handle.close()
            self.handle = None


@contextmanager
def edit_region(path, offset, length, *, grow=False):
    """仅用于尚未发布的独立副本；区段增长失败时丢弃候选，绝不损伤源。"""
    view = _Region(path, offset, length, grow=grow)
    try:
        with h5py.File(view, 'r+') as handle:
            yield handle
        if view.failed: raise RuntimeError(view.failed)
    finally:
        view.close()


def _rows(root):
    return {split: [json.loads(line) for line in (root / f'{split}.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            for split in ('train', 'valid')}


def validate_rows(before, after, source, target):
    """验证每条原顺序和全部语义字段，白名单只含路径及五条身份/摘要。"""
    changed = []
    for split in ('train', 'valid'):
        if len(before[split]) != len(after[split]): raise ValueError('记录数变化')
        for old, new in zip(before[split], after[split], strict=True):
            expected = deepcopy(old)
            expected['feature'] = f'{target}/features.data'
            if 'tables' in expected:
                expected['tables'] = {name: f'{target}/{name}.json' for name in ('vocabulary','speakers','languages')}
            if old['dataset'] == 'bgy':
                if split != 'train' or old['singer'] != 'Myun_bgy': raise ValueError('bgy 范围不是原五条 train')
                expected['singer'] = 'Myun_normal'
                expected['feature_sha256'] = new['feature_sha256']
                changed.append(old['uid'])
            if expected != new: raise ValueError(f'越界修订：{old["uid"]}')
    if len(changed) != 5 or len(set(changed)) != 5: raise ValueError('修订必须恰好五个 bgy UID')
    return changed


def revise(config, parent, source, target, *, _clone=None):
    """生成新数据目录及强绑定回执；只对五句执行冻结教师 CPU 推理。

    _clone 仅供小型 CPU 夹具注入复制函数，CLI 始终强制真实 FICLONE。
    整个目录在所有检查成功前不标记 ready；异常保留 incomplete 供审计。
    """
    source_path, target_path = relative(source), relative(target)
    if target_path.exists() or source_path == target_path or source_path in target_path.parents:
        raise ValueError('目标须为源目录外的全新版本目录')
    expected = parent['metadata']['data']['acoustic_cache']
    tables = {name: json.loads((source_path/f'{name}.json').read_text(encoding='utf-8-sig')) for name in ('vocabulary','speakers','languages')}
    if len(tables['speakers']) != 26 or tables['speakers'].get('Myun_bgy') != 1 or tables['speakers'].get('Myun_normal') != 3:
        raise ValueError('必须保留原26行身份表以及ID1/ID3')
    if any(tables[k] != parent[k] for k in tables): raise ValueError('表与父断点不同')
    if config.training.prepared_dir != source: raise ValueError('配置与来源目录不一致')
    old_file = source_path/'features.data'
    size, region = feature_layout(old_file)
    if region is None or old_file.stat().st_size != expected['bytes']:
        raise ValueError('需要父断点绑定的完整 embedded 容器，基础区副本不能迁移')
    old_stat = old_file.stat()
    quota = None
    if _clone is None:
        if source_path.stat().st_dev != target_path.parent.stat().st_dev:
            raise ValueError('FICLONE源与新目录必须位于同一文件系统')
        status = probe(str(target_path.parent.relative_to(relative('.'))).replace('\\','/'))
        quota = require_clone_quota(source_path, old_stat, status['free_bytes'])
    if file_sha256(old_file) != expected['sha256']: raise ValueError('源容器SHA与父断点不符')
    rows = _rows(source_path)
    for split in rows:
        if file_sha256(source_path/f'{split}.jsonl') != parent['metadata']['data']['splits'][split]['manifest_sha256']:
            raise ValueError('源清单不属于父断点')
    with IndexedFeatureReader(old_file, region=region, allow_waveform_deflate=True) as reader:
        old_meta = _read_metadata(reader)
    if stable_hash(old_meta['binding']) != expected['binding_sha256']: raise ValueError('原缓存绑定不符')
    if old_meta['count'] != sum(map(len, rows.values())): raise ValueError('原缓存与清单覆盖数不一致')
    description, teacher_config, weights = _teacher_description(config, old_meta['binding']['base'], tables)
    if description != old_meta['binding']['teacher']: raise ValueError('实际冻结教师与缓存不同')
    with preserve_rng_state():
        teacher = VarianceSinger(teacher_config, len(tables['vocabulary']), 26, len(tables['languages'])).cpu().float().eval()
    teacher.load_state_dict(weights, strict=True)
    teacher.requires_grad_(False)
    target_path.mkdir()
    (target_path/'INCOMPLETE').write_text(SCHEMA, encoding='utf-8')
    clone = _clone or reflink
    clone(old_file, target_path/'features.data')
    new_file = target_path/'features.data'
    # ioctl成功和长度正确不足以证明完整克隆；任何改写前都重验目标原SHA。
    if new_file.stat().st_size != old_stat.st_size or file_sha256(new_file) != expected['sha256']:
        raise RuntimeError('FICLONE目标完整SHA/长度与源不符，未执行任何身份或教师改写')
    for name in tables: shutil.copyfile(source_path/f'{name}.json',target_path/f'{name}.json')
    predictions, records, proof = {}, {}, []
    with IndexedFeatureReader(old_file) as base_reader, IndexedFeatureReader(old_file,region=region,allow_waveform_deflate=True) as cached:
        for row in rows['train']:
            if row['dataset'] != 'bgy': continue
            if row['singer'] != 'Myun_bgy': raise ValueError('bgy 旧身份不符')
            key, uid = row['feature_index'],row['uid']
            arrays = base_reader.read(key,uid=uid,checksum=row['feature_sha256'])
            if int(arrays['speaker_id']) != 1: raise ValueError('bgy 数组旧ID不是1')
            revised = dict(arrays,speaker_id=np.asarray(3,dtype=arrays['speaker_id'].dtype))
            digest = feature_digest(revised)
            item = {k:torch.from_numpy(np.array(v,copy=True)) for k,v in revised.items()}
            batch = collate_batch([item])
            with torch.inference_mode(),torch.autocast('cpu',enabled=False): result=teacher.predict(batch)
            predicted = {name:result[name][0].numpy().copy() for name in CONDITION_FIELDS}
            old_cache = cached.read(key,uid=uid)
            new_cache = {**old_cache,**predicted}
            _validate_arrays(new_cache,row['num_frames'],config.audio['hop_size'],waveform=old_meta['binding']['waveform'])
            predictions[key] = new_cache
            records[key] = (revised,digest)
            proof.append({'uid':uid,'key':key,'old_feature_sha256':row['feature_sha256'],'new_feature_sha256':digest,
                          'old_cache_sha256':feature_digest(old_cache),'new_cache_sha256':feature_digest(new_cache)})
            row['singer']='Myun_normal';row['feature_sha256']=digest
    if len(proof)!=5: raise ValueError('不是恰好五条bgy')
    # 常规 HDF5 vlen 属性修改会扩展基础区；这里只做等宽字节替换。
    # 先用只读 HDF5 取得真实连续标量偏移，再在基础区寻找64字节摘要。
    # 匹配数必须恰好等于五个目标组的引用数；历史重复/未知布局直接拒绝。
    replacements = {}
    scalar_writes = []
    with h5py.File(new_file, 'r') as handle:
        for item in proof:
            group = handle['records'][item['key']]
            dataset = group['speaker_id']
            location = dataset.id.get_offset()
            if location is None or dataset.shape != () or dataset.compression is not None:
                raise ValueError('speaker_id 不是可定位的连续标量，禁止改写布局')
            scalar_writes.append((location, np.asarray(1,dtype=dataset.dtype).tobytes(),
                                  np.asarray(3,dtype=dataset.dtype).tobytes()))
            old = item['old_feature_sha256'].encode('ascii')
            after = item['new_feature_sha256'].encode('ascii')
            entry = replacements.setdefault(old, {'new':after,'count':0,'offsets':set()})
            if entry['new'] != after: raise ValueError('同一旧摘要映射到不同新摘要')
            entry['count'] += 1
    with new_file.open('rb') as handle:
        position, tail = 0, b''
        while position < size:
            block = handle.read(min(8*1024*1024,size-position))
            if not block: raise ValueError('基础区提前结束')
            window = tail + block
            origin = position - len(tail)
            for needle, entry in replacements.items():
                index = window.find(needle)
                while index >= 0:
                    entry['offsets'].add(origin+index)
                    index = window.find(needle,index+1)
            position += len(block)
            tail = window[-63:]
    for entry in replacements.values():
        if len(entry['offsets']) != entry['count']:
            raise ValueError('基础区摘要出现次数不符；未知/重复堆布局禁止发布')
    with new_file.open('r+b',buffering=0) as handle:
        for location, before, after in scalar_writes:
            if location+len(before)>size: raise ValueError('标量越过基础区')
            handle.seek(location)
            if handle.read(len(before))!=before: raise ValueError('原标量字节变化')
            handle.seek(location);handle.write(after)
        for before, entry in replacements.items():
            for location in entry['offsets']:
                handle.seek(location)
                if handle.read(64)!=before: raise ValueError('原摘要字节变化')
                handle.seek(location);handle.write(entry['new'])
        handle.flush();os.fsync(handle.fileno())
    for split,values in rows.items():
        for row in values:
            row['feature']=f'{target}/features.data'
            if 'tables' in row: row['tables']={name:f'{target}/{name}.json' for name in tables}
        (target_path/f'{split}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n' for row in values),encoding='utf-8')
    original_rows=_rows(source_path)
    validate_rows(original_rows,rows,source,target)
    new_config=deepcopy(config);new_config.training.prepared_dir=target
    new_base,_,_=_collect_base(new_config,waveform=False)
    if 'analysis' in old_meta['binding']['base']:new_base['analysis']=deepcopy(old_meta['binding']['base']['analysis'])
    new_meta=deepcopy(old_meta);new_meta['binding']['base']=new_base
    new_meta['binding_sha256']=stable_hash(new_meta['binding'])
    # 只写五条条件；不写任何 waveform，也不重建其余29967条条件。
    with new_file.open('r+b') as handle:handle.truncate(region[0]+region[1])
    with edit_region(new_file,region[0],region[1],grow=True) as handle:
        for key,arrays in predictions.items():
            group=handle['records'][key]
            for name in CONDITION_FIELDS:
                if group[name].shape!=arrays[name].shape or group[name].dtype!=arrays[name].dtype:raise ValueError('教师数组布局变化')
                group[name][...]=arrays[name]
            group.attrs.modify('sha256',feature_digest(arrays))
        entries=[[row['uid'],str(handle['records'][row['feature_index']].attrs['sha256']),int(handle['records'][row['feature_index']].attrs['bytes'])] for split in rows.values() for row in split]
        new_meta['index_sha256']=stable_hash(sorted(entries))
        handle.attrs.modify('acoustic_cache_metadata',json.dumps(new_meta,ensure_ascii=False,sort_keys=True,separators=(',',':')))
    seal_acoustic_region(new_file,region[0])
    # 完整旧区段为 COW 快照；写入操作没有触碰 waveform 或非目标记录。
    with IndexedFeatureReader(new_file) as reader,IndexedFeatureReader(new_file,region=feature_layout(new_file)[1],allow_waveform_deflate=True) as cache:
        for item in proof:
            reader.read(item['key'],uid=item['uid'],checksum=item['new_feature_sha256'])
            cache.read(item['key'],uid=item['uid'],checksum=item['new_cache_sha256'])
    if any(getattr(old_file.stat(), k)!=getattr(old_stat, k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')):raise RuntimeError('源数据在修订期间变化，候选禁止发布')
    receipt={'schema':SCHEMA,'status':'ready','source':source,'target':target,'source_cache_sha256':expected['sha256'],
             'source_binding':old_meta['binding'],'target_binding':new_meta['binding'],'proof':proof,
             'target_cache_sha256':file_sha256(new_file),'target_index_sha256':new_meta['index_sha256'],
             'source_stat':[old_stat.st_dev,old_stat.st_ino,old_stat.st_size,old_stat.st_mtime_ns],
             'table_sha256':{name:file_sha256(target_path/f'{name}.json') for name in tables},
             'source_manifest_sha256':{split:file_sha256(source_path/f'{split}.jsonl') for split in rows},
             'target_manifest_sha256':{split:file_sha256(target_path/f'{split}.jsonl') for split in rows},
             'teacher_predictions':5,'teacher':description,'unchanged_records':sum(map(len,rows.values()))-5,
             'all_waveforms_and_nonidentity_arrays_preserved':True,'storage':'FICLONE' if _clone is None else 'test_fixture_copy',
             'quota_preflight':quota,'clone_sha256_verified_before_modification':expected['sha256']}
    if (source_path/'report.json').exists():
        report=json.loads((source_path/'report.json').read_text(encoding='utf-8-sig'))
        report.update(output_dir=target,identity_revision={'schema':SCHEMA,'proof':proof})
        (target_path/'report.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8')
    (target_path/'bgy_revision.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (target_path/'INCOMPLETE').unlink()
    return receipt
