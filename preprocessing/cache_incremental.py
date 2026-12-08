"""G节双文件缓存增量事务。所有写入均受原缓存writer锁保护。

多文件替换不假装是文件系统的单条原子操作：先持久化验签事务日志，再依次
替换data/表/SQLite/manifest，读写入口在锁内先恢复日志；冻结reader发现身份变化
立即拒绝。崩溃后只按已签名临时文件roll-forward，不猜测、不运行提取模型。
"""
from __future__ import annotations
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

TRANSACTION_FILES = ('features.data','analysis.data','tables.json','index.sqlite3','manifest.json')


def _digest(value):
    from preprocessing.v3_contract import canonical_json
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def binding_fingerprints(binding, tables):
    """核心不包含来源集合、阶段采样、CSV全文件SHA和局部阈值；词表基础仍严格绑定。"""
    settings = binding.get('settings', {})
    core = {key: binding.get(key) for key in ('producer','models','observations','f0_source','storage_format')}
    core['settings'] = settings
    core['phoneme_policy'] = {key: tables[key] for key in ('vocabulary','languages','global_phonemes','merged_phoneme_groups','dictionary_sha256')}
    if binding.get('test_only'):
        # 测试也不允许抹掉显式生成版本，但数据集列表不是核心。
        core['test_revision'] = binding.get('revision')
    feature = {key: core[key] for key in ('settings','phoneme_policy')}
    feature['rmvpe'] = (binding.get('models') or {}).get('rmvpe')
    # 分析网络/VR权重变化允许analysis-only，基础DSP/对齐源码变化不允许复用features。
    producer = binding.get('producer') or {}
    feature['producer'] = {k:v for k,v in producer.items() if k in (
        'preprocessing/rmvpe.py','utils/audio.py','basics/phonemes.py')}
    feature['feature_math_sha256'] = binding.get('feature_math_sha256')
    return _digest(core), _digest(feature)


def _fsync_directory(root):
    # Windows没有目录fsync句柄语义；各文件仍逐个flush+fsync。Linux同步目录项。
    if os.name != 'nt':
        fd = os.open(root, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def recover_transaction(root):
    """调用者必须先持有.writer.lock；日志及临时目标不允许路径别名。"""
    from preprocessing.v3_cache import _atomic_write
    from preprocessing.v3_contract import sha256_file
    root=Path(root); journal=root/'.incremental-transaction.json'
    if not journal.exists(): return False
    if journal.is_symlink(): raise ValueError('增量事务日志不能是链接')
    ticket=json.loads(journal.read_bytes())
    if ticket.get('schema_version') != 3 or set(ticket.get('files',{}))-set(TRANSACTION_FILES):
        raise ValueError('增量事务日志格式无效')
    for name, part in ticket['files'].items():
        temp=part.get('temporary','')
        if Path(temp).name != temp or not temp.startswith('.g-txn-') or not temp.endswith('.tmp'):
            raise ValueError('事务临时文件名无效')
        candidate=root/temp; target=root/name
        if candidate.is_symlink() or target.is_symlink(): raise ValueError('事务目标不能是链接')
        # 先校验全部剩余目标；后一个文件损坏不能让前一个先被替换。
        actual=candidate if candidate.exists() else target
        if not actual.is_file() or sha256_file(actual)!=part['sha256']:
            raise ValueError('事务块丢失/损坏，保留现场：'+name)
    for name in TRANSACTION_FILES:
        if name not in ticket['files']: continue
        temp=root/ticket['files'][name]['temporary']
        if temp.exists(): os.replace(temp,root/name)
    _fsync_directory(root)
    journal.unlink()
    _fsync_directory(root)
    return True


def publish_transaction(root, staged):
    """暂存文件已经关闭并验签；journal一旦提交便由恢复路径完成，失败不回滚猜测。"""
    from preprocessing.v3_cache import _atomic_write
    from preprocessing.v3_contract import canonical_json,sha256_file
    root=Path(root)
    if not staged or set(staged)-set(TRANSACTION_FILES): raise ValueError('未知事务文件')
    ticket={'schema_version':3,'files':{name:{'temporary':Path(path).name,'sha256':sha256_file(path)} for name,path in staged.items()}}
    _atomic_write(root/'.incremental-transaction.json',(canonical_json(ticket)+'\n').encode('utf-8'))
    recover_transaction(root)


def _stage(root,name,payload):
    path=Path(root)/('.g-txn-'+uuid4().hex+'.'+name+'.tmp')
    with path.open('xb') as handle:
        handle.write(payload);handle.flush();os.fsync(handle.fileno())
    return path


class IncrementalCacheMixin:
    def _upgrade_binding(self, previous, table_payload, *, analysis_only=False):
        """只有显式incremental允许登记变化；歌手仅追加，已有ID和词表不能重排。"""
        from preprocessing.v3_cache import _read_manifest_file
        from preprocessing.v3_contract import canonical_json
        if previous['dataset_stage']!=self.dataset_stage:
            raise ValueError('增量操作不能跨pretrain/finetune')
        old=previous['tables']
        if any(old[key]!=self.tables[key] for key in old if key!='speakers'):
            raise ValueError('增量不能修改已有词表/语言/共享策略')
        if any(self.tables['speakers'].get(k)!=v for k,v in old['speakers'].items()):
            raise ValueError('增量歌手表只允许在末尾追加，禁止删除或重排')
        before=binding_fingerprints(previous['binding'],old)
        after=binding_fingerprints(self.binding,self.tables)
        if before[0]!=after[0] and not (analysis_only and before[1]==after[1]):
            raise ValueError('core_producer_sha256变化，必须重建；analysis-only也不能改变基础特征合同')
        staged={}
        temp_db=self.root/('.g-txn-'+uuid4().hex+'.index.sqlite3.tmp')
        with closing(self._db()) as db, closing(sqlite3.connect(temp_db)) as snapshot:
            db.backup(snapshot)
            with snapshot:
                self._set(snapshot,'binding',self.binding)
                self._set(snapshot,'complete',False)
                self._set(snapshot,'storage',None)
                self._set(snapshot,'coverage',None)
        with temp_db.open('r+b') as handle: os.fsync(handle.fileno())
        staged['index.sqlite3']=temp_db
        staged['tables.json']=_stage(self.root,'tables.json',table_payload)
        document=deepcopy(previous)
        document.update(binding=self.binding,binding_sha256=self.binding_sha256,
            tables=self.tables,tables_sha256=self.tables_sha256,complete=False,storage=None,supervision_coverage=None,
            registry=self.binding.get('registry'),core_producer_sha256=after[0],feature_producer_sha256=after[1])
        for key in ('vocab_size','global_phonemes','merged_phoneme_groups','dictionary_sha256'):
            document[key]=deepcopy(self.tables[key])
        staged['manifest.json']=_stage(self.root,'manifest.json',(canonical_json(document)+'\n').encode('utf-8'))
        publish_transaction(self.root,staged)
        _read_manifest_file(self.path)

    def entry(self, uid):
        """仅访问目标SQLite主键，不为单条analysis-only查找遍历整库。"""
        with self.lock, closing(self._db()) as db:
            self._check_db(db)
            row = db.execute('SELECT entry FROM items WHERE uid=?', (uid,)).fetchone()
            return None if row is None else json.loads(row[0])

    def entry_matches(self,uid,*,item_input_sha256):
        """SQLite主键O(1)复用既有偏移；封口仍独立遍历并验SHA/覆盖率。"""
        with self.lock,closing(self._db()) as db:
            self._check_db(db)
            row=db.execute('SELECT entry FROM items WHERE uid=?',(uid,)).fetchone()
            if row is None:return False
            entry=json.loads(row[0])
            return entry.get('item_input_sha256',entry['input_sha256'])==item_input_sha256

    def remove(self,*,dataset_names=(),uids=(),keep_uids=None):
        """只退休索引引用，原始录音和其它活跃块零重算。"""
        from preprocessing.v3_contract import canonical_json
        removed=[];datasets=set(dataset_names);uids=set(uids)
        keep=None if keep_uids is None else set(keep_uids)
        with self.lock,closing(self._db()) as db:
            self._check_db(db)
            entries={uid:json.loads(entry) for uid,entry in db.execute('SELECT uid,entry FROM items')}
            known_datasets={e['dataset_name'] for e in entries.values()}|{(e.get('source_record') or {}).get('registry_name') for e in entries.values()}
            if datasets-known_datasets or uids-entries.keys():raise ValueError('待删除数据集/UID不存在')
            cleanup=self._meta(db,'cleanup')
            with db:
                for uid,entry in entries.items():
                    source=entry.get('source_record') or {}
                    if uid in uids or entry['dataset_name'] in datasets or source.get('registry_name') in datasets or (keep is not None and uid not in keep):
                        db.execute('DELETE FROM items WHERE uid=?',(uid,));removed.append(uid)
                        cleanup.append({'uid':uid,'payloads':entry['payloads'],'reason':'removed_active_item'})
                if removed:
                    for uid,entry in entries.items():
                        if uid in removed:continue
                        if entry.get('prev_uid') in removed:
                            entry['prev_uid']=None
                            if isinstance(entry.get('source_record'),dict):entry['source_record']['prev_uid']=None
                            db.execute('UPDATE items SET entry=? WHERE uid=?',(canonical_json(entry),uid))
                    for key,value in (('cleanup',cleanup),('complete',False),('storage',None),('coverage',None)):
                        self._set(db,key,value)
            if removed:self._commit_manifest(self._current())
        return removed

    def compact(self):
        """流式拷贝活跃NPZ块，逐块及整文件SHA验证，模型推理次数为零。"""
        from preprocessing.v3_cache import _storage_snapshot,_payload_identity,_load_payload,_atomic_write
        from preprocessing.v3_contract import canonical_json,sha256_file
        with self.lock:
            document=self._current()
            if not document.get('complete'):raise ValueError('紧缩必须先封口活跃集合')
            staged={};entries=deepcopy(document['items']);before=sum(p.stat().st_size for p in self.data_paths.values())
            for role in ('features','analysis'):
                path=self.root/('.g-txn-'+uuid4().hex+'.'+role+'.data.tmp')
                with path.open('xb') as output, self.data_paths[role].open('rb') as source:
                    for uid,entry in entries.items():
                        part=entry['payloads'][role];source.seek(part['offset']);remaining=part['size_bytes'];digest=hashlib.sha256();offset=output.tell()
                        while remaining:
                            block=source.read(min(1024*1024,remaining))
                            if not block:raise ValueError('活跃缓存块被截断：'+uid)
                            output.write(block);digest.update(block);remaining-=len(block)
                        if digest.hexdigest()!=part['sha256']:raise ValueError('紧缩前活跃块SHA损坏：'+uid)
                        part['offset']=offset
                    output.flush();os.fsync(output.fileno())
                staged[role+'.data']=path
            for entry in entries.values():entry['sha256']=_payload_identity(entry['payloads'])
            storage={role:{'file':role+'.data','size_bytes':staged[role+'.data'].stat().st_size,'sha256':sha256_file(staged[role+'.data'])} for role in ('features','analysis')}
            temp_db=self.root/('.g-txn-'+uuid4().hex+'.index.sqlite3.tmp')
            with closing(self._db()) as db,closing(sqlite3.connect(temp_db)) as snapshot:
                self._check_db(db);db.backup(snapshot)
                with snapshot:
                    for uid,entry in entries.items():snapshot.execute('UPDATE items SET entry=? WHERE uid=?',(canonical_json(entry),uid))
                    for key,value in (('storage',storage),('cleanup',[]),('committed_ends',{r:storage[r]['size_bytes'] for r in storage})):
                        self._set(snapshot,key,value)
                if snapshot.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('紧缩索引完整性失败')
            with temp_db.open('r+b') as handle: os.fsync(handle.fileno())
            staged['index.sqlite3']=temp_db
            document.update(items=entries,storage=storage,cleanup=[],num_items=len(entries),
                num_frames=sum(e['num_frames'] for e in entries.values()))
            staged['manifest.json']=_stage(self.root,'manifest.json',(canonical_json(document)+'\n').encode('utf-8'))
            publish_transaction(self.root,staged)
            return {'compacted':True,'before_bytes':before,'after_bytes':sum(v['size_bytes'] for v in storage.values()),'model_calls':0}
