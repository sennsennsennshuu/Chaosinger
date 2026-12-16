"""v3安全检查点：同目录原子提交、完整恢复、摘要验签和统一保留策略。"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,json,os,random,uuid
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
FORMAT_VERSION=3

class CheckpointError(ValueError):
    """契约或完整性错误必须显式失败，不降级载入旧模型。"""

def stable_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')).hexdigest()

def file_sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def contained_path(value):
    path=Path(value)
    if path.is_absolute() or path.drive:raise ValueError('检查点路径必须相对项目根')
    result=(ROOT/path).resolve()
    if not result.is_relative_to(ROOT):raise ValueError('检查点不能写到v3项目外')
    return result

def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().to('cpu').clone()
    if isinstance(value,dict):return {key:cpu_tree(item) for key,item in value.items()}
    if isinstance(value,list):return [cpu_tree(item) for item in value]
    if isinstance(value,tuple):return tuple(cpu_tree(item) for item in value)
    if value is None or isinstance(value,(bool,int,float,str)):return value
    raise TypeError(f'检查点包含不安全对象{type(value).__name__}')

def capture_rng_state():
    state=np.random.get_state()
    return {'python':random.getstate(),'numpy_name':state[0],'numpy_keys':torch.from_numpy(state[1].astype(np.int64)),
        'numpy_pos':state[2],'numpy_has_gauss':state[3],'numpy_cached_gauss':state[4],
        'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state((state['numpy_name'],state['numpy_keys'].numpy().astype(np.uint32),
        state['numpy_pos'],state['numpy_has_gauss'],state['numpy_cached_gauss']))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda'])!=torch.cuda.device_count():
            raise CheckpointError('严格续训的CUDA RNG设备数不同')
        torch.cuda.set_rng_state_all(state['cuda'])

@contextmanager
def preserve_rng_state():
    state=capture_rng_state()
    try:yield
    finally:restore_rng_state(state)

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        # 只清理本次 UUID 临时文件；旧 latest 始终保持完整可读。
        temporary.unlink(missing_ok=True)


def validate_checkpoint(payload):
    if not isinstance(payload,dict) or type(payload.get('schema_version')) is not int or payload.get('schema_version')!=3:
        raise CheckpointError('只允许schema_version=3，禁止v2旧权重混载')
    if payload.get('interface')!='chaosinger.v3.checkpoint.v1':raise CheckpointError('检查点接口不符')
    state=payload.get('model')
    if not isinstance(state,dict) or not state:raise CheckpointError('模型state_dict缺失')
    marker=state.get('_chaosinger_contract_revision')
    if (not isinstance(marker,torch.Tensor) or marker.dtype!=torch.int64
            or marker.ndim!=0 or marker.item()!=3):
        raise CheckpointError('必须有根 int64 标量 revision3 buffer')
    revisions=[value for key,value in state.items() if key.endswith('_chaosinger_contract_revision')]
    if not revisions or any(not isinstance(value,torch.Tensor) or value.numel()!=1 or value.item()!=3 for value in revisions):
        raise CheckpointError('缺失或错误的持久化v3契约buffer')
    if type(payload.get('step')) is not int or payload['step']<0:raise CheckpointError('检查点步数非法')
    for name,tensor in state.items():
        if not isinstance(tensor,torch.Tensor) or tensor.layout!=torch.strided or not torch.isfinite(tensor).all():
            raise CheckpointError(f'非法模型张量{name}')
    return payload

def resolve_checkpoint_reference(path):
    """解析实际 PT 并返回 (项目内绝对 Path, 实际文件 SHA)。

    latest.json 只是提交索引，验收与教师绑定必须使用它引用的实际 PT 摘要。
    返回路径仍限制在 v3 内；调用者写审计时应转为相对路径。
    """
    resolved=contained_path(path).resolve()
    if not resolved.is_relative_to(ROOT):raise CheckpointError('检查点链接越过 v3 根')
    expected=None
    if resolved.suffix=='.json':
        index=json.loads(resolved.read_text(encoding='utf-8'))
        if type(index.get('schema_version')) is not int or index.get('schema_version')!=3:
            raise CheckpointError('旧检查点索引被拒绝')
        name=index.get('checkpoint','')
        if not isinstance(name,str) or Path(name).name!=name or not name or any(c in name for c in '/\\:'):
            raise CheckpointError('检查点索引路径越界')
        expected=index.get('sha256')
        if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
            raise CheckpointError('检查点索引缺少合法 SHA256')
        if type(index.get('step')) is not int or index['step']<0:
            raise CheckpointError('检查点索引缺少合法更新步数')
        resolved=(resolved.parent/name).resolve()
        if not resolved.is_relative_to(ROOT):raise CheckpointError('检查点目标越过 v3 根')
    if resolved.suffix!='.pt':raise CheckpointError('完整模型检查点必须为 .pt')
    digest=file_sha256(resolved)
    if expected is not None and digest!=expected:raise CheckpointError('检查点摘要不符')
    return resolved,digest


def read_checkpoint(path):
    original=contained_path(path)
    if original.suffix=='.json':
        resolved,_=resolve_checkpoint_reference(path)
    else:
        resolved=original.resolve()
        if not resolved.is_relative_to(ROOT):raise CheckpointError('检查点链接越过 v3 根')
    payload=validate_checkpoint(torch.load(resolved,map_location='cpu',weights_only=True))
    if original.suffix=='.json':
        index=json.loads(original.read_text(encoding='utf-8'))
        if payload['step']!=index.get('step'):raise CheckpointError('检查点索引步数与实际 PT 不同')
    return payload


class CheckpointManager:
    """VAR/ACO相同：10k正整数倍永久保留，与最近5次完整提交取并集。"""
    def __init__(self,output_dir,keep_checkpoints=5,permanent_ckpt_start=10000,permanent_ckpt_interval=10000):
        self.output_dir=contained_path(output_dir)
        if self.output_dir == ROOT/'work' or not self.output_dir.is_relative_to(ROOT/'work'):
            raise CheckpointError('续训检查点只能写入 work 子目录')
        if keep_checkpoints<1 or permanent_ckpt_interval<1:raise ValueError('非法保留策略')
        self.keep=keep_checkpoints;self.start=permanent_ckpt_start;self.interval=permanent_ckpt_interval
    def save(self,payload):
        payload=cpu_tree(payload);validate_checkpoint(payload)
        self.output_dir.mkdir(parents=True,exist_ok=True)
        name=f'step_{payload["step"]:09d}_{uuid.uuid4().hex}.pt'
        target=self.output_dir/name;temporary=target.with_suffix('.tmp')
        committed=False
        try:
            with temporary.open('xb') as stream:
                torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
            validate_checkpoint(torch.load(temporary,map_location='cpu',weights_only=True))
            digest=file_sha256(temporary);os.replace(temporary,target)
            # latest 是唯一提交点；此前失败绝不清理任何已提交历史权重。
            atomic_json(self.output_dir/'latest.json',{'schema_version':3,'checkpoint':name,
                'step':payload['step'],'sha256':digest})
            committed=True
        finally:
            temporary.unlink(missing_ok=True)
            if not committed and target.exists():
                latest=self.output_dir/'latest.json'
                referenced=False
                if latest.is_file():
                    try:referenced=json.loads(latest.read_text(encoding='utf-8')).get('checkpoint')==name
                    except (OSError,ValueError):pass
                if not referenced:target.unlink(missing_ok=True)
        entries=sorted(self.output_dir.glob('step_?????????_*.pt'),key=lambda p:(int(p.name.split('_')[1]),p.stat().st_mtime_ns))
        recent=set(entries[-self.keep:]);errors=[]
        for path in entries:
            step=int(path.name.split('_')[1]);permanent=step>=self.start and step%self.interval==0
            if path not in recent and not permanent:
                try:path.unlink()
                except OSError as error:errors.append(str(error))
        return {'path':target.relative_to(ROOT).as_posix(),'sha256':digest,'step':payload['step'],'cleanup_errors':errors}
    def load(self,path):return read_checkpoint(path)

    def publish_final(self, task, stage, step):
        """仅复制已提交且可验签的最终检查点，不发布日志、索引或临时文件。"""
        import shutil
        if task not in ('variance','acoustic') or stage not in ('pretrain','finetune') or step <= 0:
            raise CheckpointError('最终模型的任务、阶段或步数不合法')
        index = (self.output_dir / 'latest.json').relative_to(ROOT)
        source, digest = resolve_checkpoint_reference(index)
        if source.parent != self.output_dir or json.loads((ROOT/index).read_bytes())['step'] != step:
            raise CheckpointError('最终步数或检查点目录与已提交索引不一致')
        folder = ROOT / 'artifacts' / 'weights' / task / stage
        if folder.resolve() != folder:
            raise CheckpointError('最终权重路径禁止经过链接')
        folder.mkdir(parents=True,exist_ok=True)
        target = folder / f'step_{step:09d}_{digest[:16]}.pt'
        if target.is_symlink():
            raise CheckpointError('最终权重不能是链接')
        if not target.exists():
            # 在工作区完成拷贝和校验；跨设备时拒绝退化为非原子发布。
            temporary = self.output_dir / (uuid.uuid4().hex + '.publishing')
            try:
                with source.open('rb') as src, temporary.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
                    dst.flush()
                    os.fsync(dst.fileno())
                if file_sha256(temporary) != digest:
                    raise CheckpointError('最终权重复制后校验失败')
                os.replace(temporary,target)
            finally:
                temporary.unlink(missing_ok=True)
        elif file_sha256(target) != digest:
            raise CheckpointError('已有同名成品的内容不同，拒绝覆盖')
        return target.relative_to(ROOT).as_posix()

