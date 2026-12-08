"""把已验收v3同步到独立云端根目录；任何网络动作之前先检查本地全部门禁。

包只包含可复现源码、配置、词典和测试，可选加入v3自己的冻结输入模型；不带env、
旧缓存、旧权重或个人密钥。SSH密码只从进程环境读取，不写日志或源码。
"""
from __future__ import annotations
import argparse,errno,hashlib,json,os,shlex,stat,tarfile
from pathlib import Path, PurePosixPath
from uuid import uuid4
from basics.config import PROJECT_ROOT,artifact_path
from training.runner import require_training_gates,source_identity
from utils.checkpoint import atomic_json,file_sha256
from scripts.cloud_unpack import REMOTE_ROOT, UPLOAD_NAME, _member
CODE_DIRS=('basics','modules','preprocessing','training','inference','deployment','scripts','utils','configs','test','dictionaries','docs','samples')

def package_sources(*,include_models=False,include_auto_label_models=False):
    require_training_gates()
    output=artifact_path('artifacts/cloud_sync');output.mkdir(parents=True,exist_ok=True)
    source_id=source_identity()
    package=output/(source_id[:16]+'.tar.gz')
    paths=[]
    for name in CODE_DIRS:
        for path in (PROJECT_ROOT/name).rglob('*'):
            if (path.is_file() and '__pycache__' not in path.parts and 'artifacts' not in path.relative_to(PROJECT_ROOT).parts
                    and (path.suffix in ('.py','.yaml','.txt','.json','.md','.ps1','.sh','.typed')
                         or path.name in ('LICENSE','NOTICE','COPYING'))):
                paths.append(path)
    for name in ('README.md','use.md','TODO.md','requirements.txt','.gitignore','.gitattributes','LICENSE'):
        path=PROJECT_ROOT/name
        if path.is_file():paths.append(path)
    # 同步标准空根的占位文件，不把录音或任何训练工程随源码带入云端。
    # 原位flash覆盖不重写full_label或checkpoints内的占位文件，连mtime也保持。
    for name in ('data/.gitkeep','data/no_label/.gitkeep','artifacts/.gitkeep'):
        path=PROJECT_ROOT/name
        if path.is_file():paths.append(path)
    if include_models:
        names=('analyzer/analyzer.onnx','analyzer/pitch.onnx','analyzer/analyzer_metadata.json','analyzer/pitch_metadata.json',
            'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt','pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/config.json',
            'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/NOTICE.txt',
            'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/NOTICE.zh-CN.txt',
            'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/STATEMENTS.txt',
            'rmvpe/model.pt','vr/config.yaml','vr/model.pt')
        paths.extend(PROJECT_ROOT/'checkpoints'/name for name in names)
    if include_auto_label_models:
        # 自动标注模型体积较大，必须由显式选项加入；不打包环境或其它旧权重。
        model_root=PROJECT_ROOT/'checkpoints/vocal2midi2'
        if not model_root.is_dir():raise FileNotFoundError('缺少本项目自动标注模型目录')
        paths.extend(path for path in model_root.rglob('*')
                     if path.is_file() and '__pycache__' not in path.parts)
    paths.append(PROJECT_ROOT/'artifacts/v3_gates/local_acceptance.json')
    # 不仅检查末级文件，还检查父目录链接；验收回执也必须经过同一边界。
    for path in paths:
        _member(PROJECT_ROOT, path.relative_to(PROJECT_ROOT).as_posix())
        if path.lstat().st_nlink != 1 or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('源码及冻结模型必须为独立普通文件，拒绝链接打包')
    manifest={path.relative_to(PROJECT_ROOT).as_posix():file_sha256(path) for path in sorted(set(paths))}
    with tarfile.open(package,'w:gz') as archive:
        for path in sorted(set(paths)):archive.add(path,arcname=path.relative_to(PROJECT_ROOT).as_posix(),recursive=False)
    atomic_json(output/(source_id[:16]+'.manifest.json'),{'schema_version':3,'source_identity':source_id,'files':manifest,
        'archive_sha256':file_sha256(package),'remote_root':REMOTE_ROOT,'includes_input_models':include_models,
        'includes_auto_label_models':include_auto_label_models})
    return package,manifest

def _run(client,command,*,timeout=60):
    # AutoDL非登录SSH没有初始化Miniconda PATH；用真实登录环境查找python3。
    # 外层只解开一次shlex引用，内部脚本/清单中的空格、中文和换行保持原样。
    stdin,stdout,stderr=client.exec_command('bash -lc '+shlex.quote(command),timeout=timeout)
    output=stdout.read().decode('utf-8',errors='replace')
    error=stderr.read().decode('utf-8',errors='replace')
    code=stdout.channel.recv_exit_status()
    if code:raise RuntimeError(f'云端命令失败({code})：{error[-1500:]}')
    return output

def upload_exclusive(sftp, package, reservation):
    """只向本次随机目标独占写入；失败不重试wb、不删除碰撞文件、不改已有链接。

    SSH准备阶段已经检查真实归档名及目录inode；SFTP再核对canonical root和
    每级lstat，关闭通过同名软链接/硬链接截断旧文件的入口。wx对应CREATE|EXCL，
    即使检查后出现同名文件也必须失败。整包SHA由随后远端验签阶段独立验证。
    """
    archive = reservation.get('archive') if isinstance(reservation, dict) else None
    if (not isinstance(archive, str) or UPLOAD_NAME.fullmatch(archive) is None
            or reservation.get('prepared') is not True or reservation.get('safe_root') != REMOTE_ROOT
            or reservation.get('nonce') != UPLOAD_NAME.fullmatch(archive).group('nonce')):
        raise ValueError('上传准备结果的nonce或安全根不符')
    remote = REMOTE_ROOT + '/' + archive
    parent = str(PurePosixPath(remote).parent)
    # normalize不能替代lstat：指向同一树的链接也禁止。固定根及父链必须都是真目录。
    if sftp.normalize(REMOTE_ROOT) != REMOTE_ROOT or sftp.normalize(parent) != parent:
        raise ValueError('SFTP安全根或上传目录发生链接重定向')
    current = PurePosixPath('/')
    for part in PurePosixPath(parent).parts[1:]:
        current = current / part
        if not stat.S_ISDIR(sftp.lstat(str(current)).st_mode):
            raise ValueError('SFTP上传目录链含链接或非目录')
    try:
        sftp.lstat(remote)
    except OSError as error:
        if error.errno != errno.ENOENT:
            raise
    else:
        raise FileExistsError('真实上传目标已存在，拒绝接触：' + archive)
    sent = 0
    with Path(package).open('rb') as source, sftp.open(remote, 'wx') as destination:
        while block := source.read(1024 * 1024):
            destination.write(block)
            sent += len(block)
        destination.flush()
    info = sftp.lstat(remote)
    if not stat.S_ISREG(info.st_mode) or info.st_size != sent:
        raise RuntimeError('SFTP上传结果不是预期普通文件或长度不符')
    return {'archive': archive, 'bytes': sent, 'exclusive': True}


def ensure_vr_assets(client, command, local_identity):
    """单独安全补齐缺失VR；已有任意模型不覆写，普通源码归档仍禁止携带checkpoints。"""
    from preprocessing.vr_separator import inspect_vr_checkpoint
    inspected=inspect_vr_checkpoint()
    expected={entry['path']:entry['sha256'] for entry in inspected['files'].values()}
    encoded=shlex.quote(json.dumps(expected))
    plan=json.loads(_run(client,command+' --vr-plan --expected '+encoded))
    published=[]
    for name in plan['missing']:
        relative='artifacts/sync/'+local_identity[:16]+'.'+uuid4().hex+'.tar.gz'
        reservation=json.loads(_run(client,command+' --prepare --upload '+shlex.quote(relative)))
        model=PROJECT_ROOT/name
        with client.open_sftp() as sftp:
            upload_exclusive(sftp,model,reservation)
        ticket=json.loads(_run(client,command+' --verify-upload --reservation '+shlex.quote(json.dumps(reservation))
            +' --sha256 '+shlex.quote(expected[name])+' --size '+str(model.stat().st_size)))
        encoded_ticket=shlex.quote(json.dumps(ticket))
        result=json.loads(_run(client,command+' --publish-vr --target-vr '+shlex.quote(name)
            +' --expected '+encoded+' --upload-ticket '+encoded_ticket))
        if result.get('sha256')!=expected[name] or result.get('path')!=name:
            raise RuntimeError('VR云端发布回执不符')
        cleanup=json.loads(_run(client,command+' --remove-upload --upload-ticket '+encoded_ticket))
        if cleanup.get('removed') is not True:raise RuntimeError('VR本次临时上传未清理')
        published.append(result)
    final=json.loads(_run(client,command+' --vr-plan --expected '+encoded))
    if final['missing'] or sorted(final['existing_verified'])!=sorted(expected):raise RuntimeError('VR未完整补齐或SHA变化')
    return {'expected':expected,'published':published,'verified':True,'existing_models_overwritten':False}


def synchronize(args):
    # require_training_gates同时绑定当前代码；未完成本地门禁时连SSH探测也不会发生。
    if args.include_models or args.include_auto_label_models:
        raise ValueError('flash原位同步必须保留云端checkpoints；模型打包仅可使用--package-only')
    package,manifest=package_sources(include_models=args.include_models,include_auto_label_models=args.include_auto_label_models)
    local_identity=source_identity()
    import paramiko
    client=paramiko.SSHClient();client.load_system_host_keys();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    # 用户给定的实例地址可选固定主机指纹；已登记主机密钥不一致仍由SSH拒绝。
    if args.host_fingerprint:
        class PinnedHostKey(paramiko.MissingHostKeyPolicy):
            def missing_host_key(self,client,hostname,key):
                import base64
                fingerprint='SHA256:'+base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
                if fingerprint!=args.host_fingerprint:raise RuntimeError('SSH主机指纹不匹配')
        client.set_missing_host_key_policy(PinnedHostKey())
    password=os.environ.get('CHAOSINGER_V3_SSH_PASSWORD')
    client.connect(args.host,port=args.port,username=args.user,password=password,
        timeout=12,banner_timeout=12,auth_timeout=12,look_for_keys=password is None)
    try:
        # 固定远端独立目录，不接受可替换为v2/根目录的参数。
        extraction=(PROJECT_ROOT/'scripts/cloud_unpack.py').read_text(encoding='utf-8')
        command='python3 -B -c '+shlex.quote(extraction)
        vr_assets=ensure_vr_assets(client,command,local_identity)
        protected_before=json.loads(_run(client,command+' --protected-identity'))
        # 每次同步使用新nonce；不复用源码包文件名，不覆盖任何既有远端上传文件。
        relative_archive='artifacts/sync/'+local_identity[:16]+'.'+uuid4().hex+'.tar.gz'
        reservation=json.loads(_run(client,command+' --prepare --upload '+shlex.quote(relative_archive)))
        if not isinstance(reservation,dict) or reservation.get('archive') != relative_archive:
            raise RuntimeError('上传准备结果不属于本次随机归档名')
        with client.open_sftp() as sftp:
            upload=upload_exclusive(sftp,package,reservation)
        digest=file_sha256(package)
        size=Path(package).stat().st_size
        ticket=json.loads(_run(client,command+' --verify-upload --reservation '+shlex.quote(json.dumps(reservation))
            +' --sha256 '+shlex.quote(digest)+' --size '+str(size)))
        if (ticket.get('verified') is not True or ticket.get('reservation') != reservation
                or ticket.get('sha256') != digest or ticket.get('bytes') != size):
            raise RuntimeError('云端整包验签票据不属于本次上传')
        encoded_ticket=shlex.quote(json.dumps(ticket))
        # 远端再次校验包身份与SHA；成员内容也逐文件验签后才替换源码。
        _run(client,command+' --archive '+shlex.quote(relative_archive)
             +' --upload-ticket '+encoded_ticket+' --expected '+shlex.quote(json.dumps(manifest,ensure_ascii=False)))
        check="import pathlib,json,hashlib; root=pathlib.Path("+repr(REMOTE_ROOT)+"); expected=json.loads("+repr(json.dumps(manifest))+"); bad=[p for p,h in expected.items() if hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]; assert not bad,bad; print(len(expected))"
        count=int(_run(client,'python3 -c '+shlex.quote(check)).strip())
        # 覆盖解包本身不会清远端旧文件；完整验签后才清理明确授权的flash废弃状态。
        # 清理仅限固定旧配置和内容可证明过期的白名单回执，保留384d证据、日志和baseline。
        cleanup=json.loads(_run(client,command
            +' --clean-obsolete-flash --expected '+shlex.quote(json.dumps(manifest,ensure_ascii=False))))
        protected_after=json.loads(_run(client,command+' --protected-identity'))
        if protected_after != protected_before:
            raise RuntimeError('受保护的云端资产集合或元数据改变，禁止签发同步成功回执')
        # 原位移除cloud.yaml后再由远端当前解释器独立计算，不能把本地身份复制进回执。
        identity_code=('import json; from training.runner import source_identity; '
            'from pathlib import Path; '
            'a=json.loads(Path("artifacts/v3_gates/local_acceptance.json").read_text(encoding="utf-8")); '
            'print(json.dumps({"source_identity":source_identity(),"acceptance_source_identity":a["source_identity"]}))')
        remote_identity=json.loads(_run(client,'cd '+shlex.quote(REMOTE_ROOT)
            +' && ./env/bin/python -B -c '+shlex.quote(identity_code)))
        if (not isinstance(remote_identity,dict)
                or set(remote_identity) != {'source_identity','acceptance_source_identity'}
                or source_identity() != local_identity
                or any(value != local_identity for value in remote_identity.values())):
            raise RuntimeError('云端当前源码、同步验收回执与本地source_identity不一致')
        # 只有源码、验收和保护资产全部通过后，才按原票据清本次包；失败路径保留现场。
        upload_cleanup=json.loads(_run(client,command+' --remove-upload --upload-ticket '+encoded_ticket))
        if upload_cleanup.get('removed') is not True or upload_cleanup.get('archive') != relative_archive:
            raise RuntimeError('本次上传包清理未得到匹配回执')
        result={'schema_version':3,'passed':True,'remote_root':REMOTE_ROOT,'files_verified':count,
            'source_identity':local_identity,'training_started':False,'obsolete_state_cleanup':cleanup,
            'upload':upload,'upload_cleanup':upload_cleanup,
            'protected_assets':protected_after,'protected_assets_unchanged':True,'vr_assets':vr_assets,
            'remote_identity':remote_identity}
        atomic_json(artifact_path('artifacts/cloud_sync/delivery.json'),result)
        return result
    finally:client.close()

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-only',action='store_true')
    parser.add_argument('--include-models',action='store_true')
    parser.add_argument('--include-auto-label-models',action='store_true',help='显式加入Vocal2Midi2冻结模型，体积较大')
    parser.add_argument('--host',default='connect.bjb2.seetacloud.com')
    parser.add_argument('--port',type=int)
    parser.add_argument('--user',default='root')
    parser.add_argument('--host-fingerprint')
    args=parser.parse_args(argv)
    if args.package_only:
        package,manifest=package_sources(include_models=args.include_models,include_auto_label_models=args.include_auto_label_models)
        result={'package':package.relative_to(PROJECT_ROOT).as_posix(),'files':len(manifest),'network_used':False}
    else:
        if not args.port:parser.error('云端同步必须显式提供当前SSH端口')
        result=synchronize(args)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':main()

