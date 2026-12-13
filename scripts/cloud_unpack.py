"""云端独立v3目录的归档验真与落盘；也用于本机路径安全回归。

只接收逐文件清单中声明的普通文件。先校验整包成员、现有目录和所有内容摘要，
再开始逐文件原子替换，避免损坏归档半途改写源码；拒绝现有链接目录逃逸。
本模块只依赖Python标准库，独立云端环境尚未安装Torch时也可运行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
from uuid import uuid4


# 上传器和独立解包入口共用此用户确认的固定根，禁止调用参数切到旧项目。
REMOTE_ROOT = '/root/autodl-tmp/Chaosinger-v3-flash'
PROTECTED_PATHS = ('data/full_label', 'checkpoints', 'env')
UPLOAD_NAME = re.compile(r'artifacts/sync/(?P<source>[0-9a-f]{16})\.(?P<nonce>[0-9a-f]{32})\.tar\.gz')
# 只列真实旧版门禁的固定路径；不含384d专用回执、任何日志、baseline或图包内manifest。
LEGACY_FLASH_RECEIPTS = (
    'artifacts/v3_gates/model_768_cuda_gate.json',
    'artifacts/v3_gates/coupled_768_cuda.json',
    'artifacts/v3_gates/model_parameter_counts.json',
    'artifacts/v3_gates/onnx_production.json',
    'artifacts/v3_gates/source_replay_variance.json',
    'artifacts/v3_gates/source_replay_acoustic.json',
    'artifacts/v3_gates/source_replay_vocoder.json',
    'artifacts/v3_gates/unit_summary.json',
)
FLASH_PARAMETER_COUNTS = {124830029, 129226648, 124704845, 129101464}
LEGACY_PARAMETER_COUNTS = {588776525, 605877784}



def _member(root: Path, name: str) -> Path:
    """校验规范成员及其每一级真实父目录，禁止链接、盘符或上级路径。"""
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name
            or PurePosixPath(name).is_absolute()
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('归档成员必须是规范的项目相对路径')
    candidate = root.joinpath(*PurePosixPath(name).parts)
    current = candidate
    while True:
        if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
            raise ValueError('拒绝经现有链接目录写入云端文件')
        if current == current.parent:
            break
        current = current.parent
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError('归档目标不能越过独立v3目录')
    return candidate


def verified_extract(archive_path, root, expected: dict[str, str]) -> int:
    """验证所有成员后提交；失败时不颁发同步成功回执，也不开始训练。"""
    root = Path(root).absolute()
    if not isinstance(expected, dict) or not expected:
        raise ValueError('缺少非空SHA256文件清单')
    targets = {}
    for name, digest in expected.items():
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('文件摘要必须是规范SHA256')
        if any(name.casefold() == protected.casefold() or name.casefold().startswith(protected.casefold() + '/')
               for protected in PROTECTED_PATHS):
            raise ValueError('原位覆盖禁止写入受保护资产：' + name)
        target = _member(root, name)
        if any(str(previous).casefold() == str(target).casefold() for previous in targets.values()):
            raise ValueError('归档成员存在大小写冲突')
        targets[name] = target
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        names = [item.name for item in members]
        if len(set(names)) != len(names) or set(names) != set(expected):
            raise ValueError('归档成员与清单不一致或包含重复文件')
        # 两遍读包：第一遍把所有失败条件挡在正式文件替换之前。
        for item in members:
            if not item.isfile():
                raise ValueError('归档只能包含普通文件，拒绝链接、设备和目录项')
            existing = _member(root, item.name)
            if os.path.lexists(existing):
                _single_regular_file(existing)
            with archive.extractfile(item) as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != expected[item.name]:
                    raise ValueError('归档内容SHA256不一致：' + item.name)
        for item in members:
            target = _member(root, item.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            # mkdir后再次检查；不允许已有文件链接被临时替换路径追随。
            _member(root, item.name)
            if os.path.lexists(target):
                _single_regular_file(target)
            temporary = target.with_name('.' + target.name + '.' + uuid4().hex + '.tmp')
            created = False
            try:
                with archive.extractfile(item) as source, temporary.open('xb') as output:
                    created = True
                    while block := source.read(1024 * 1024):
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, target)
            finally:
                # 独占创建若碰撞，不拥有该文件，绝不能借finally删除其它会话的文件。
                if created:
                    temporary.unlink(missing_ok=True)
    return len(members)


def _directory_identity(path):
    """设备号和inode识别真实目录；mtime会受本次正常创建文件影响，不能用于目录身份。"""
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('上传目录必须为真实普通目录')
    return {'device': info.st_dev, 'inode': info.st_ino}


def _upload_target(root, archive):
    """上传文件只能位于固定sync目录，且必须同时携带源码前缀和128位随机nonce。"""
    if not isinstance(archive, str) or UPLOAD_NAME.fullmatch(archive) is None:
        raise ValueError('上传归档必须是artifacts/sync下带随机nonce的规范tar.gz文件名')
    return _member(root, archive)


def prepare_destination(root, archive):
    """在任何SFTP写入之前检查真实上传文件名；已有文件、软链接和硬链接一律拒绝。"""
    root = Path(root).absolute()
    target = _upload_target(root, archive)
    target.parent.mkdir(parents=True, exist_ok=True)
    target = _upload_target(root, archive)
    # lexists含断链；不能用exists漏过指向尚不存在目标的软链接。
    if os.path.lexists(target):
        raise FileExistsError('上传目标已存在，禁止替换或截断：' + archive)
    return {'prepared': True, 'safe_root': root.resolve().as_posix(), 'archive': archive,
            'nonce': UPLOAD_NAME.fullmatch(archive).group('nonce'),
            'root_identity': _directory_identity(root), 'parent_identity': _directory_identity(target.parent)}


def _reserved_upload(root, reservation):
    """重新验证同一次准备结果；不得把上传校验/删除入口用于任意项目文件。"""
    root = Path(root).absolute()
    if not isinstance(reservation, dict) or reservation.get('prepared') is not True:
        raise ValueError('缺少本次上传准备身份')
    archive = reservation.get('archive')
    target = _upload_target(root, archive)
    if (reservation.get('safe_root') != root.resolve().as_posix()
            or reservation.get('nonce') != UPLOAD_NAME.fullmatch(archive).group('nonce')
            or reservation.get('root_identity') != _directory_identity(root)
            or reservation.get('parent_identity') != _directory_identity(target.parent)):
        raise ValueError('上传nonce或安全根目录身份改变')
    return target


def _single_regular_file(path):
    """拒绝软链接、设备、目录和多硬链接；后续读取与删除只能作用于独立普通文件。"""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('只接受单链接的普通文件，拒绝软链接或硬链接别名')
    return info


def _file_identity(info):
    return {'device': info.st_dev, 'inode': info.st_ino, 'bytes': info.st_size,
            'mtime_ns': info.st_mtime_ns}


def verify_uploaded_archive(root, reservation, digest, size):
    """先校验整包SHA和独立文件身份，成功后才允许把本次包交给解包器。"""
    if (not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None
            or type(size) is not int or size < 1):
        raise ValueError('上传包必须有有效SHA256和正整数字节数')
    path = _reserved_upload(root, reservation)
    before = _single_regular_file(path)
    # Linux云端O_NOFOLLOW防止读取最终软链接；独占SFTP创建是写入侧的必要门槛。
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if _file_identity(opened) != _file_identity(before) or opened.st_nlink != 1:
            raise ValueError('上传文件在打开时被替换或新增硬链接')
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = _single_regular_file(_reserved_upload(root, reservation))
    if (_file_identity(after) != _file_identity(before) or after.st_size != size or actual != digest):
        raise ValueError('上传归档SHA256、大小或文件身份不一致')
    return {'verified': True, 'reservation': reservation, 'sha256': digest,
            'bytes': size, 'file_identity': _file_identity(after)}


def validate_upload_ticket(root, ticket):
    """解包及验收后清理均重新验签，旧票据不能删除重名替换文件。"""
    if not isinstance(ticket, dict) or ticket.get('verified') is not True:
        raise ValueError('缺少本次上传包的完整验签票据')
    actual = verify_uploaded_archive(root, ticket.get('reservation'), ticket.get('sha256'), ticket.get('bytes'))
    if actual != ticket:
        raise ValueError('上传包与本次验签票据的文件身份不一致')
    return _reserved_upload(root, ticket['reservation'])


def remove_uploaded_archive(root, ticket):
    """只删除已验收的本次随机上传包；失败路径不盲删，不删除目录或其它会话文件。"""
    path = validate_upload_ticket(root, ticket)
    try:
        path.unlink()
    except OSError as error:
        raise RuntimeError('本次上传包清理失败，保留现场且不重试：' + ticket['reservation']['archive']) from error
    return {'removed': True, 'archive': ticket['reservation']['archive'],
            'sha256': ticket['sha256'], 'bytes': ticket['bytes']}


def _obsolete_receipt_reason(document, current_identity):
    """内容证明旧版才清理；当前384d或当前source_identity优先保留，歧义也保留。"""
    if not isinstance(document, dict):
        return None
    widths, counts, pending = set(), set(), [document]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if key in ('width', 'hidden_size') and type(value) is int:
                    widths.add(value)
                if type(value) is int:
                    counts.add(value)
                elif isinstance(value, (dict, list)):
                    pending.append(value)
        elif isinstance(item, list):
            pending.extend(value for value in item if isinstance(value, (dict, list)))
    identity = document.get('source_identity')
    if 384 in widths or counts & FLASH_PARAMETER_COUNTS or identity == current_identity:
        return None
    if 768 in widths or counts & LEGACY_PARAMETER_COUNTS:
        return 'legacy_768d_content'
    if isinstance(identity, str) and re.fullmatch('[0-9a-f]{64}', identity) and identity != current_identity:
        return 'previous_source_identity'
    return None


def remove_obsolete_flash_state(root, expected):
    """完整同步验签后，只清固定旧配置与白名单中内容可证明过期的JSON回执。

    从不遍历门禁目录，不删除日志、baseline、384d专用回执或任何图包manifest。
    所有待删项先形成内容快照；执行前再次检查独立文件身份，避免覆盖其它worker新结果。
    """
    root = Path(root).absolute()
    configs = {'configs/' + name for name in ('base.yaml', 'variance.yaml', 'acoustic.yaml', 'dataset.yaml')}
    acceptance = 'artifacts/v3_gates/local_acceptance.json'
    if not isinstance(expected, dict) or not configs <= expected.keys() or acceptance not in expected:
        raise ValueError('flash清理必须先提供四份配置与新验收回执的完整同步清单')
    for name, digest in expected.items():
        target = _member(root, name)
        _single_regular_file(target)
        with target.open('rb') as stream:
            actual_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual_digest != digest:
            raise ValueError('新同步文件未完整验签，禁止清理旧状态：' + name)
    try:
        current = json.loads(_member(root, acceptance).read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as error:
        raise ValueError('新验收回执缺少有效内容身份') from error
    identity = current.get('source_identity') if isinstance(current, dict) else None
    if (not isinstance(identity, str) or re.fullmatch('[0-9a-f]{64}', identity) is None
            or current.get('schema_version') != 3 or current.get('passed') is not True):
        raise ValueError('新验收回执必须通过schema3并绑定当前source_identity')
    # 未授权的额外配置必须在任何删除之前报错，不能删完证据再发现配置不合法。
    allowed = {PurePosixPath(name).name for name in configs}
    actual = {path.name for path in (root / 'configs').glob('*.yaml')}
    if actual - {'cloud.yaml'} != allowed or 'configs/cloud.yaml' in expected:
        raise ValueError('云端configs存在非正式YAML或清单冲突，未删除任何状态：' + str(sorted(actual)))
    obsolete, retained = [], []
    for name in ('configs/cloud.yaml', *LEGACY_FLASH_RECEIPTS):
        if name in expected:
            continue
        path = _member(root, name)
        if not os.path.lexists(path):
            continue
        info = _single_regular_file(path)
        data = path.read_bytes()
        reason = 'obsolete_cloud_config' if name == 'configs/cloud.yaml' else None
        if reason is None:
            try:
                reason = _obsolete_receipt_reason(json.loads(data.decode('utf-8')), identity)
            except (ValueError, UnicodeError):
                reason = None
        if reason is None:
            retained.append(name)
            continue
        obsolete.append((name, _file_identity(info), hashlib.sha256(data).hexdigest(), reason))
    removed = []
    for name, original, digest, reason in obsolete:
        path = _member(root, name)
        if (_file_identity(_single_regular_file(path)) != original
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError('待清理旧状态已改变，拒绝删除新文件：' + name)
        path.unlink()
        removed.append({'path': name, 'bytes': original['bytes'], 'sha256': digest, 'reason': reason})
    return {'removed': removed, 'retained': retained, 'bytes': sum(item['bytes'] for item in removed),
            'protected_paths': list(PROTECTED_PATHS)}


def protected_asset_identity(root):
    """只读记录受保护资产元数据；不跟随env内解释器软链接，不回读数十GB音频。

    这是同步前后的文件集合/大小/mtime/链接身份对账，不伪称资产内容全量SHA复验。
    源码清单另逐文件核验内容SHA。返回值不含开发机或云端绝对路径。
    """
    root = Path(root).absolute()
    result = {}
    for relative in PROTECTED_PATHS:
        base = _member(root, relative)
        if not base.is_dir():
            raise FileNotFoundError('受保护的云端资产根缺失：' + relative)
        entries, total = [], 0
        for current, directories, filenames in os.walk(base, followlinks=False):
            for name in sorted(directories + filenames):
                path = Path(current)/name
                info = path.lstat()
                linked = path.is_symlink()
                if path.is_file() and not linked:
                    total += info.st_size
                entries.append([path.relative_to(base).as_posix(), info.st_mode,
                                info.st_size, info.st_mtime_ns,
                                os.readlink(path) if linked else None])
        encoded = json.dumps(sorted(entries), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        result[relative] = {'entries': len(entries), 'bytes': total,
                            'metadata_sha256': hashlib.sha256(encoded).hexdigest()}
    return result


VR_FILES = frozenset(('checkpoints/vr/config.yaml','checkpoints/vr/model.pt'))


def vr_upload_plan(root, expected):
    """只核验白名单两文件；已有文件不匹配立即失败，绝不重写checkpoints其它内容。"""
    root=Path(root).absolute()
    if not isinstance(expected,dict) or set(expected)!=VR_FILES:
        raise ValueError('VR补齐只接受config.yaml与model.pt两份固定清单')
    missing=[];existing=[]
    for name,digest in expected.items():
        if not isinstance(digest,str) or re.fullmatch('[0-9a-f]{64}',digest) is None:
            raise ValueError('VR文件SHA格式无效')
        path=_member(root,name)
        if not os.path.lexists(path):missing.append(name);continue
        _single_regular_file(path)
        with path.open('rb') as handle:actual=hashlib.file_digest(handle,'sha256').hexdigest()
        if actual!=digest:raise ValueError('云端已有VR与本地不一致，拒绝覆盖：'+name)
        existing.append(name)
    return {'missing':sorted(missing),'existing_verified':sorted(existing)}


def publish_missing_vr(root, ticket, name, expected):
    """整包票据先验签，再用同文件系统link的EXCL语义原子发布缺失权重。

    创建只属于本次的临时文件，逐字节复制/验SHA/fsync后link；若检查后有其它
    进程创建同名目标，link必须失败而不是覆盖。已有不一致文件保留给人工处理。
    """
    import shutil
    root=Path(root).absolute();plan=vr_upload_plan(root,expected)
    if name not in VR_FILES:raise ValueError('只能补齐VR两文件')
    source=validate_upload_ticket(root,ticket)
    if ticket['sha256']!=expected[name]:raise ValueError('上传票据与VR目标SHA不同')
    if name not in plan['missing']:return {'path':name,'uploaded':False,'sha256':expected[name]}
    target=_member(root,name);target.parent.mkdir(parents=True,exist_ok=True);_member(root,name)
    temporary=target.with_name('.vr-'+uuid4().hex+'.tmp')
    # 独占创建失败时不拥有该路径；禁止清理其它会话已存在的暂存文件。
    created=False
    try:
        with source.open('rb') as input_file,temporary.open('xb') as output:
            created=True
            shutil.copyfileobj(input_file,output,1024*1024);output.flush();os.fsync(output.fileno())
        with temporary.open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=expected[name]:raise ValueError('VR暂存SHA不一致')
        os.link(temporary,target)  # Linux原位补齐必须EXCL，不使用会覆盖目标的replace/rename。
    finally:
        if created:temporary.unlink(missing_ok=True)
    _single_regular_file(target)
    with target.open('rb') as handle:
        if hashlib.file_digest(handle,'sha256').hexdigest()!=expected[name]:raise ValueError('VR发布后SHA不一致')
    return {'path':name,'uploaded':True,'sha256':expected[name]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vr-plan',action='store_true')
    parser.add_argument('--publish-vr',action='store_true')
    parser.add_argument('--target-vr')
    parser.add_argument('--prepare', action='store_true', help='上传前检查真实随机归档名及安全根')
    parser.add_argument('--verify-upload', action='store_true', help='整包SHA256通过后签发本次上传票据')
    parser.add_argument('--remove-upload', action='store_true', help='验收后只清理票据绑定的本次上传包')
    parser.add_argument('--clean-obsolete-flash', action='store_true', help='新源码验签后按白名单和内容身份清理旧状态')
    parser.add_argument('--protected-identity', action='store_true', help='只读记录受保护云端资产元数据')
    parser.add_argument('--upload', help='本次带nonce的归档项目相对路径')
    parser.add_argument('--reservation', help='准备阶段返回的安全根和nonce身份JSON')
    parser.add_argument('--upload-ticket', help='整包验签返回的本次上传票据JSON')
    parser.add_argument('--sha256')
    parser.add_argument('--size', type=int)
    parser.add_argument('--archive')
    parser.add_argument('--expected', help='调用端已验证的SHA清单JSON')
    args = parser.parse_args(argv)
    modes = (args.prepare, args.verify_upload, args.remove_upload, args.clean_obsolete_flash,
             args.protected_identity, args.archive is not None, args.vr_plan, args.publish_vr)
    if sum(modes) != 1:
        parser.error('必须且只能选择一个云端操作')
    if args.vr_plan:
        print(json.dumps(vr_upload_plan(REMOTE_ROOT,json.loads(args.expected))))
        return
    if args.publish_vr:
        print(json.dumps(publish_missing_vr(REMOTE_ROOT,json.loads(args.upload_ticket),args.target_vr,json.loads(args.expected))))
        return
    if args.protected_identity:
        if any((args.upload, args.reservation, args.upload_ticket, args.sha256, args.size, args.expected)):
            parser.error('只读资产快照不能混用写入参数')
        print(json.dumps(protected_asset_identity(REMOTE_ROOT)))
    elif args.prepare:
        if not args.upload or any((args.reservation, args.upload_ticket, args.expected, args.sha256, args.size)):
            parser.error('prepare只接受本次真实--upload文件名')
        print(json.dumps(prepare_destination(REMOTE_ROOT, args.upload)))
    elif args.verify_upload:
        if not args.reservation or not args.sha256 or args.size is None or any((args.upload, args.upload_ticket, args.expected)):
            parser.error('验签需要reservation、sha256、size')
        print(json.dumps(verify_uploaded_archive(REMOTE_ROOT, json.loads(args.reservation), args.sha256, args.size)))
    elif args.remove_upload:
        if not args.upload_ticket or any((args.upload, args.reservation, args.expected, args.sha256, args.size)):
            parser.error('清理本次包只接受完整upload-ticket')
        print(json.dumps(remove_uploaded_archive(REMOTE_ROOT, json.loads(args.upload_ticket))))
    elif args.clean_obsolete_flash:
        if not args.expected or any((args.upload, args.reservation, args.upload_ticket, args.sha256, args.size)):
            parser.error('旧状态清理只接受完整expected清单')
        print(json.dumps(remove_obsolete_flash_state(REMOTE_ROOT, json.loads(args.expected))))
    else:
        if not args.expected or not args.upload_ticket or any((args.upload, args.reservation, args.sha256, args.size)):
            parser.error('解包需要archive、expected和本次验签upload-ticket')
        ticket = json.loads(args.upload_ticket)
        path = validate_upload_ticket(REMOTE_ROOT, ticket)
        if args.archive != ticket['reservation']['archive']:
            parser.error('archive不属于本次已验签上传')
        print(verified_extract(path, REMOTE_ROOT, json.loads(args.expected)))


if __name__ == '__main__':
    main()
