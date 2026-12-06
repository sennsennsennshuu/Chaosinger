"""按实际 Git 忽略规则检查、复制和封装公开源码，不上传或删除本地资产。

发布范围同时受 .gitignore 和本模块的独立白名单约束。这样即使有人误用
git add -f，或把权重改名放进源码目录，检查也不会仅凭忽略规则宣告安全。
全部生成文件限定在项目自己的 .maintenance/ 中，不初始化项目根仓库。
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import zipfile


ROOT_FILES = frozenset(('.gitignore', '.gitattributes', 'LICENSE', 'README.md', 'requirements.txt'))
SOURCE_DIRS = frozenset(('basics', 'deployment', 'inference', 'modules', 'preprocessing',
                         'scripts', 'training', 'utils'))
CONFIG_FILES = frozenset(f'configs/{name}.yaml' for name in
                         ('base', 'variance', 'acoustic', 'dataset'))
DIRECTORY_MARKERS = frozenset(('artifacts/.gitkeep', 'checkpoints/.gitkeep', 'data/.gitkeep'))
EXTRA_FILES = DIRECTORY_MARKERS | frozenset(('scripts/setup_env.ps1', 'samples/example_score.json',
                         'samples/datasets_custom.yaml', 'docs/github_upload.md',
                         'docs/registration_independent_v2.md',
                         'test/__init__.py', 'test/test_github_release.py',
                         'test/test_checkpoint_retention.py',
                         'test/test_speaker_population_export.py',
                         'test/test_speaker_base_training.py',
                         'test/test_training_upgrade.py', 'test/test_indexed_training.py',
                         'test/test_native_system.py',
                         'test/test_registration_v2_fixtures.py',
                         'test/test_registration_v2_suite.py',
                         'test/test_registration_independent_v2.py',
                         'test/test_registration_v2_rejection.py',
                         'test/test_registration_v2_export.py'))
PRIVATE_PARTS = frozenset(('artifacts', 'checkpoints', 'data', 'env', 'runtime', 'output',
                           '__pycache__', '.tmp', '.cache', 'bundles', '.git'))
PRIVATE_SOURCE_FILES = frozenset(('training/singing_texture_adoption.py',))
SENSITIVE_PATTERNS = (
    ('private_key', re.compile(r'-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----')),
    ('api_token', re.compile(r'\bsk-[A-Za-z0-9_-]{24,}\b')),
    ('cloud_endpoint', re.compile(r'connect\.[A-Za-z0-9.-]*seetacloud\.com', re.I)),
    ('private_home', re.compile(r'(?:[A-Z]:[\\/]Users[\\/][^\\/\s]+|/root/(?:autodl-tmp))', re.I)),
    ('literal_credential', re.compile(
        r'''\b(?:api_key|access_token|password)\s*[:=]\s*["'][^\s"']{20,}["']''', re.I)),
)


def public_path(name: str) -> bool:
    """只接受规范项目相对路径；私密目录中的同名 .py 也不放行。"""
    path = PurePosixPath(name)
    if (not name or '\\' in name or path.is_absolute() or '..' in path.parts
            or path.as_posix() != name or name in PRIVATE_SOURCE_FILES):
        return False
    # 空目录只放行精确的根级占位路径，不能放开目录内任何模型或数据。
    if name in DIRECTORY_MARKERS:
        return True
    if any(part in PRIVATE_PARTS for part in path.parts):
        return False
    if name in ROOT_FILES or name in CONFIG_FILES or name in EXTRA_FILES:
        return True
    if len(path.parts) > 1 and path.parts[0] in SOURCE_DIRS and path.suffix == '.py':
        return True
    return (len(path.parts) == 2 and path.parts[0] == 'dictionaries'
            and path.suffix == '.txt')


def private_destination(root: Path, name: str) -> Path:
    """发布工具的写入范围只能是本项目 .maintenance 的真实子路径。"""
    path = Path(name)
    if path.is_absolute() or path.drive or '..' in path.parts or path.parts[:1] != ('.maintenance',):
        raise ValueError('生成路径必须位于项目相对的 .maintenance/ 内')
    resolved = (root / path).resolve()
    private_root = (root / '.maintenance').resolve()
    if resolved == private_root or not resolved.is_relative_to(private_root):
        raise ValueError('生成路径不能指向 .maintenance 根或离开该目录')
    if not private_root.is_relative_to(root.resolve()):
        raise ValueError('.maintenance 不得链接至项目外部')
    return resolved


def file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git_candidates(root: Path, metadata: Path) -> list[str]:
    """复用真实忽略规则；无根仓库时只在私有目录建立独立的审计索引。"""
    if (root / '.git').exists():
        command = ['git', '-c', 'core.excludesFile=']
    else:
        audit_index = metadata / 'ignore.git'
        audit_index.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', '--quiet', '--bare', str(audit_index)],
                       cwd=root, check=True, capture_output=True)
        command = ['git', '-c', 'core.excludesFile=', f'--git-dir={audit_index}', '--work-tree=.']
    result = subprocess.run(command + ['ls-files', '--cached', '--others', '--exclude-standard',
                                      '--deduplicate', '-z'], cwd=root, check=True, capture_output=True)
    return sorted(set(name for name in result.stdout.decode('utf-8').split('\0') if name))


def required_internal_imports(root: Path, name: str, tree: ast.AST) -> set[str]:
    """枚举内部静态导入，包含函数内部延迟导入和 from package import 子模块。"""
    result = set()
    internal_roots = SOURCE_DIRS | {'test'}
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = PurePosixPath(name).parent.parts
                keep = len(package) - node.level + 1
                if keep < 0:
                    result.add('invalid_relative_import')
                    continue
                module = '.'.join((*package[:keep], *(node.module or '').split('.'))).rstrip('.')
            else:
                module = node.module or ''
            modules.append(module)
            for alias in node.names:
                child = PurePosixPath(*module.split('.'), alias.name)
                # test_ 开头明确表示检查模块；即使解包副本已经漏文件也应识别。
                if ((root / child).with_suffix('.py').is_file()
                        or (module == 'test' and alias.name.startswith('test_'))):
                    modules.append(module + '.' + alias.name)
        for module in modules:
            if module.split('.')[0] in internal_roots:
                result.add(module)
    return result


def audit_files(root: Path, names: list[str]) -> dict:
    """检查所有候选内容；报告只写位置和规则名，不把凭据片段再复制进日志。"""
    if len(names) != len(set(names)):
        raise ValueError('公开清单包含重复路径')
    required = ROOT_FILES | CONFIG_FILES | EXTRA_FILES
    missing = sorted(required - set(names))
    if missing:
        raise ValueError(f'公开清单缺少必要入口：{missing}')
    files, failures = [], []
    exported = set(names)
    for name in names:
        if not public_path(name):
            failures.append({'path': name, 'rule': 'outside_public_allowlist'})
            continue
        source = root / name
        # Git 对链接的记录规则与普通文件不同；不复制链接或 Windows junction。
        ancestors = (source, *source.parents)
        if any(part.is_symlink() or (hasattr(part, 'is_junction') and part.is_junction())
               for part in ancestors if part != root and part.is_relative_to(root)):
            failures.append({'path': name, 'rule': 'linked_source'})
            continue
        if not source.is_file() or not source.resolve().is_relative_to(root.resolve()):
            failures.append({'path': name, 'rule': 'not_a_local_file'})
            continue
        size = source.stat().st_size
        # 占位文件必须为空，避免通过改名将资产或私人内容夹入空目录。
        if name in DIRECTORY_MARKERS and size != 0:
            failures.append({'path': name, 'rule': 'nonempty_directory_marker'})
            continue
        if size > 4 * 1024 * 1024:
            failures.append({'path': name, 'rule': 'unexpected_large_source'})
            continue
        try:
            text = source.read_text(encoding='utf-8')
            if '\x00' in text or '\ufffd' in text:
                raise ValueError('公开源码包含二进制字节或编码替换符')
            if source.suffix == '.py':
                tree = ast.parse(text, filename=name)
                for module in required_internal_imports(root, name, tree):
                    module_path = PurePosixPath(*module.split('.'))
                    options = {module_path.with_suffix('.py').as_posix(),
                               (module_path / '__init__.py').as_posix()}
                    if not options & exported:
                        failures.append({'path': name, 'rule': 'missing_public_import',
                                         'module': module})
        except (UnicodeError, ValueError, SyntaxError):
            failures.append({'path': name, 'rule': 'invalid_utf8_or_python'})
            continue
        for rule, pattern in SENSITIVE_PATTERNS:
            for match in pattern.finditer(text):
                failures.append({'path': name, 'rule': rule,
                                 'line': text.count('\n', 0, match.start()) + 1})
        files.append({'path': name, 'bytes': size, 'sha256': file_sha256(source)})
    if failures:
        raise ValueError(json.dumps({'publication_rejected': failures}, ensure_ascii=False))
    return {'files': files, 'file_count': len(files), 'total_bytes': sum(item['bytes'] for item in files)}


def copy_snapshot(root: Path, destination: Path, inventory: dict) -> None:
    """只复制通过检查的文件，并逐项复核来源与副本摘要，拒绝覆盖已有快照。"""
    destination.mkdir(parents=True, exist_ok=False)
    for item in inventory['files']:
        source, target = root / item['path'], destination / item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_sha256(source) != item['sha256'] or file_sha256(target) != item['sha256']:
            raise RuntimeError(f'复制期间源文件变化或副本校验失败：{item["path"]}')


def write_archive(source: Path, archive_path: Path, inventory: dict) -> dict:
    """ZIP 只包含已验收的相对路径；不把审计索引、回执或本机目录装入包。"""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for item in inventory['files']:
            target = source / item['path']
            if file_sha256(target) != item['sha256']:
                raise RuntimeError(f'封装前文件发生变化：{item["path"]}')
            archive.write(target, arcname=item['path'])
    with zipfile.ZipFile(archive_path) as archive:
        if sorted(archive.namelist()) != sorted(item['path'] for item in inventory['files']):
            raise RuntimeError('ZIP 公开文件集合不一致')
        for item in inventory['files']:
            if hashlib.sha256(archive.read(item['path'])).hexdigest() != item['sha256']:
                raise RuntimeError(f'ZIP 内容摘要不一致：{item["path"]}')
    return {'bytes': archive_path.stat().st_size, 'sha256': file_sha256(archive_path)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='核验 GitHub 源码候选，可选复制与打包；不上传、不删资产')
    parser.add_argument('--out', help='可选：项目 .maintenance/ 下的新源码快照目录')
    parser.add_argument('--archive', help='可选：项目 .maintenance/ 下的新 ZIP 文件，需要 --out')
    parser.add_argument('--report', default='.maintenance/github_prepare/report.json')
    args = parser.parse_args(argv)
    root = Path.cwd().resolve()
    if not (root / 'basics/config.py').is_file() or not (root / '.gitignore').is_file():
        parser.error('请在项目根目录运行 python -m scripts.prepare_github')
    if args.archive and not args.out:
        parser.error('--archive 必须同时指定 --out')
    report_path = private_destination(root, args.report)
    destination = private_destination(root, args.out) if args.out else None
    archive_path = private_destination(root, args.archive) if args.archive else None
    if destination is not None and (report_path.is_relative_to(destination)
            or (archive_path is not None and archive_path.is_relative_to(destination))):
        raise ValueError('回执和ZIP必须位于源码快照之外，防止非公开文件混入快照')
    if archive_path is not None and archive_path == report_path:
        raise ValueError('回执与ZIP不能使用同一路径')
    if ((destination is not None and destination.exists())
            or (archive_path is not None and archive_path.exists())):
        raise FileExistsError('源码快照或ZIP已存在；请使用新的相对路径，不自动覆盖')
    names = git_candidates(root, report_path.parent)
    inventory = audit_files(root, names)
    report = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'passed', 'scope': 'source_only_no_model_assets', **inventory,
              'snapshot': args.out, 'archive': args.archive,
              'external_local_wheels': [line.strip() for line in
                  (root / 'requirements.txt').read_text(encoding='utf-8').splitlines()
                  if line.startswith('./runtime/')],
              'pushed_to_remote': False}
    if destination is not None:
        copy_snapshot(root, destination, inventory)
    if archive_path is not None:
        report['archive_integrity'] = write_archive(destination, archive_path, inventory)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'files'},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
