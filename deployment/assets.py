"""公开资产命名与声码器许可内容；只处理元数据，不改变模型权重或声线编号。"""
from __future__ import annotations

import re


THIRD_PARTY_NAME = 'THIRD_PARTY.md'
_SAFE_STEM = re.compile(r'[A-Za-z0-9_-]+', flags=re.ASCII)
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL',
             *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}


def embedding_files(speakers: dict[str, int], overrides: list[str] | None = None) -> dict[str, str]:
    """显式指定 PUBLIC=文件名；单声线允许只写文件名，未指定项沿用公开名。

    文件名与推理身份分离，例如 normal 可对应 Myun_normal.emb。只接受
    同目录安全文件名，拒绝路径、重复配置及 Windows 大小写不敏感冲突。
    """
    if not isinstance(speakers, dict) or not speakers:
        raise ValueError('embedding 命名需要非空公开声线表')
    if overrides is not None and not isinstance(overrides, list):
        raise ValueError('embedding 文件名配置必须为列表')
    names = {name: name for name in speakers}
    assigned = set()
    for option in overrides or []:
        if not isinstance(option, str) or not option:
            raise ValueError('embedding 文件名不能为空')
        if '=' in option:
            public, stem = option.split('=', 1)
        elif len(speakers) == 1:
            public, stem = next(iter(speakers)), option
        else:
            raise ValueError('多声线必须用 PUBLIC=文件名 指明对应关系')
        if public not in speakers or public in assigned:
            raise ValueError('embedding 对应声线不存在或重复指定')
        names[public] = stem[:-4] if stem.endswith('.emb') else stem
        assigned.add(public)
    files = {}
    seen = set()
    for public, stem in names.items():
        if not _SAFE_STEM.fullmatch(stem) or stem.upper() in _RESERVED:
            raise ValueError('embedding 文件名必须是安全 ASCII 名称，不能为路径或保留名')
        filename = stem + '.emb'
        if filename.casefold() in seen:
            raise ValueError('embedding 文件名大小写不敏感冲突')
        seen.add(filename.casefold())
        files[public] = filename
    return files


def vocoder_attribution_bytes(notices: dict[str, bytes]) -> bytes:
    """原字节合并上游声明，不再附加项目自行编写的标题或说明段。"""
    allowed = ('NOTICE.txt', 'NOTICE.zh-CN.txt')
    if not notices or set(notices) - set(allowed) or any(not isinstance(x, bytes) for x in notices.values()):
        raise ValueError('声码器许可内容必须来自实际依赖的原始声明')
    # 固定语言顺序并保留每份原始载荷的全部字节，只在声明之间加入空行。
    return b'\n\n'.join(notices[name] for name in allowed if name in notices) + b'\n'


def vocoder_license_bytes(notices: dict[str, bytes]) -> bytes:
    """独立声码器仅附一个 LICENSE：原许可链接、原作者与完整致谢一并保留。"""
    header = ('PC-NSF-HiFiGAN\n'
              'Copyright / provider: OpenVPI Team\n'
              'License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International\n'
              'https://creativecommons.org/licenses/by-nc-sa/4.0/\n\n')
    # 完整上游署名并入本文件，不另生成 NOTICE 或 THIRD_PARTY 文件。
    return header.encode('utf-8') + vocoder_attribution_bytes(notices)
