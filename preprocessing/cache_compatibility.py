"""冻结缓存的只读兼容记录。不可用于增量写入、重签历史清单或放宽任意源码检查。"""
import hashlib

from preprocessing.v3_contract import canonical_json


# 这对完整的 15 文件清单仅相差 dataset_registry、pipeline 和只读缓存校验代码。
# 两版共用相同的生成器。新规则放行以前无法建表的输入，不改变既有特征的计算或存储。
# 有新变更时须重新审查兼容性，不能按日期或 schema_version 批量放行。
_DEC10 = '3370caa3125bd0363642091cd1dc25d4cfcfffb9361dc77c40d0d4fdc479bd6d'
_DEC13 = 'ed62d53f4eb49afd561d502b651c8ac68a68460f98b6eebb780c7517a5919a90'
# Git 按 .gitattributes 统一 LF，发布 ZIP 则保留原始字节。分别锁定同来源的
# 两个版本，不把不同换行格式的任意混合视为相同源码。
_GIT_DEC10 = 'e91058f27b89b248efd5d08d43a1c7b87b75b9a1675136ebd925a9f2cc2603f5'
_GIT_DEC13 = 'e931c7c5b1d3b0a539786720200fc2058476d7b38f6a36761d1eff43af10e9c6'

# 两端均为包含粤语词典的同一版本，仅工作目录与注释改变。只允许按实际
# 生产者整表摘要读取，不能跨过此前的词表更新，写入器也不复用此白名单。
_WORKDIR_PAIRS = {
    ('dc8d4e4d0bfbeb48189e442935db15ed9e29c3707a3e2feaaf6aa3653cd7fa44',
     '654c9df13c1c76f43d9b7d9c65c1dc23b12e5b78b11bae7468859cab3d9d094e'),
    ('ba58fb95dc179b66a4f6dd5cb37561cc3343c51480d3324542178c6f0c1af7b2',
     '9c20843cc996ed3d5bd06d4d9336e0dc5f912f899de5a8fdc0e81812ff8078a5'),
}


# 这两对分别固定项目原始换行和 Git LF。只变动了 v3_cache 的只读索引校验，
# 不改生成端、模型、词表、特征计算或两份 data；绝不按版本号通配放行。
_SHARED_READER_PAIRS = {
    ('b95cb13d93e045ac496299b8a9a3ec9fb47d46905906b85aded07e3687f395cc',
     '4df5c4a7ca4223ef623d2dbe46fb9c804e7ece99a1696e5afe4ee370e5e829b5'),
    ('1139211c4397001532a610406eebcbf057098f6c0372a4fe1f9a6f5fc5c429b5',
     '13598402b864aaed32574515073c71d112113ebcf6c8e999e0608c39dd266a48'),
}


def is_dec10_reader_pair(saved, current):
    """同时锁定写入端和读取端的完整 SHA 映射，拒绝混搭任意历史文件。"""
    if not isinstance(saved, dict) or saved == current:
        return False
    pair = tuple(hashlib.sha256(canonical_json(files).encode('utf-8')).hexdigest()
                 for files in (saved, current))
    return pair in _SHARED_READER_PAIRS or pair in {(_DEC10, _DEC13), (_GIT_DEC10, _GIT_DEC13)} or pair in _WORKDIR_PAIRS
