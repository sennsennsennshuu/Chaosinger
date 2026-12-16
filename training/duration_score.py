"""从冻结索引绑定的乐谱构造 DUR 条件，不改写共享 features.data 或对齐结果。"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import csv
import hashlib
import io
from itertools import accumulate
from functools import lru_cache
import math

import numpy as np

from basics.config import project_path
from basics.phonemes import DEFAULT_DICTIONARIES
from preprocessing.adapters import parse_note_name


@lru_cache(maxsize=4096)
def _pitch(label):
    midi, _ = parse_note_name(label)
    if midi is not None and not 0. <= midi <= 127.:
        raise ValueError('DUR 谱面 MIDI 超出 [0,127]')
    return midi


def _cuts(short, long):
    """把较短序列的内边界配到较长序列的完整事件边界，保证单调且互不挤掉。

    无连音列的多音符字词需要以标注的字词边界选择音符，不能按下标硬配。
    只用于选择离散事件，不从音素时长构造输入秒数，也不修改 mel2ph。
    """
    axis = list(accumulate(long, initial=0.))
    out = [0]
    for i, point in enumerate(accumulate(short[:-1]), 1):
        lo, hi = out[-1] + 1, len(long) - (len(short) - i)
        pos = bisect_left(axis, point, lo, hi)
        if pos > lo and point - axis[pos - 1] <= axis[pos] - point:
            pos -= 1
        out.append(pos)
    return out + [len(long)]


def _score_groups(sizes, phones, notes, seconds, slur):
    """连音延续同一字，音高选该组首个有声起音；总长取谱面音符时长之和。"""
    bounds = [i for i, tied in enumerate(slur) if not tied]
    if len(bounds) == len(sizes) and bounds[0] == 0:
        cuts = bounds + [len(notes)]
    else:
        ends = list(accumulate(sizes, initial=0))
        word_times = [math.fsum(phones[a:b]) for a, b in zip(ends, ends[1:])]
        if len(notes) < len(sizes):
            # 同一音符跨多个字而无明确拆分时，仅提供可确认的音高与分组。
            # 未知时长用 0 标记，不把真实音素时长之和当成模型条件。
            cuts = _cuts(seconds, word_times)
            for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
                for _ in range(a, b):
                    yield seconds[j] if b == a + 1 else 0., _pitch(notes[j])
            return
        cuts = _cuts(word_times, seconds)
    for a, b in zip(cuts, cuts[1:]):
        pitches = (_pitch(notes[i]) for i in range(a, b) if seconds[i] > 0.)
        yield math.fsum(seconds[a:b]), next((p for p in pitches if p is not None), None)


@lru_cache(maxsize=1)
def _mandarin_syllables():
    """词典第二列才是音素串。大小写和 i0 等变体都参与精确匹配。"""
    raw = project_path(DEFAULT_DICTIONARIES['zh']).read_bytes()
    words = {tuple(line.split('\t')[1].split())
             for line in raw.decode('utf-8-sig').splitlines()
             if line.strip() and not line.lstrip().startswith('#')}
    finals = {w[-1] for w in words if w}
    # 拒绝同时可以作韵母的歧义符号，不按拼音字符串猜音节边界。
    pairs = {w for w in words if len(w) == 2 and w[0] not in finals}
    return pairs, finals, hashlib.sha256(raw).hexdigest()


def _syllable_sizes(tokens, sizes, groups):
    """从整句一致的普通话元音拍点分组恢复字界；无法确认时保留原标注。

    [SP x] [ing l] [ai] 对应 [SP] [x ing] [l ai]。保留原始拍点索引，
    开头仅有一个前置声母时，它占用的前导拍仍留在帧轴上；DUR 的起音
    与总长依据后面元音的拍点。若前导拍有音高，还须有其他跨组声韵对作证。
    """
    pairs, finals, _ = _mandarin_syllables()
    result = sizes.copy()
    offset = 0
    for i, size in enumerate(sizes):
        end = offset + size
        if size not in (1, 2):
            return sizes
        nucleus = tokens[offset] in finals or tokens[offset] in ('SP', 'AP')
        if not nucleus and not (i == 0 and size == 1
                                and (groups[0][1] is None or 2 in sizes[1:])):
            return sizes
        if size == 2 or not nucleus:
            if end == len(tokens) or (tokens[end-1], tokens[end]) not in pairs:
                return sizes
            result[i] -= 1
            result[i+1] += 1
        offset = end
    return result


def score_from_row(row, count, *, language=None):
    """先按原拍点分配音符，再按可核实的字界分配 DUR 条件。"""
    sizes = list(map(int, row['ph_num'].split()))
    phones = list(map(float, row['ph_dur'].split()))
    notes = row['note_seq'].split()
    seconds = list(map(float, row['note_dur'].split()))
    slur = list(map(int, row.get('note_slur', '').split())) or [0] * len(notes)
    if (not sizes or not notes or min(sizes) < 0 or sum(sizes) != len(phones)
            or len(row['ph_seq'].split()) != len(phones) or len(notes) != len(seconds)
            or len(slur) != len(notes) or any(x not in (0, 1) for x in slur)
            or not all(math.isfinite(x) and x >= 0. for x in phones + seconds)):
        raise ValueError('DUR 乐谱分组或事件长度非法')
    rows = []
    offset = 0
    groups = list(_score_groups(sizes, phones, notes, seconds, slur))
    if language == 'zh':
        sizes = _syllable_sizes(row['ph_seq'].split(), sizes, groups)
    for size, (duration, pitch) in zip(sizes, groups, strict=True):
        active = sum(t > 0. for t in phones[offset:offset + size])
        offset += size
        for pos in range(active):
            rows.append((pos == 0, pos == active - 1, duration, pitch or 0., pitch is None))
    # 音频末端之外的正时长事件不会进入缓存；不伪造被截断的组尾。
    if count <= 0 or count > len(rows):
        raise ValueError('DUR 音素数与缓存不一致')
    return np.asarray(rows[:count], dtype=np.float32)


def load_duration_scores(entries, dictionary_sha256=None):
    """逐文件一次验 SHA，再按来源行号、原名取谱。仅在构造数据集时运行。

    不按 basename 或目录猜测来源，也不在 worker 每步扫描 CSV。旧的纯内存
    fixture 没有 CSV 绑定时不生成虚构分组；正式来源缺行或摘要不符必须失败。
    """
    files = defaultdict(lambda: defaultdict(list))
    for item in entries:
        src = item.get('source_record') or {}
        if src.get('source_csv'):
            files[src['source_csv']][src['source_row']].append(item)
    scores = {}
    for name, rows in files.items():
        raw = project_path(name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
        for row in reader:
            for item in rows.pop(reader.line_num, ()):
                src = item['source_record']
                if src['csv_sha256'] != digest or row['name'].strip() != src['source_name']:
                    raise ValueError('DUR 乐谱与冻结来源不一致：' + item['uid'])
                language = src.get('language')
                if language == 'zh' and dictionary_sha256 is not None:
                    expected = dictionary_sha256.get(DEFAULT_DICTIONARIES['zh'])
                    if not expected:
                        # 自定义音系未绑定默认词典，不能套用它的声韵规则。
                        language = None
                    elif expected != _mandarin_syllables()[2]:
                        raise ValueError('DUR 普通话词典与冻结来源不一致')
                scores[item['uid']] = score_from_row(row, item['num_tokens'], language=language)
        if rows:
            raise ValueError('DUR 乐谱缺少冻结行：' + name)
    if files and len(scores) != len(entries):
        raise ValueError('不能混用有无字词谱面的样本')
    return scores
