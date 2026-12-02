"""三条实际执行入口共用的终端进度；显示不参与训练状态或随机计算。

交互终端使用 tqdm 原地刷新；重定向时输出节流后的普通文本，避免日志中
充满回车转义。进度只由已完成的真实工作推进，不使用计时线程模拟百分比。
所有显示写 stderr，给 CLI 的 stdout JSON 留出独立机器可读通道。
"""
from __future__ import annotations

import math
import sys
import time
from typing import Any, TextIO

from tqdm import tqdm


def write_message(message: str, *, stream: TextIO | None = None) -> None:
    """与活动 tqdm 进度条协调的整行输出；不破坏 stdout 的 JSON。

    不吞写入错误，磁盘/管道断开仍应由入口的既有错误路径报告。
    """
    tqdm.write(str(message), file=stream or sys.stderr)


class Progress:
    """有界工作计数或未知总量阶段，支持中断与失败的明确终态。

    initial 是已完成的历史数量。运行速率只使用本次新增工作，恢复训练时
    不会把历史步数除以本次几秒钟而显示虚高吞吐。总数未知时不提供百分比。
    """

    def __init__(self, total: int | None, desc: str, unit: str = '条', initial: int = 0,
                 position: int = 0, stream: TextIO | None = None, enabled: bool = True):
        if total is not None and (type(total) is not int or total < 0):
            raise ValueError('进度总数必须是非负整数或 None')
        if type(initial) is not int or initial < 0 or (total is not None and initial > total):
            raise ValueError('初始进度必须是位于总量内的非负整数')
        self.total, self.n, self.initial = total, initial, initial
        self.desc, self.unit = str(desc), str(unit)
        self.stream = stream if stream is not None else sys.stderr
        self.enabled, self.closed = bool(enabled), False
        self.started = self.updated = time.monotonic()
        self.postfix: dict[str, Any] = {}
        self.terminal = bool(getattr(self.stream, 'isatty', lambda: False)())
        self.bar = tqdm(total=total, initial=initial, desc=self.desc, unit=self.unit,
                        position=position, file=self.stream, dynamic_ncols=True,
                        mininterval=.2, leave=True, disable=not (self.enabled and self.terminal))
        self._line(force=True)

    def _line(self, *, force=False, status: str | None = None) -> None:
        if not self.enabled or self.terminal:
            return
        now = time.monotonic()
        if not force and now - self.updated < 5.:
            return
        count = str(self.n) if self.total is None else f'{self.n}/{self.total}'
        percentage = f' ({100 * self.n / self.total:.1f}%)' if self.total else ''
        elapsed = max(0., now - self.started)
        processed = self.n - self.initial
        rate = processed / elapsed if elapsed > 0 else 0.
        suffix = f' | {rate:.2f}{self.unit}/s' if processed else ''
        if self.total is not None and processed and rate > 0 and self.n < self.total:
            remaining = (self.total - self.n) / rate
            if math.isfinite(remaining):
                suffix += f' | ETA {remaining:.0f}s'
        fields = ', '.join(f'{key}={value}' for key, value in self.postfix.items())
        if fields:
            suffix += ' | ' + fields
        self.stream.write(f'[{self.desc}] {count}{self.unit}{percentage} | {elapsed:.1f}s{suffix}'
                          + (f' | {status}' if status else '') + '\n')
        self.stream.flush()
        self.updated = now

    def advance(self, amount: int = 1, **postfix: Any) -> None:
        """只在对应工作成功完成后推进；拒绝超计数和关闭后的更新。"""
        if self.closed:
            raise RuntimeError('进度已经关闭')
        if type(amount) is not int or amount < 0 or (self.total is not None and self.n + amount > self.total):
            raise ValueError('进度增量必须是总量内的非负整数')
        self.n += amount
        if postfix:
            self.set_postfix(**postfix)
        self.bar.update(amount)
        self._line()

    def set_postfix(self, **values: Any) -> None:
        self.postfix.update(values)
        self.bar.set_postfix(self.postfix, refresh=False)
        # 累积梯度期间也允许刷新 micro/loss；update(0) 不增加优化器计数。
        self.bar.update(0)
        self._line()

    def set_description(self, text: str) -> None:
        self.desc = str(text)
        # 阶段名必须在耗时工作开始前可见，不等下次条目完成才刷新。
        self.bar.set_description_str(self.desc, refresh=True)
        self._line(force=True)

    def close(self, status: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        if status is None:
            status = '阶段结束' if self.total is None else '完成' if self.n == self.total else '未完成'
        self.bar.set_description_str(f'{self.desc} [{status}]', refresh=False)
        self.bar.close()
        self._line(force=True, status=status)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        status = '已中断' if kind and issubclass(kind, KeyboardInterrupt) else '失败' if kind else None
        self.close(status)
        return False
