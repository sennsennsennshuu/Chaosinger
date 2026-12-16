"""在 TensorBoard 的读取层合并同任务的阶段，保留原事件、步数和各自的恢复语义。"""
from __future__ import annotations

import re

from tensorboard.backend.event_processing import data_provider


_RUN = re.compile(r'(variance|acoustic)[\\/](pretrain|finetune)[\\/]tensorboard')
_NAMES = {'variance': 'VAR', 'acoustic': 'ACO'}
_PREFIX = 'finetune/'


def _display(run):
    """只识别从项目 checkpoints 根目录读取的标准布局，其它实验保留原名。"""
    match = _RUN.fullmatch(run)
    if not match:
        return run, ''
    task, stage = match.groups()
    return _NAMES[task], _PREFIX if stage == 'finetune' else ''


class TaskRuns:
    """对官方数据提供器所用的查询做双向映射，图片和音频的 blob 也按同一规则读取。

    底层各阶段保留独立的累加器，因此精调从零开始或重启时，不会清除预训练点。
    每次查询从当前目录重新取映射，支持先开面板、再启动第二个模型。
    """
    def __init__(self, source):
        self.source = source

    def _routes(self):
        routes = {}
        for original in self.source.Runs():
            key = _display(original)
            if key in routes:
                raise ValueError(f'TensorBoard 目录存在重名 run：{original} 与 {routes[key]}')
            routes[key] = original
        return routes

    def Runs(self):
        # 官方 MultiplexerDataProvider 只枚举 run 名，标签由 AllSummaryMetadata 提供。
        return dict.fromkeys(name for name, _ in self._routes())

    def FirstEventTimestamp(self, run):
        return min(self.source.FirstEventTimestamp(original)
                   for (label, _), original in self._routes().items() if label == run)

    @staticmethod
    def _visible(run, metadata):
        # 旧版可能把原唱也写到 VAR。既过滤列表，也过滤单标签与媒体直接读取。
        return run != 'VAR' or metadata.plugin_data.plugin_name != 'audio'

    def AllSummaryMetadata(self):
        result = {}
        for original, tags in self.source.AllSummaryMetadata().items():
            run, prefix = _display(original)
            for tag, metadata in tags.items():
                if self._visible(run, metadata):
                    result.setdefault(run, {})[prefix + tag] = metadata
        return result

    def ActivePlugins(self):
        return frozenset(meta.plugin_data.plugin_name
                         for tags in self.AllSummaryMetadata().values() for meta in tags.values())

    def _resolve(self, run, tag):
        routes = self._routes()
        prefix = _PREFIX if tag.startswith(_PREFIX) and (run, _PREFIX) in routes else ''
        original = routes[run, prefix]
        raw_tag = tag[len(prefix):]
        meta = self.source.SummaryMetadata(original, raw_tag)
        if not self._visible(run, meta):
            raise KeyError((run, tag))
        return original, raw_tag, meta

    def SummaryMetadata(self, run, tag):
        return self._resolve(run, tag)[2]

    def Tensors(self, run, tag):
        original, raw_tag, _ = self._resolve(run, tag)
        return self.source.Tensors(original, raw_tag)


class TaskDataProvider(data_provider.MultiplexerDataProvider):
    """复用 TensorBoard 自带的采样、查询、媒体编码和解码。"""
    def __init__(self, multiplexer, logdir):
        super().__init__(TaskRuns(multiplexer), logdir)
