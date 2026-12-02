"""冻结 PC-NSF 显式 source 卷积核心的独立 TorchScript 试验接口。

不自动启用、不改原 wrapper/Generator 文件、不缓存固定 batch 或句长。
原 PCNSFHiFiGAN 的 forward_with_source 仍完整执行形状、范围和有限性检查；
context 只在它调用 Generator 的最后一层分派中选择已 trace 的纯卷积核心。
本模块不会改源相位、卷积精度、cuDNN/TF32 配置或全局 JIT 配置。
"""
from __future__ import annotations

from contextlib import contextmanager
import warnings

import torch
from torch import nn

from modules.nsf_hifigan.models import Generator
from modules.vocoders.pc_nsf import PCNSFHiFiGAN


class _ExplicitSourceCore(nn.Module):
    """只接受显式 source；f0 保留接口，但相位积分始终在原 eager 调用方执行。"""

    def __init__(self, generator):
        super().__init__()
        self.core = generator

    def forward(self, x, f0, source):
        return self.core(x, f0, source=source)


class ScriptedSourceCore:
    """必须显式构建并进入 activate()，不修改调用者的持久模型状态。

    本候选已在本机真实 source VJP 严格门槛上失败，默认禁止启用。
    仅研发复现实验：
          candidate = ScriptedSourceCore(vocoder, mel, f0, source, allow_unverified=True)
          with candidate.activate():
              audio = vocoder.forward_with_source(mel, f0, source)

    trace 不包含任何 wrapper 校验；禁止通过本接口绕过原 wrapper。普通无
    source 的 forward 保持 eager。禁止嵌套或并发使用同一个 Generator 对象。
    """

    def __init__(self, vocoder, mel, f0, source, *, allow_unverified=False):
        if allow_unverified is not True:
            raise RuntimeError('scripted PC-NSF 尚未通过原 source VJP 门禁，默认禁止启用；仅研发可显式 allow_unverified=True')
        if type(vocoder) is not PCNSFHiFiGAN:
            raise TypeError('只支持原 PCNSFHiFiGAN wrapper')
        generator = vocoder.generator
        if (type(generator) is not Generator or generator.training
                or generator.mini_nsf is not True
                or isinstance(generator.noise_sigma, bool)
                or generator.noise_sigma not in (None, 0, 0.)):
            raise ValueError('只支持 eval、MiniNSF、noise_sigma=None/0 的原生成器')
        if ('forward' in generator.__dict__ or generator._forward_hooks
                or generator._forward_pre_hooks):
            raise ValueError('生成器已有 forward 覆盖或 hook，不能叠加分派')
        if any(parameter.requires_grad or parameter.dtype != torch.float32
               for parameter in generator.parameters()):
            raise ValueError('只支持冻结 FP32 权重')
        self.vocoder, self.generator = vocoder, generator
        self.scripted_calls = self.eager_calls = 0
        self._active = False
        self._parameters = self._identity()
        self._metadata = (generator.mini_nsf, generator.noise_sigma, generator.upp,
                          generator.source_sr, generator.num_kernels, generator.num_upsamples)
        self._original_forward = generator.forward
        # 真正调用原 wrapper 预检全部输入/输出，绝不把这些 Python 数值判断 trace。
        with torch.no_grad():
            vocoder.forward_with_source(mel, f0, source)
        examples = (mel.transpose(1, 2).to(dtype=torch.float32),
                    f0.to(dtype=torch.float32), source.to(dtype=torch.float32))
        devices = [mel.device.index] if mel.device.type == 'cuda' else []
        # 编译检查即使内部读取 RNG，也不能影响外部训练随机流。
        with torch.random.fork_rng(devices=devices), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with torch.autocast(device_type=mel.device.type, enabled=False):
                self.traced = torch.jit.trace(_ExplicitSourceCore(generator).eval(), examples,
                                              strict=True, check_trace=True)
        self.trace_warnings = [str(item.message) for item in caught]
        if any(issubclass(item.category, torch.jit.TracerWarning) for item in caught):
            raise RuntimeError('trace 发现张量到 Python 常量的警告，拒绝候选：' + '; '.join(self.trace_warnings))
        compiled = dict(self.traced.named_parameters())
        for name, parameter in generator.named_parameters():
            shared = compiled.get('core.' + name)
            if (shared is None or shared.data_ptr() != parameter.data_ptr()
                    or shared.dtype != parameter.dtype or shared.shape != parameter.shape):
                raise RuntimeError(f'TorchScript 权重存储身份不一致：{name}')
        self.validate_identity()

    def _identity(self):
        """只读取元数据，不逐张量回传数值；版本号检测原地写入，ID检测替换。"""
        return tuple((name, id(parameter), parameter.data_ptr(), parameter._version,
                      parameter.dtype, parameter.device, tuple(parameter.shape), parameter.requires_grad)
                     for name, parameter in self.generator.named_parameters())

    def validate_identity(self):
        g = self.generator
        metadata = (g.mini_nsf, g.noise_sigma, g.upp, g.source_sr, g.num_kernels, g.num_upsamples)
        if (self.vocoder.generator is not g or g.training or self._identity() != self._parameters
                or metadata != self._metadata):
            raise RuntimeError('原生成器权重身份、版本、精度、冻结状态或 MiniNSF 配置已改变')

    @contextmanager
    def activate(self):
        """只临时分派核心；异常同样恢复类的原 forward，wrapper 校验从未替换。"""
        if self._active or 'forward' in self.generator.__dict__:
            raise RuntimeError('同一个 Generator 不能嵌套/并发进入 scripted context')
        self.validate_identity()
        self._active = True

        def dispatch(x, f0, source=None):
            self.validate_identity()
            if source is None:
                self.eager_calls += 1
                return self._original_forward(x, f0)
            self.scripted_calls += 1
            return self.traced(x, f0, source)

        self.generator.forward = dispatch
        try:
            yield self
        finally:
            del self.generator.forward
            self._active = False
        self.validate_identity()
