"""单卡 ACO 的音素编码器激活预算。只在既有总量内把重算从小层移到长帧层。"""
from types import MethodType

import torch


def _encode(self, x, mask, condition=None, *, checkpoint_layers=None):
    # 显式指定的重算边界优先。Dropout、张量形状、全部层和原始调用顺序始终不变。
    if (checkpoint_layers is None and self.training and torch.is_grad_enabled()
            and x.is_cuda and torch.is_autocast_enabled('cuda')
            and torch.get_autocast_dtype('cuda') == torch.bfloat16
            and x.shape[0] * x.shape[1] <= self._aco_token_limit):
        checkpoint_layers = False
    return self._aco_original(x, mask, condition, checkpoint_layers=checkpoint_layers)


def install(model, capacity, limits):
    """预算以 384d×21 层有效帧计，按真实编码器层数与宽度折算。

    32 GiB 档从 10200 等价帧中拨 1000 帧给原密集音素轴；六层共
    3200 个位置，余量用于 dense mask 和临时量。超限整批保留原重算，
    其余长帧层所用预算只减不增。较小显存和未实测的 768d 保持原路径。
    """
    if (capacity < 30 * 2**30 or model.config.model.hidden_size != 384 or limits[0] < 10000
            or not model.encoder.use_checkpoint or len(model.encoder.layers) != 6):
        return limits
    enc = model.encoder
    if not hasattr(enc, '_aco_original'):
        enc._aco_original = enc.forward
        enc.forward = MethodType(_encode, enc)
    # 32 GiB 档按已验证的长句预算执行。只看卡容量和模型规格，不看数据集名称。
    frames, endpoint = limits[0] - 1000, limits[1]
    enc._aco_token_limit = 3200
    if capacity <= 32 * 2**30:
        frames, endpoint = min(frames, 3000), min(endpoint, 600)
        enc._aco_token_limit = 1200
        model.flow._aco_endpoint_limit = endpoint
    model._aco_limit = model.flow._aco_limit = frames
    return frames, endpoint
