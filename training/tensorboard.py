"""单一v3实验的TensorBoard监控，不过滤新物理目标，不参与训练数学。"""
from __future__ import annotations

def acoustic_scalar_tag(tag):
    """保留v3全部真实优化项；不以过期目标名白名单藏掉新的波形/物理损失。"""
    return tag.startswith(('train/loss/','valid/loss/','valid/physics/','train/lr','train/grad_norm'))

class Monitor:
    """Scalars/Images/Audio共享同一个Writer，媒体以sample编号形成可折叠组。"""
    def __init__(self,directory,*,purge_step=None):
        from torch.utils.tensorboard import SummaryWriter
        self.writer=SummaryWriter(str(directory),purge_step=purge_step)
    def scalars(self,split,values,step):
        for name,value in values.items():self.writer.add_scalar(split+'/loss/'+name,float(value),step)
    def physical_scalars(self,values,step):
        # H：物理观测使用独立命名空间；缺测值不冒充零损失或零误差。
        for name,value in values.items():
            self.writer.add_scalar('valid/physics/'+name,float(value),step)
    def preview(self,index,step,*,gt,diff,aux,sample_rate,image=None):
        import torch
        waves=[torch.as_tensor(value).float().reshape(1,-1) for value in (gt,diff,aux)]
        largest=max(float(value.abs().max()) for value in waves)
        gain=1/max(1.,largest)
        for name,value in zip(('gt','diff','aux'),waves):
            self.writer.add_audio(f'preview/sample_{index:02d}/'+name,value*gain,step,sample_rate=sample_rate)
        if image is not None:self.writer.add_image(f'preview/sample_{index:02d}/mel',image,step)
    def close(self):self.writer.close()

