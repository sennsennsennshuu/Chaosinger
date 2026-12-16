"""基于歌手、谱面与预测状态的转音修正；无参考录音，显式编辑优先。"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from modules.neural.residual_decoder import TemporalBlock


class TransitionHead(nn.Module):
    """仅学习基音的滑移与趋向，不学习固定颤音包络，不改歌手状态的其余通道。"""
    def __init__(self, hidden_size, width=160):
        super().__init__()
        self.features=nn.Sequential(nn.LayerNorm(hidden_size),nn.Linear(hidden_size,width))
        self.pitch=nn.Linear(32+9,width)
        self.layers=nn.ModuleList(TemporalBlock(width,d) for d in (1,2,4,8,1))
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,h,state,b):
        mask=b['frame_mask']
        m=mask[...,None].float()
        notes=b['note_midi'].float()
        pitched=mask&~b['note_rest']
        # 前后音只在两侧都有真实音符时提供音程；休止、补帧和越界绝不当作低音。
        shifts=[]
        for shift in (4,12):
            up=F.pad(notes,(shift,shift),value=0.)
            known=F.pad(pitched,(shift,shift),value=False)
            for start in (0,2*shift):
                pair=known[:,start:start+notes.size(1)]&pitched
                shifts.append(torch.where(pair,(up[:,start:start+notes.size(1)]-notes)/12.,0.))
        duration=b['note_duration'].float()
        phi=b['note_phase'].float()
        score=torch.stack([(notes-60.)/12.,phi,torch.log1p(duration),b['phone_phase'].float(),
                           pitched.float(),*shifts],-1)
        x=(self.features(h)+self.pitch(torch.cat([state,score],-1)))*m
        for layer in self.layers:
            x=layer(x,m)
        return 450.*torch.tanh(self.head(x).squeeze(-1).float()/4.5)*pitched
