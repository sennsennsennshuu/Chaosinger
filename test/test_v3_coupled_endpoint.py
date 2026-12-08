"""真实八步Flow终点到冻结PC-NSF的梯度连通性；小结构只用于定位单元问题。"""
from pathlib import Path
import unittest
import torch
from basics.config import Config
from basics.contract import STATE_FIELDS,encode_state
from modules.neural.split import AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder
from training.waveform_training import coupled_waveform_objectives,choose_window


def example(config,device='cpu',frames=48):
    phone=torch.tensor([[1,2,3,4]],device=device)
    index=torch.arange(frames,device=device)[None,:]
    batch={'tokens':phone,'mel2ph':(index*4//frames+1).long(),
        'speaker_id':torch.zeros(1,device=device,dtype=torch.long),'language_id':torch.zeros(1,device=device,dtype=torch.long),
        'frame_mask':torch.ones((1,frames),device=device,dtype=torch.bool),
        'note_midi':torch.full((1,frames),57.,device=device),'note_rest':torch.zeros((1,frames),device=device,dtype=torch.bool),
        'note_phase':index.float()/frames,'phone_phase':(index.float()*4/frames)%1,
        'note_duration':torch.full((1,frames),frames*512/44100,device=device),
        'f0':torch.full((1,frames),220.,device=device),'voiced':torch.ones((1,frames),device=device,dtype=torch.bool)}
    physical={field.name:torch.full((1,frames),field.neutral,device=device) for field in STATE_FIELDS}
    physical.update(f0=batch['f0'],voiced=batch['voiced'].float())
    state=encode_state(physical,batch['frame_mask'])
    batch.update(state=state,state_target=state.clone(),state_weight=torch.ones_like(state),
        mel=torch.randn(1,frames,128,device=device)*.1-5,
        waveform=torch.randn(1,frames*512,device=device)*.025)
    return batch


class CoupledEndpointTests(unittest.TestCase):
    def test_window_is_valid_deterministic_and_within_spec(self):
        config=Config();batch=example(config,frames=95)
        batch['frame_mask'][:,45:48]=False
        first=choose_window(batch['frame_mask'],config,19)
        self.assertEqual(first,choose_window(batch['frame_mask'],config,19))
        i,a,b=first;self.assertTrue(batch['frame_mask'][i,a:b].all())
        self.assertGreaterEqual((b-a)*512/44100,.5)
        self.assertLessEqual((b-a)*512/44100,1.)
    def test_eight_step_endpoint_updates_mel_flow_and_micro(self):
        config=Config();config.task='acoustic'
        config.model.hidden_size=48;config.model.num_heads=3
        config.model.encoder_layers=config.model.state_layers=config.model.phonator_layers=config.model.flow_layers=1
        config.model.dropout=config.model.drop_path_rate=0
        config.model.gradient_checkpointing=True
        config.loss.waveform_start_step=config.loss.flow_endpoint_start_step=0
        config.loss.waveform_warmup_steps=config.loss.flow_endpoint_warmup_steps=1
        device='cuda' if torch.cuda.is_available() else 'cpu'
        model=AcousticSinger(config,8,1,1).to(device).train()
        vocoder=FrozenVocoder(Path(config.vocoder_checkpoint)).to(device)
        batch=example(config,device)
        output=model(batch)
        values=coupled_waveform_objectives(model,output,batch,config,vocoder,0)
        values['total'].backward()
        for name in ('mel.weight','flow.output.weight','source_filter.weight'):
            grad=dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad,name)
            self.assertTrue(torch.isfinite(grad).all(),name)
            self.assertGreater(grad.abs().sum().item(),0,name)
        self.assertFalse(any(p.grad is not None for p in vocoder.parameters()))


def formal_cuda_gate():
    """完整768d生产结构+真实0.56s中心窗，不用小fixture替代显存门禁。"""
    import json,time
    config=Config();config.task='acoustic'
    config.loss.waveform_start_step=config.loss.flow_endpoint_start_step=0
    config.loss.waveform_warmup_steps=config.loss.flow_endpoint_warmup_steps=1
    if not torch.cuda.is_available():raise RuntimeError('正式coupled门禁要求真实CUDA')
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    model=AcousticSinger(config,500,20,3).cuda().train()
    vocoder=FrozenVocoder(Path(config.vocoder_checkpoint)).cuda()
    batch=example(config,'cuda',frames=48)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(batch)
        values=coupled_waveform_objectives(model,output,batch,config,vocoder,0)
    values['total'].backward();torch.cuda.synchronize()
    gradients={}
    for name in ('mel.weight','flow.output.weight','source_filter.weight'):
        grad=dict(model.named_parameters())[name].grad
        if grad is None or not torch.isfinite(grad).all() or grad.abs().sum()<=0:
            raise RuntimeError(f'正式768d梯度门禁失败：{name}')
        gradients[name]=float(grad.float().norm())
    if any(p.grad is not None or p.requires_grad for p in vocoder.parameters()):
        raise RuntimeError('冻结声码器权重出现梯度')
    result={'passed':True,'schema_version':3,'device':torch.cuda.get_device_name(0),
        'parameters':sum(p.numel() for p in model.parameters()),'hidden_size':768,'flow_steps':8,
        'frames':48,'waveform_gradient_mode':'coupled','autocast':'bf16',
        'frozen_vocoder':True,'gradient_norms':gradients,'optimizer_updates':0,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.perf_counter()-started}
    path=Path('artifacts/v3_gates/coupled_768_cuda.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import sys
    if '--formal-cuda' in sys.argv:formal_cuda_gate()
    else:unittest.main()
