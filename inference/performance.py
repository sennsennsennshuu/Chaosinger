"""只更新演唱的过渡音分，同步更新 ACO 实际接收的物理向量。"""
import torch
from basics.contract import STATE_INDEX


def with_transition(values,batch,correction,overrides=None):
    """保护手工音高编辑和静音，合成音高与 32 维条件必须逐帧一致。"""
    mask=batch['frame_mask']
    voiced=values['voiced']
    valid=mask&~batch['note_rest']
    editable=mask
    if overrides is not None:
        specified=overrides['state_mask']
        editable=mask&~(specified[...,:4]>0.).any(-1)
        valid=valid&editable
    current=values['transition_cents']
    midi=batch['note_midi'].float()
    limit=1200.*torch.log2(midi.new_tensor(3999.99/440.))-(midi-69.)*100.
    adjustment=torch.minimum((current+correction).clamp(-2400.,2400.)-current,
                             (limit-values['pitch_cents']).clamp_min(0.))
    adjustment=torch.where(valid,adjustment,0.)
    transition=current+adjustment
    total=values['pitch_cents']+adjustment
    hz=values['f0_continuous']*torch.exp2(adjustment/1200.)
    f0=torch.where(voiced,hz,0.)
    code=values['state'].clone()
    # 对无效位置和手工编辑保持原码值，避免重新编码改变浮点末位。
    idx=STATE_INDEX['transition_cents']
    code[...,idx]=torch.where(editable,transition/2400.,code[...,idx])
    idx=STATE_INDEX['f0']
    code[...,idx]=torch.where(editable,f0/2000.-1.,code[...,idx])
    return dict(values,transition_cents=transition,pitch_cents=total,f0_continuous=hz,
                f0=f0,state=code,condition_state=code)


def apply_transition(v,head,batch,overrides=None):
    """使用公开 VAR 的末层特征，不改变各层的状态或权重。"""
    if v.training or head.training:
        raise RuntimeError('估计演唱轨迹前必须关闭训练模式')
    v._validate(batch)
    values,h=v.predict_with_hidden(batch,overrides)
    return with_transition(values,batch,head(h,values['state'],batch),overrides)
