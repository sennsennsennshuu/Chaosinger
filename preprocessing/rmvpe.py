"""两轨训练唯一RMVPE F0/voiced入口；分析pitch.onnx绝不能替代训练音高。

直接复用已有RMVPE发布网络和DSP。PT默认启用；指定ONNX必须先通过同阈值、
同一份重采样/Mel/padding、原生10ms及目标帧轴的等价门禁。没有算法回退。
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from math import isfinite
from numbers import Integral,Real
from pathlib import Path
import threading

import numpy as np
import scipy
import torch

from basics.config import PROJECT_ROOT,project_path,artifact_path
from modules.pe.rmvpe.inference import RMVPE,prepare_rmvpe_mel
from modules.pe.rmvpe.spec import MelSpectrogram
from modules.pe.rmvpe.constants import SAMPLE_RATE,N_MELS,WINDOW_LENGTH,MEL_FMIN,MEL_FMAX
from modules.pe.rmvpe.utils import align_f0_to_frames,to_local_average_f0

DEFAULT_PT='checkpoints/rmvpe/model.pt'
DEFAULT_ONNX='checkpoints/vocal2midi2/RMVPE/rmvpe.onnx'
DEFAULT_EQUIVALENCE='artifacts/v3_gates/rmvpe_onnx_equivalence.json'
ALIGNMENT='native_10ms_nearest_voicing_linear_only_between_voiced_v1'
_CACHE_LOCK=threading.RLock()


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _identity(path):
    stat=Path(path).stat()
    return stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def source_files():
    """包括实际调用的共享重采样/Mel实现；模型或DSP替换会改变缓存生产者身份。"""
    files=[Path(__file__),PROJECT_ROOT/'utils/audio.py',
           *(PROJECT_ROOT/'modules/pe/rmvpe').glob('*.py')]
    return {path.relative_to(PROJECT_ROOT).as_posix():_sha(path) for path in sorted(files)}


def _positive(value,name,*,zero=False):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<(0 if zero else 1):
        raise ValueError(f'{name}必须为'+('非负' if zero else '正')+'整数')
    return int(value)


def _validate_audio(waveform,sample_rate,frame_count,hop_size,target_sample_rate):
    sample_rate=_positive(sample_rate,'sample_rate')
    frame_count=_positive(frame_count,'frame_count',zero=True)
    hop_size=_positive(hop_size,'hop_size')
    target_sample_rate=_positive(target_sample_rate,'target_sample_rate')
    if isinstance(waveform,torch.Tensor):
        if waveform.requires_grad or waveform.device.type!='cpu':
            raise ValueError('离线RMVPE接受无梯度CPU波形；不要隐式拷贝训练图或CUDA音频')
        waveform=waveform.numpy()
    values=np.asarray(waveform)
    if values.ndim!=1 or values.dtype.kind!='f' or not np.isfinite(values).all():
        raise ValueError('RMVPE需要一维有限浮点原始单声道音频，禁止隐式声道混合/整数归一化')
    if not values.size and frame_count:
        raise ValueError('不能从空录音生成训练F0')
    # centered源时钟最多包括录音终点，不能任意延长后将未知区间标成清音。
    maximum=(values.size*target_sample_rate)//(sample_rate*hop_size)+1 if values.size else 0
    if frame_count>maximum:
        raise ValueError('frame_count超出原录音覆盖的目标时间轴')
    values=np.ascontiguousarray(values,dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('原录音超出float32有限范围')
    return values,sample_rate,frame_count,hop_size,target_sample_rate


def _align(native,frame_count,hop_size,target_sample_rate):
    """时间轴用秒连接，不把音频源采样率误当作目标44100Hz帧时钟。"""
    f0=align_f0_to_frames(native,160/16000,hop_size/target_sample_rate,frame_count)
    voiced=np.ascontiguousarray(f0>0,dtype=np.bool_)
    if f0.shape!=(frame_count,) or not np.isfinite(f0).all() or (f0<0).any():
        raise RuntimeError('RMVPE返回了无效F0或错误目标帧数')
    return np.ascontiguousarray(f0,dtype=np.float32),voiced


def _session(path,cpu_threads=2):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=_positive(cpu_threads,'cpu_threads')
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    session.disable_fallback()
    inputs=session.get_inputs()
    if (len(inputs)!=1 or inputs[0].name!='input' or inputs[0].type!='tensor(float)'
            or len(inputs[0].shape)!=3 or inputs[0].shape[:2]!=[1,128]
            or [value.name for value in session.get_outputs()]!=['output']):
        raise ValueError('指定RMVPE ONNX必须是float32[1,128,T] Mel→[1,T,360]概率图')
    return session


class RMVPEExtractor:
    """每个预处理工作进程复用一个绑定；构造时实载权重，不在模块导入时探测GPU。"""
    def __init__(self,model_path=None,*,device='cpu',threshold=.03,backend='pt',
                 equivalence_path=DEFAULT_EQUIVALENCE,cpu_threads=2):
        if backend not in ('pt','onnx'):
            raise ValueError('训练F0只允许pt或经等价门禁的指定RMVPE onnx')
        if isinstance(threshold,bool) or not isinstance(threshold,Real) or not isfinite(threshold) or not 0<=threshold<=1:
            raise ValueError('RMVPE threshold必须为[0,1]内有限数值')
        expected=DEFAULT_PT if backend=='pt' else DEFAULT_ONNX
        path=project_path(expected if model_path is None else model_path,output=True)
        if path!=project_path(expected,output=True):
            raise ValueError('训练RMVPE只绑定用户指定的本地PT/ONNX，不接受pitch.onnx或其他替代模型')
        if not path.is_file():
            raise FileNotFoundError(f'RMVPE模型不存在：{expected}')
        target_device=torch.device(device)
        if target_device.type not in ('cpu','cuda'):
            raise ValueError('RMVPE device只允许cpu或显式cuda设备')
        if target_device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('指定RMVPE CUDA不可用，禁止自动回退CPU')
        if backend=='onnx' and target_device.type!='cpu':
            raise ValueError('当前ONNX等价门禁仅覆盖CPU；CUDA请显式使用PT')
        self.backend,self.threshold,self.model_path=backend,float(threshold),path
        self._model_identity=_identity(path)
        self._lock=threading.RLock()
        self._session=None
        self._candidate_session=None
        self._engine=None
        self._device=target_device
        self._binding={'schema_version':3,'producer':'chaosinger.rmvpe.training_f0.v1',
            'backend':backend,'model':path.relative_to(PROJECT_ROOT).as_posix(),
            'model_sha256':_sha(path),'source_files':source_files(),
            'threshold':self.threshold,'decoder':'local_peak_9bins_no_viterbi_no_uv_fill',
            'native_audio':{'sample_rate':16000,'hop_size':160,'frame_origin':'center_at_sample_0',
                'frame_count':'floor(resampled_samples/160)+1','fft_size':1024,'num_mels':128,
                'mel_scale':'htk','mel_normalization':'slaney_area','mel_value':'ln_magnitude_clamp_1e-5',
                'padding':'zero_to_32_native_frames_minus_one_hop'},
            'frame_alignment':ALIGNMENT,'device':str(target_device),
            'runtime':{'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__}}
        if backend=='pt':
            # 冻结分析器的随机初始化不能改变后续数据采样/模型初始化的CPU RNG。
            with torch.random.fork_rng(devices=[]):
                self._engine=RMVPE(path,device=target_device)
            self._mel=self._engine.mel_extractor
        else:
            self._require_equivalence(equivalence_path)
            self._mel=MelSpectrogram(N_MELS,SAMPLE_RATE,WINDOW_LENGTH,160,None,MEL_FMIN,MEL_FMAX)
            self._session=_session(path,cpu_threads)
            import onnxruntime as ort
            self._binding['runtime']['onnxruntime']=ort.__version__
            self._binding['providers']=self._session.get_providers()
        if _identity(path)!=self._model_identity:
            raise RuntimeError('RMVPE加载期间模型文件发生变化，拒绝不确定绑定')

    @property
    def binding(self):
        """返回独立JSON副本，调用者不能通过修改字典污染后续缓存身份。"""
        return deepcopy(self._binding)

    def binding_for(self,hop_size=512,target_sample_rate=44100):
        result=self.binding
        result['target_grid']={'sample_rate':_positive(target_sample_rate,'target_sample_rate'),
            'hop_size':_positive(hop_size,'hop_size'),'frame_origin':'sample_0'}
        return result

    def _require_equivalence(self,path):
        path=artifact_path(path)
        if not path.is_file():
            raise ValueError('RMVPE ONNX尚无等价门禁收据，生产仅允许PT')
        evidence=json.loads(path.read_text(encoding='utf-8'))
        if (evidence.get('passed') is not True or evidence.get('schema_version')!=3
                or evidence.get('pt_sha256')!=_sha(project_path(DEFAULT_PT,output=True))
                or evidence.get('onnx_sha256')!=self._binding['model_sha256']
                or evidence.get('threshold')!=self.threshold
                or evidence.get('source_files')!=self._binding['source_files']
                or evidence.get('frame_alignment')!=ALIGNMENT
                or evidence.get('same_resample_mel_padding') is not True
                or not evidence.get('real_recording_cases')):
            raise ValueError('RMVPE ONNX与实际PT/阈值/DSP/帧轴等价证据不匹配，生产仅允许PT')
        self._binding['equivalence']={'path':path.relative_to(PROJECT_ROOT).as_posix(),'sha256':_sha(path)}

    def _check_model(self):
        if _identity(self.model_path)!=self._model_identity:
            raise RuntimeError('已绑定RMVPE模型发生变化，请显式重新绑定，不能混用旧缓存')

    @torch.inference_mode()
    def _native(self,waveform,sample_rate):
        self._check_model()
        if self.backend=='pt':
            return self._engine.infer_from_audio(waveform,sample_rate=sample_rate,
                                                thred=self.threshold,use_viterbi=False)
        mel,count=prepare_rmvpe_mel(waveform,sample_rate,self._mel,device='cpu')
        hidden=self._session.run(['output'],{'input':mel.numpy()})[0]
        if hidden.shape!=(1,mel.shape[-1],360) or hidden.dtype!=np.float32:
            raise RuntimeError('RMVPE ONNX实际概率输出不是[1,T,360] float32')
        return to_local_average_f0(torch.from_numpy(hidden[:,:count]),thred=self.threshold)

    def extract(self,waveform,sample_rate,frame_count,hop_size=512,target_sample_rate=44100):
        waveform,sample_rate,frame_count,hop_size,target_sample_rate=_validate_audio(
            waveform,sample_rate,frame_count,hop_size,target_sample_rate)
        if not frame_count:
            return np.empty(0,np.float32),np.empty(0,np.bool_)
        with self._lock:
            native=self._native(waveform,sample_rate)
        return _align(native,frame_count,hop_size,target_sample_rate)

    __call__=extract

    @torch.inference_mode()
    def compare_onnx(self,waveform,sample_rate,frame_count,*,hop_size=512,
                     target_sample_rate=44100,artifact_prefix=None):
        """仅作候选诊断；不把未通过图用于训练。两端接收同一个精确Mel数组。"""
        if self.backend!='pt' or self._device.type!='cpu':
            raise ValueError('等价参考必须为真实PT CPU绑定，不能比较两个候选ONNX')
        waveform,sample_rate,frame_count,hop_size,target_sample_rate=_validate_audio(
            waveform,sample_rate,frame_count,hop_size,target_sample_rate)
        if not waveform.size or not frame_count:
            raise ValueError('等价测试需要非空音频及实际目标帧')
        with self._lock:
            self._check_model()
            mel,count=prepare_rmvpe_mel(waveform,sample_rate,self._mel,device='cpu')
            expected=self._engine.mel2hidden(mel).numpy()
            if self._candidate_session is None:
                self._candidate_session=_session(project_path(DEFAULT_ONNX,output=True))
            actual=self._candidate_session.run(['output'],{'input':mel.numpy()})[0]
        if actual.shape!=expected.shape or actual.dtype!=np.float32 or not np.isfinite(actual).all():
            raise RuntimeError('候选RMVPE ONNX输出形状/类型/有限值与真实PT不符')
        native_pt=to_local_average_f0(torch.from_numpy(expected[:,:count]),thred=self.threshold)
        native_onnx=to_local_average_f0(torch.from_numpy(actual[:,:count]),thred=self.threshold)
        target_pt,voiced_pt=_align(native_pt,frame_count,hop_size,target_sample_rate)
        target_onnx,voiced_onnx=_align(native_onnx,frame_count,hop_size,target_sample_rate)
        shared=(native_pt>0)&(native_onnx>0)
        native_cents=np.abs(1200*np.log2(native_pt[shared].astype(np.float64)/native_onnx[shared]))
        both=voiced_pt&voiced_onnx
        target_cents=np.abs(1200*np.log2(target_pt[both].astype(np.float64)/target_onnx[both]))
        hidden_pass=np.allclose(expected,actual,atol=2e-5,rtol=2e-4)
        uv_native=np.array_equal(native_pt>0,native_onnx>0)
        uv_target=np.array_equal(voiced_pt,voiced_onnx)
        # 阈值判定完全一致且音高最大误差≤0.1cent，避免“平均看似接近”掩盖八度错误。
        native_max=float(native_cents.max(initial=0.))
        target_max=float(target_cents.max(initial=0.))
        report={'passed':bool(hidden_pass and uv_native and uv_target and native_max<=.1 and target_max<=.1),
            'threshold':self.threshold,'sample_rate':sample_rate,'samples':len(waveform),
            'native_frames':count,'padded_native_frames':int(mel.shape[-1]),'target_frames':frame_count,
            'same_resample_mel_padding':True,'input_mel_sha256':hashlib.sha256(mel.numpy().tobytes()).hexdigest(),
            'hidden_allclose':bool(hidden_pass),'hidden_atol':2e-5,'hidden_rtol':2e-4,
            'hidden_max_abs':float(np.max(np.abs(expected-actual),initial=0.)),
            'native_voiced_equal':bool(uv_native),'target_voiced_equal':bool(uv_target),
            'native_voiced_mismatches':int(np.count_nonzero((native_pt>0)!=(native_onnx>0))),
            'target_voiced_mismatches':int(np.count_nonzero(voiced_pt!=voiced_onnx)),
            'native_f0_max_cents':native_max,'target_f0_max_cents':target_max}
        if artifact_prefix is not None:
            prefix=artifact_path(artifact_prefix)
            prefix.parent.mkdir(parents=True,exist_ok=True)
            path=prefix.with_suffix('.npz')
            np.savez_compressed(path,mel=mel.numpy(),pt_hidden=expected,onnx_hidden=actual,
                pt_native_f0=native_pt,onnx_native_f0=native_onnx,pt_f0=target_pt,onnx_f0=target_onnx,
                pt_voiced=voiced_pt,onnx_voiced=voiced_onnx)
            report['arrays']=path.relative_to(PROJECT_ROOT).as_posix()
            report['arrays_sha256']=_sha(path)
        return report


@lru_cache(maxsize=2)
def _cached(path,identity,device,threshold,backend,equivalence_path,gate_identity):
    return RMVPEExtractor(path,device=device,threshold=threshold,backend=backend,equivalence_path=equivalence_path)


def extract_rmvpe(waveform,sample_rate,frame_count,hop_size=512,target_sample_rate=44100,*,
                  extractor=None,model_path=None,device=None,threshold=None,backend=None,
                  equivalence_path=DEFAULT_EQUIVALENCE):
    """稳定函数入口→(float32 Hz[frame_count],bool voiced[frame_count])。

    推荐显式复用extractor并将binding/binding_for写入缓存生产者身份。未提供时
    懒加载至多两个显式绑定；缓存键包含模型文件身份，绝不按模型缺失切换提取器。
    """
    if extractor is not None:
        if not isinstance(extractor,RMVPEExtractor):
            raise TypeError('extractor必须为RMVPEExtractor绑定')
        if any(value is not None for value in (model_path,device,threshold,backend)):
            raise ValueError('传入extractor后请勿另给模型/设备/阈值/后端覆盖')
        return extractor.extract(waveform,sample_rate,frame_count,hop_size,target_sample_rate)
    # 先验输入，空目标无需加载368MB网络，也不允许非法输入触发耗时模型构造。
    wave,rate,count,hop,target=_validate_audio(waveform,sample_rate,frame_count,hop_size,target_sample_rate)
    if not count:
        return np.empty(0,np.float32),np.empty(0,np.bool_)
    backend='pt' if backend is None else backend
    selected=DEFAULT_PT if backend=='pt' else DEFAULT_ONNX
    path=project_path(selected if model_path is None else model_path,output=True)
    gate=artifact_path(equivalence_path)
    gate_identity=_identity(gate) if backend=='onnx' and gate.is_file() else None
    with _CACHE_LOCK:
        bound=_cached(path.relative_to(PROJECT_ROOT).as_posix(),_identity(path),
            'cpu' if device is None else device,.03 if threshold is None else threshold,
            backend,equivalence_path,gate_identity)
    return bound.extract(wave,rate,count,hop,target)
