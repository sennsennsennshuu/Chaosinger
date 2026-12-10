"""真实原录音的 bounded 模型探针；默认不启动大模型。

命令行 --asr-probe 仅供修复原生运行时的分段诊断；正式封口由完整 API 门禁完成。
"""
from pathlib import Path
import json
import os
import sys
import unittest


def asr_probe(language="zh"):
    os.environ['NUMBA_CACHE_DIR'] = str(Path('artifacts/vocal2midi_runtime/numba').resolve())
    import soundfile as sf
    from preprocessing.vocal2midi_runtime import RealModels
    from preprocessing.auto_label_contract import atomic_json
    options = {'asr_engine': 'qwen3', 'device': 'cpu', 'llama_runtime_dir': 'checkpoints/vocal2midi2/llama_runtime',
               'qwen_model_dir': 'checkpoints/vocal2midi2/Qwen3-ASR-1.7B-dml', 'max_decode_tokens': 128,
               'min_asr_probability': .05}
    if language == 'ja':
        from preprocessing.auto_label import model_preflight
        options = model_preflight(options, language='ja')['options']
    audio = 'data/full_label/opencpop/raw/wavs/2009000340.wav' if language == 'zh' else 'data/full_label/Amaboshi_CipherDB2/raw/wavs/yuugure_low_0004.wav'
    wave, sr = sf.read(audio, dtype='float32')
    models = RealModels(options)
    try:
        result = models.asr(wave, sr, language)
        atomic_json('artifacts/vocal2midi_runtime/' + ('ja_asr_probe.json' if language == 'ja' else 'asr_probe.json'), {'audio': audio, **result})
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if language == 'ja':
            alignment = models.tifa(wave, sr, result['text'], language)
            atomic_json('artifacts/vocal2midi_runtime/ja_tifa_probe.json', alignment)
            print('JA_TIFA', alignment['graphs'], alignment['token_count'], alignment['kashi_g2p'], flush=True)
    finally:
        models.close()


if __name__ == '__main__':
    if '--ja-probe' in sys.argv:
        asr_probe('ja')
    elif '--asr-probe' in sys.argv:
        asr_probe()
    else:
        unittest.main()
