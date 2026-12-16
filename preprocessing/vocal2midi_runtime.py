"""对固定 Vocal2Midi primary 源码的真实推理适配。

主算法继续复用上游：split Qwen encoder/GGUF、TiFA 五图与 Viterbi、
GAME 五图及词音符单调对齐。此层新增训练入口需要的严格失败和证据，
不使用 GUI 的丢词、pitch-only 或模型自动替换回退。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import gc
import json
import math
import os
import re
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from preprocessing.auto_label_contract import relative_path, validate_events
from preprocessing.dataset_config import effective_auto_labeling

PREFIX = "preprocessing.vocal2midi_primary.inference"
SILENCE = frozenset(("SP", "AP", "EP", "GS", "sil", "pau", "br"))


def resample(wave, src, dst):
    """抗混叠有理重采样，长度只服从真实录音，不借 GAME 构造连续 F0。"""
    if src == dst:
        return np.ascontiguousarray(wave, dtype=np.float32)
    g = math.gcd(int(src), int(dst))
    return np.ascontiguousarray(resample_poly(wave, dst // g, src // g), dtype=np.float32)


_SLICE_OPTIONS = ContextVar("v3_auto_label_slicing_options", default=None)
SLICE_OPTION_KEYS = (
    "minimum_seconds", "target_min_seconds", "maximum_seconds", "long_silence_seconds",
    "breath_lead_seconds", "silence_threshold_db", "min_silence_hop_ms", "max_sil_kept_ms",
)


@contextmanager
def slicing_options(options):
    """给旧五阶段 worker 建立请求作用域；退出和异常均恢复，不污染其它请求。

    worker 的旧调用仍显式传 minimum/maximum/threshold_db；新增字段从此作用域
    读取。新调用方可直接给 slice_recording(options=...)，不依赖隐式进程全局值。
    """
    token = _SLICE_OPTIONS.set(effective_auto_labeling(options))
    try:
        yield
    finally:
        _SLICE_OPTIONS.reset(token)


def slice_recording(audio, sr, *, minimum=None, maximum=None, threshold_db=None,
                    target_min_seconds=None, long_silence_seconds=None, breath_lead_seconds=None,
                    min_silence_hop_ms=None, max_sil_kept_ms=None, options=None):
    """按完整静音谷底切成目标12~36秒乐句，绝不在元音内强剪或补造静音。

    返回原有的 [(start_sample, end_sample), ...]，起止均为原录音采样索引。
    minimum/maximum/threshold_db 保持旧公开参数；其余参数使用配置的同名键。
    >=long_silence_seconds 的内部静音强制隔断；短静音先合并到 target_min。
    在上限前优先低能量、较长静音，给下一句保留 breath_lead_seconds 前导；
    为避免超过上限，允许在目标下限之前的真实气口提前结束自然短句。
    primary Slicer 提供边界提案，最终切点两侧各100ms均须低于RMS阈值。
    连续有声超过上限且确无合法静音时，以 oversized_unsegmentable 拒绝；
    原音的头尾、长间奏及句间呼吸采样仍无损连续覆盖，不丢弃任何样本。
    """
    from preprocessing.vocal2midi_primary.inference.slicer.slicer2 import Slicer, get_rms
    overrides = {key: value for key, value in {
        "minimum_seconds": minimum, "maximum_seconds": maximum, "silence_threshold_db": threshold_db,
        "target_min_seconds": target_min_seconds, "long_silence_seconds": long_silence_seconds,
        "breath_lead_seconds": breath_lead_seconds, "min_silence_hop_ms": min_silence_hop_ms,
        "max_sil_kept_ms": max_sil_kept_ms,
    }.items() if value is not None}
    base = options if options is not None else _SLICE_OPTIONS.get()
    o = effective_auto_labeling({} if base is None else base, overrides)
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("slicer 采样率必须为正整数")
    sr = int(sr)
    wave = np.asarray(audio, dtype=np.float32)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("slicer 需要有限的单声道录音")
    n = len(wave)
    low, target, high = math.ceil(o["minimum_seconds"] * sr), math.ceil(o["target_min_seconds"] * sr), math.floor(o["maximum_seconds"] * sr)
    if n < low or high < low:
        raise ValueError("原录音不足 minimum_seconds，不能补静音冒充有效乐句")
    hop = round(o["min_silence_hop_ms"] * sr / 1000.)
    if hop < 1:
        raise ValueError("min_silence_hop_ms 在当前采样率下不足一个采样")
    context = max(1, math.ceil(.10 * sr))
    lead = math.ceil(o["breath_lead_seconds"] * sr)
    threshold = 10 ** (o["silence_threshold_db"] / 20.)
    rms = get_rms(wave, frame_length=max(2, hop * 2), hop_length=hop).reshape(-1)
    quiet = rms <= threshold
    transitions = np.diff(np.concatenate(([False], quiet, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    # 低能帧的窗覆盖真实静音两端；恢复半窗，避免恰好1.2秒的静音因窗宽缩水。
    gaps = [(max(0, int(a) * hop - hop), min(n, (int(b) - 1) * hop + hop))
            for a, b in zip(starts, ends)]
    unsafe = np.concatenate(([0], np.cumsum(~quiet, dtype=np.int64)))
    power = np.concatenate(([0.], np.cumsum(np.square(rms, dtype=np.float64))))
    raw = Slicer(sr=sr, threshold=o["silence_threshold_db"],
                 min_length=max(250., o["minimum_seconds"] * 1000.), min_interval=200.,
                 hop_size=o["min_silence_hop_ms"], max_sil_kept=o["max_sil_kept_ms"]).slice(wave)
    proposals = []
    for left, right in zip(raw, raw[1:]):
        a = round(left["offset"] * sr) + len(left["waveform"])
        b = round(right["offset"] * sr)
        proposals.append((a + b) // 2)

    def candidate(gap, lower, upper, prefer):
        """整窗合法性采用前缀和判定，不把零交叉或局部低幅值误当作呼吸谷。"""
        a, b = gap
        lower = max(lower, a + context, context)
        upper = min(upper, b - max(context, lead), n - context)
        first = ((lower + hop - 1) // hop) * hop
        if first > upper:
            return None
        positions = np.arange(first, upper + 1, hop, dtype=np.int64)
        li = np.maximum(0, (positions - context) // hop)
        ri = np.minimum(len(rms), (positions + context) // hop + 1)
        valid = (ri > li) & (unsafe[ri] == unsafe[li])
        positions, li, ri = positions[valid], li[valid], ri[valid]
        if not len(positions):
            return None
        energies = (power[ri] - power[li]) / (ri - li)
        # 同能量优先靠近下一句吸气前的保护边界；primary 提案作确定性次级参考。
        order = np.lexsort((positions, np.abs(positions - prefer), energies))
        i = int(order[0])
        cut = int(positions[i])
        primary_distance = min((abs(cut - c) for c in proposals), default=0)
        return cut, float(energies[i]), b - a, primary_distance

    forced = []
    for gap in gaps:
        a, b = gap
        if a == 0 or b == n or b - a + 1 < math.ceil(o["long_silence_seconds"] * sr):
            continue
        # 长间奏在前侧自然收束。max_sil_kept 仅控制落刀位置，原静音仍完整保留。
        prefer = a + min(round(o["max_sil_kept_ms"] * sr / 1000.), (b - a) // 2)
        chosen = candidate(gap, low, n - low, prefer)
        if chosen is not None and (not forced or chosen[0] - forced[-1] >= low):
            forced.append(chosen[0])

    ranges = []
    for block_start, block_end in zip([0, *forced], [*forced, n]):
        start = block_start
        while True:
            upper = min(start + high, block_end - low)
            preferred = [c for gap in gaps if gap[0] > start and gap[1] < block_end
                         if (c := candidate(gap, start + target, upper, gap[1] - lead)) is not None]
            if preferred:
                # 最深、较长静音优先；相同质量取较早完整句，避免无必要拉长上下文。
                chosen = min(preferred, key=lambda c: (c[1], -c[2], c[0], c[3]))
            elif block_end - start > high:
                early = [c for gap in gaps
                         if (c := candidate(gap, start + low, upper, gap[1] - lead)) is not None]
                if not early:
                    raise ValueError(
                        "oversized_unsegmentable: 连续有声/尾音超过"
                        f'{o["maximum_seconds"]:g}秒且没有合法静音气口；保留原文件并过滤')
                chosen = min(early, key=lambda c: (c[1], -c[2], -c[0], c[3]))
            else:
                if not low <= block_end - start <= high:
                    raise ValueError("slicer 无法同时保留完整尾音和合法片长")
                ranges.append((start, block_end))
                break
            ranges.append((start, chosen[0]))
            start = chosen[0]
    if ranges[0][0] != 0 or ranges[-1][1] != n or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise AssertionError("slicer 未完整覆盖原采样")
    return ranges


def slice_metadata(source_audio, chunks, *, neighbor_max_gap_seconds=3.0):
    """把 worker 原有切片样本索引转为可供 registry 消费的精确原录音时轴。

    chunks 沿用 audio/start_sample/end_sample/sample_rate/num_samples；
    UID 使用音频 stem，与原 worker JSONL 行一致。prev_uid 仅指同一次调用、
    同源、同采样率、时序紧邻且间隔不超过阈值的前片；registry 可再映射全局UID。
    原始输入不被修改；不跨被过滤的中间片段自行跳接上一成功句。
    """
    source_audio = relative_path(source_audio).as_posix()
    if isinstance(neighbor_max_gap_seconds, bool) or not isinstance(neighbor_max_gap_seconds, (int, float)) or not math.isfinite(neighbor_max_gap_seconds) or neighbor_max_gap_seconds < 0:
        raise ValueError("neighbor_max_gap_seconds 必须为有限非负秒数")
    result, previous, identities = [], None, set()
    for chunk in chunks:
        fields = [chunk.get(k) for k in ("start_sample", "end_sample", "sample_rate", "num_samples")]
        if any(type(x) is not int for x in fields):
            raise ValueError("切片样本边界、采样率和长度必须为整数")
        a, b, sr, count = fields
        if sr <= 0 or a < 0 or b <= a or count != b - a:
            raise ValueError("切片采样范围或长度无效")
        uid = relative_path(chunk["audio"]).stem
        if uid in identities:
            raise ValueError("切片 UID 不能重复")
        identities.add(uid)
        prev_uid = None
        if previous is not None:
            pa, pb, psr, puid = previous
            if sr != psr or a < pb:
                raise ValueError("同源切片必须按同一采样率单调排列，不能重叠")
            if (a - pb) / sr <= neighbor_max_gap_seconds:
                prev_uid = puid
        result.append({**chunk, "uid": uid, "source_audio": source_audio,
                       "source_start_s": a / sr, "source_end_s": b / sr, "prev_uid": prev_uid})
        previous = (a, b, sr, uid)
    return result


def _qwen_chunked_asr(engine, wave, language, options):
    """显式实现编码分块与有界文本前文，修正上游忽略 memory_chunks 的兼容空参。

    每块仅包含当前录音采样，前两块已识别文本作为 Qwen 的 context 提示；
    不重复拼接前块音频，不把重复识别结果强行去重。末块只补到实际块长，
    保留原先短句不会被补成12/40秒的行为。返回每块推理结果，供逐块闭合校验。
    """
    width = max(1, int(options["asr_chunk_seconds"] * 16000))
    memory = options["asr_memory_chunks"]
    history, parts = [], []
    for start in range(0, len(wave), width):
        block = wave[start:start + width]
        contexts = [options.get("asr_context", ""), *(history[-memory:] if memory else [])]
        context = "\n".join(x for x in contexts if x)
        result = engine.asr(block, context=context or None, language=language,
                            chunk_size_sec=min(options["asr_chunk_seconds"], len(block) / 16000 + .01),
                            memory_chunks=memory, temperature=0., rollback_num=5)
        parts.append(result)
        # 每块都去掉包裹标签再作为下一块前文；保留实际文字和自然词间空白。
        plain = re.sub(r"<\|[^>]*\|>|<[^>]*>", "", result.text.split("<asr_text>", 1)[-1]).strip()
        history.append(plain)
        if memory:
            history[:] = history[-memory:]
        else:
            history.clear()
    return parts


class RealModels:
    """每个 worker 惰性复用真实模型；仅从已验签的本地运行库选择解码后端。"""
    def __init__(self, options):
        self.options = effective_auto_labeling(options)
        if self.options.get("device") in ("gpu", "cuda"):
            import onnxruntime as ort
            providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in providers:
                self.options["device"] = "cuda"
            elif self.options["device"] == "gpu" and "DmlExecutionProvider" in providers:
                self.options["device"] = "dml"
        if self.options.get("asr_engine") == "qwen3" and not self.options.get("llama_runtime_dir"):
            self.options["llama_runtime_dir"] = (Path(self.options["checkpoint_root"]) / "llama_runtime").as_posix()
        self.asr_model = self.tifa_model = self.g2p = self.game_model = None
        self.kashi = None

    def close(self):
        if self.asr_model is not None:
            close = getattr(self.asr_model, "shutdown", None)
            if close:
                close()
        self.asr_model = None
        if self.tifa_model is not None:
            self.tifa_model.sessions.clear()
        self.tifa_model = self.g2p = None
        if self.game_model is not None:
            self.game_model.shutdown()
        self.game_model = None
        if self.kashi is not None:
            from preprocessing.vocal2midi_primary.inference import ja_onnx_g2p
            if ja_onnx_g2p._runtime is self.kashi:
                ja_onnx_g2p._runtime = ja_onnx_g2p._runtime_module = ja_onnx_g2p._runtime_dir = None
            self.kashi = None
        gc.collect()

    def asr(self, wave, sr, language):
        """从真实 logits 提取 token 几何平均概率；速度字段绝不冒充置信度。"""
        o = self.options
        engine_name = o["asr_engine"]
        if engine_name != "qwen3":
            return self._ctc_asr(wave, sr, language)
        from preprocessing.vocal2midi_primary.inference.qwen3asr_dml.runtime import Qwen3ASRDmlModel, normalize_language
        from preprocessing.vocal2midi_primary.inference.qwen3asr_dml import llama
        if self.asr_model is None:
            runtime_dir = relative_path(o["llama_runtime_dir"]).resolve()
            decoder = json.loads((runtime_dir / "runtime_manifest.json").read_bytes())["backend"]
            if decoder not in ("cpu", "cuda") or (decoder == "cuda" and o["device"] != "cuda"):
                raise RuntimeError("GGUF 解码后端与当前推理设备不匹配")
            os.environ["CHAOSINGER_VOCAL2MIDI_LLAMA_BIN"] = str(runtime_dir)
            # 上游在原生加载期间切换到项目内 DLL/so 目录；失败也必须恢复工作目录。
            cwd = Path.cwd()
            try:
                self.asr_model = Qwen3ASRDmlModel.from_model_path(o["qwen_model_dir"],
                    device=o["device"], chunk_size=o["asr_chunk_seconds"], memory_chunks=o["asr_memory_chunks"],
                    max_decode_tokens=o["max_decode_tokens"], llama_backend=decoder, verbose=False)
            finally:
                os.chdir(cwd)
        model = self.asr_model
        engine = model._engine
        probabilities, sampled, decoded = [], [], []
        sampler_method, decode_method = llama.LlamaSampler.sample, engine._decode
        n_vocab = int(llama.llama_vocab_n_tokens(engine.model.vocab))

        def observed_sample(sampler, ctx, idx=-1, **kwargs):
            token = sampler_method(sampler, ctx, idx, **kwargs)
            ptr = ctx.ptr if hasattr(ctx, "ptr") else ctx
            logits = np.ctypeslib.as_array(llama.llama_get_logits_ith(ptr, idx), shape=(n_vocab,)).astype(np.float64)
            if not np.isfinite(logits).all():
                raise ValueError("Qwen logits 含非有限值")
            z = logits - logits.max()
            probabilities.append(float(np.exp(z[int(token)]) / np.exp(z).sum()))
            sampled.append(int(token))
            return token

        def observed_decode(*args, **kwargs):
            first_token = len(sampled)
            result = decode_method(*args, **kwargs)
            decoded.append({"aborted": bool(result.is_aborted), "tokens": len(result.stable_tokens),
                            "closed": bool(len(sampled) > first_token and sampled[-1] in (engine.model.eos_token, engine.ID_IM_END))})
            return result

        y = resample(wave, sr, 16000)
        start = time.perf_counter()
        try:
            llama.LlamaSampler.sample = observed_sample
            engine._decode = observed_decode
            parts = _qwen_chunked_asr(engine, y, normalize_language(language), o)
        finally:
            llama.LlamaSampler.sample = sampler_method
            engine._decode = decode_method
        raw = "".join(part.text for part in parts)
        # 逐块去标记后拼接，不能对整串只 split 一次而泄漏后续的前缀特殊文本。
        texts = [re.sub(r"<\|[^>]*\|>|<[^>]*>", "", part.text.split("<asr_text>", 1)[-1]).strip()
                 for part in parts]
        text = (" " if language == "en" else "").join(texts)
        if not text or any(not any(c.isalnum() for c in part) for part in texts):
            raise ValueError("empty_recognition: Qwen 没有识别出有效歌词")
        complete = bool(sampled and sampled[-1] in (engine.model.eos_token, engine.ID_IM_END))
        if not complete or len(decoded) != len(parts) or any(d["aborted"] or not d["closed"] for d in decoded):
            raise ValueError("asr_not_closed: 达到上限或重复保护，拒绝截断歌词")
        probability = float(np.exp(np.mean(np.log(np.maximum(probabilities, 1e-300)))))
        if probability < o["min_asr_probability"]:
            raise ValueError(f"asr_low_confidence: {probability:.6g}")
        return {"text": text, "raw_text": raw, "engine": "qwen3", "real_model_inference": True,
                "confidence": {"kind": "uncalibrated_geometric_token_probability", "value": probability,
                               "minimum_token_probability": min(probabilities), "token_count": len(probabilities)},
                "closed": complete, "asr_chunk_seconds": o["asr_chunk_seconds"],
                "asr_memory_chunks": o["asr_memory_chunks"], "asr_memory_kind": "recognized_text_context",
                "chunk_count": len(parts), "chunk_decodes": decoded,
                "encoder_frontend_executed": True, "encoder_backend_executed": True,
                "gguf_decoder_executed": True, "frontend_providers": model.encoder_frontend_providers,
                "backend_providers": model.encoder_backend_providers, "decoder_backend": model.decoder_backend,
                "seconds": time.perf_counter() - start}

    def _ctc_asr(self, wave, sr, language):
        """显式选择兼容 CTC 模型，不允许 Qwen 失败后静默替换。

        直接复用 primary 的 batch/CTC 解码。若导出只给整数 token 而不提供 logits，
        置信字段必须为 null；启用置信门槛时拒绝这一不可测情况。
        """
        o = self.options
        from preprocessing.vocal2midi_primary.inference.romaji_asr.common import decode_outputs
        if o["asr_engine"] == "pinyinASR":
            if language != "zh":
                raise ValueError("pinyinASR 仅支持显式中文来源")
            from preprocessing.vocal2midi_primary.inference.pinyin_asr import PinyinASROnnxModel as Model
            folder = o["pinyin_model_dir"]
        else:
            if language != "ja":
                raise ValueError("romajiASR 仅支持显式日文来源")
            from preprocessing.vocal2midi_primary.inference.romaji_asr import RomajiASROnnxModel as Model
            folder = o["romaji_model_dir"]
        if self.asr_model is None:
            self.asr_model = Model.from_model_path(folder, device=o["device"])
        model = self.asr_model
        y = resample(wave, sr, model.sample_rate)[None]
        inputs = model.session.get_inputs()
        feed = {inputs[0].name: y.astype(np.float16 if "float16" in inputs[0].type else np.float32)}
        for meta in inputs[1:]:
            if meta.name == "attention_mask":
                feed[meta.name] = np.ones_like(y, dtype=np.int64)
            elif "length" in meta.name:
                feed[meta.name] = np.array([y.shape[-1]], dtype=np.int64)
            else:
                raise ValueError(f"未知 CTC 输入合同: {meta.name}")
        output = model.session.run([model.output_name], feed)[0]
        tokens = decode_outputs(output, model.id2token, model.blank_id)[0]
        if not tokens or "<unk>" in tokens:
            raise ValueError("empty_or_unknown_ctc: CTC 空识别或 OOV")
        value = None
        if not np.issubdtype(output.dtype, np.integer):
            logits = output[0].astype(np.float64)
            z = logits - logits.max(axis=-1, keepdims=True)
            value = float(np.exp(np.log(np.exp(z).max(axis=-1) / np.exp(z).sum(axis=-1)).mean()))
        if o["min_asr_probability"] > 0 and (value is None or value < o["min_asr_probability"]):
            raise ValueError("ctc_confidence_unavailable_or_low: 不补造置信值")
        return {"text": " ".join(tokens), "engine": o["asr_engine"], "real_model_inference": True,
                "confidence": {"kind": "uncalibrated_ctc_frame_probability", "value": value},
                "closed": True, "providers": model.session.get_providers()}

    def tifa(self, wave, sr, text, language):
        """严格执行五图及整词 DP/Viterbi；任何 OOV 或未抵达音素直接拒绝。"""
        from preprocessing.vocal2midi_primary.inference.TiFA.runtime import TifaModel
        from preprocessing.vocal2midi_primary.inference.TiFA.g2p_pipeline import build_g2p_pipeline
        from preprocessing.vocal2midi_primary.inference.TiFA.g2p.encoding import encode_paths
        from preprocessing.vocal2midi_primary.inference.TiFA.aligner import (
            GLOBAL_SYMBOLS, STOP_SYMBOLS, _padded_length, _build_word_list)
        from preprocessing.vocal2midi_primary.inference.TiFA.scoring_dp import select_sample
        from preprocessing.vocal2midi_primary.inference.TiFA.decoding import decode_alignment_flat
        if not text.strip():
            raise ValueError("empty_recognition: 不给 TiFA 空文本")
        o = self.options
        kashi_evidence = None
        if language == "ja" and self.kashi is None:
            # primary兼容入口会吞加载错误并回退词典；训练路径必须先真实加载指定模型。
            from preprocessing.vocal2midi_primary.inference import ja_onnx_g2p
            from preprocessing.vocal2midi_primary.inference.kashi_g2p_ja import g2p_onnx_runtime
            self.kashi = g2p_onnx_runtime.G2POnnxRuntime(model_dir=Path(o["kashi_model_dir"]),
                                                       prefer_dml=o["device"] == "dml")
            ja_onnx_g2p._runtime = self.kashi
            ja_onnx_g2p._runtime_module = g2p_onnx_runtime
            ja_onnx_g2p._runtime_dir = Path(o["kashi_model_dir"])
        if self.tifa_model is None:
            self.tifa_model = TifaModel(o["tifa_model_dir"], device=o["device"])
            self.g2p = build_g2p_pipeline(o["tifa_model_dir"], japanese_g2p_engine="kashi-g2p-onnx",
                                        kashi_g2p_model_dir=o["kashi_model_dir"])
        model = self.tifa_model
        kashi_session = None
        kashi_calls, kashi_errors = [], []
        if language == "ja":
            kashi_session = self.kashi.session
            class ObservedKashi:
                def __getattr__(self, name):
                    return getattr(kashi_session, name)
                def run(self, *args, **kwargs):
                    try:
                        result = kashi_session.run(*args, **kwargs)
                    except Exception as exc:
                        kashi_errors.append(str(exc))
                        raise
                    kashi_calls.append(True)
                    return result
            self.kashi.session = ObservedKashi()
        try:
            g2p_words = self.g2p.convert(text, languages=[language])
        finally:
            if kashi_session is not None:
                self.kashi.session = kashi_session
        if language == "ja":
            if kashi_errors or (re.search(r"[\u3400-\u9fff]", text) and not kashi_calls):
                raise ValueError("kashi_model_not_executed_or_failed: 指定日文模型失败，不回退其他模型/字典掩盖")
            kashi_evidence = {"model_loaded": True, "graph_calls": len(kashi_calls),
                              "executed": bool(kashi_calls), "providers": kashi_session.get_providers()}
        if not g2p_words:
            raise ValueError("empty_phonemes: G2P 没有给出完整词序")
        data, lexicon, texts = encode_paths(g2p_words, model.vocabulary, "raise", languages=[language],
                                           global_symbols=GLOBAL_SYMBOLS, stop_symbols=STOP_SYMBOLS)
        if not data["paths"].any() or any(not cs or all(not c["phonemes"] for c in cs) for cs in lexicon):
            raise ValueError("empty_phonemes: 存在没有音素的词，拒绝丢词")
        paths, words = data["paths"][None].astype(np.int64), data["words"][None].astype(np.int64)
        groups, candidates = data["groups"][None].astype(np.int64), data["candidates"][None].astype(bool)
        y = resample(wave, sr, model.samplerate)
        duration = len(wave) / sr
        y = np.pad(y, (0, _padded_length(len(y), model) - len(y)))
        counts = {name: 0 for name in model.sessions}

        def run(name, feed):
            result = model.run(name, feed)
            counts[name] += 1
            for value in result.values():
                # 候选不可达以 -inf 表示是合法的；有效路径和最终相似度另行严格检查。
                if np.issubdtype(value.dtype, np.floating) and np.isnan(value).any():
                    raise ValueError(f"TiFA {name} 输出 NaN")
            return result

        spec = run("spectrogram", {"waveform": y[None].astype(np.float32),
                                   "duration": np.array([duration], dtype=np.float32)})
        mask_t = spec["maskT"]
        if not mask_t.any():
            raise ValueError("TiFA 无有效音频帧")
        prepared = run("prepare", {"paths": paths, "words": words, "candidates": candidates,
                                    "grouped": np.array(False)})
        template = prepared["tokens"].astype(np.int64)
        logits = run("model", {"spectrogram": spec["spectrogram"], "tokens": template,
                                "maskT": mask_t, "maskN": template != 0})["logits"].astype(np.float32)
        # 单候选也真实调用 score；DP保留整词候选关系，不用串接音素掩盖多音节。
        score = run("score", {"logits": logits, "paths": paths, "words": words,
                              "segments": prepared["segments"].astype(np.int64),
                              "mapping": prepared["mapping"].astype(np.int64)})
        choices, _ = select_sample(candidates[0], score["descriptors"][0], score["lengths"][0],
                                  score["costs"][0], score["tails"][0], score["capacity"][0])
        selected = run("select", {"paths": paths, "words": words, "groups": groups,
                                  "choices": choices[None].astype(np.int64)})
        nt, nf = int(selected["maskN"].sum()), int(mask_t.sum())
        if nt <= 0 or nf <= 0 or any(int(c) <= 0 for c in choices):
            raise ValueError("TiFA 候选选择丢词或零音素")
        aligned = run("model", {"spectrogram": spec["spectrogram"],
                                "tokens": selected["best_tokens"].astype(np.int64),
                                "maskT": mask_t, "maskN": selected["maskN"]})
        sim = aligned["similarities"][:, :nf, :nt].astype(np.float32)
        if not np.isfinite(sim).all():
            raise ValueError("TiFA 相似度包含非有限值")
        spans = decode_alignment_flat(sim, np.array([nf], np.int64), np.array([nt], np.int64),
            selected["best_groups"][0][None, :nt], skip_penalty=.5)[0, :nt]
        # 上游 _build_word_list 会为缺失音素补 1ms；v3先拒绝，不能靠补值闭合。
        if (spans[:, 1] <= spans[:, 0]).any() or (spans[1:, 0] < spans[:-1, 1]).any():
            raise ValueError("tifa_unreached_phoneme: Viterbi 未抵达每个完整音素")
        raw_words = selected["best_words"][0, :nt]
        if set(map(int, raw_words)) != set(range(1, len(texts) + 1)):
            raise ValueError("TiFA 整词索引不完整")
        token_sim = [float(sim[0, a:b, i].mean()) for i, (a, b) in enumerate(spans)]
        mean_sim = float(np.mean(token_sim))
        if mean_sim < o["min_tifa_similarity"]:
            raise ValueError(f"tifa_low_alignment_proxy: {mean_sim:.6g}")
        wl, display = _build_word_list(spans, selected["best_tokens"][0, :nt], raw_words,
            selected["best_groups"][0, :nt], choices, lexicon, texts, model.vocabulary,
            language, model.timestep, duration)
        serialized, phones, cursor = [], [], 0.
        source_token_cursor = 0
        for w in wl:
            ps = []
            for ph in w.phonemes:
                a, b = float(ph.start), min(duration, float(ph.end))
                if a < cursor - 1e-7 or b <= a:
                    raise ValueError("TiFA 原始音素越界或重叠")
                if a > cursor + 1e-7:
                    phones.append(_event(cursor, a, "SP", word_index=-1))
                source_word, source_group, source_token = -1, -1, -1
                if w.text not in SILENCE:
                    if source_token_cursor >= nt:
                        raise ValueError("TiFA构词超出原始音素序列")
                    source_token = source_token_cursor
                    source_word = int(raw_words[source_token_cursor]) - 1
                    source_group = int(selected["best_groups"][0, source_token_cursor])
                    source_token_cursor += 1
                e = _event(a, b, str(ph.text), word_index=len(serialized),
                           source_word_index=source_word, source_group_index=source_group, source_token_index=source_token)
                phones.append(e)
                ps.append({**e, "phone_index": len(phones) - 1})
                cursor = b
            if not ps:
                # SP 单词由上游 add_SP 构建；它可能不携带 phonemes，显式按测得缺口补。
                if w.text not in SILENCE:
                    raise ValueError("TiFA 词不带音素")
                continue
            serialized.append({"text": str(w.text), "start": ps[0]["start"], "end": ps[-1]["end"], "phones": ps})
        if source_token_cursor != nt:
            raise ValueError("TiFA构词丢失原始音素/多音节关联")
        if cursor < duration:
            phones.append(_event(cursor, duration, "SP", word_index=-1))
        validate_events(phones, duration, kind="phone")
        if not any(p["label"] not in SILENCE for p in phones):
            raise ValueError("zero_lexical_phonemes: 不接受全静音标签")
        return {"real_model_inference": True, "words": serialized, "phone_events": phones,
                "display": display, "g2p_words": texts, "selected_candidates": choices.tolist(),
                "token_count": nt, "viterbi_executed": True, "graphs": counts,
                "providers": {name: s.get_providers() for name, s in model.sessions.items()},
                "confidence": {"kind": "proxy_tifa_alignment_similarity", "calibrated": False,
                               "value": mean_sim, "per_token": token_sim, "phoneme_coverage": 1.},
                "units": vowel_units(serialized, duration, language), "kashi_g2p": kashi_evidence}

    def game(self, wave, sr, alignment):
        """五图离散 notes；scores 按 MIDI 半音保存，绝不用于置信筛选。"""
        from preprocessing.vocal2midi_primary.inference.game.onnx_runtime import GameOnnxModel
        o = self.options
        if self.game_model is None:
            self.game_model = GameOnnxModel(Path(o["game_model_dir"]), requested_device=o["device"])
        model = self.game_model
        y = resample(wave, sr, model.samplerate)
        # 用薄包装仅记录真实 session.run 完成的次数；结果与输入均不修改。
        counts = {name: 0 for name in model._sessions}
        originals = dict(model._sessions)

        class ObservedSession:
            def __init__(self, name, session):
                self.name, self.session = name, session
            def run(self, *args, **kwargs):
                result = self.session.run(*args, **kwargs)
                counts[self.name] += 1
                return result

        try:
            model._sessions = {n: ObservedSession(n, s) for n, s in originals.items()}
            result = model.infer_batch(waveforms=y[None], durations=np.array([len(wave) / sr], np.float32),
                known_durations=np.array([[u["end"] - u["start"] for u in alignment["units"]]], np.float32),
                boundary_threshold=o["game_boundary_threshold"], boundary_radius=o["game_boundary_radius"],
                score_threshold=o["game_estimator_threshold"], language=0, ts=o["game_steps"])[0]
        finally:
            model._sessions = originals
        durations, presence, midi = result
        if not len(durations) or not np.isfinite(durations).all() or not np.isfinite(midi).all() or (durations <= 0).any():
            raise ValueError("GAME 无有效离散音符或出现非有限值")
        duration = len(wave) / sr
        delta = duration - float(np.sum(durations, dtype=np.float64))
        if abs(delta) > model.timestep + 1e-6:
            raise ValueError("GAME 音符时轴与录音不闭合")
        # 原图用float32累计10ms帧时长；先恢复整数帧边界，防止跨词的浮点微缺口累加。
        raw_boundaries = np.cumsum(durations, dtype=np.float64)
        boundaries = np.rint(raw_boundaries / model.timestep) * model.timestep
        if len(boundaries) > 1 and np.max(np.abs(boundaries[:-1] - raw_boundaries[:-1])) > 1e-5:
            raise ValueError("GAME 内部边界不在声明的10ms网格")
        boundaries[-1] = duration  # 仅真实尾采样允许偏离完整10ms网格。
        durations = np.diff(np.concatenate(([0.], boundaries)))
        notes, cursor = [], 0.
        for d, active, pitch in zip(durations, presence, midi):
            if d <= 0 or (active and not 0 <= pitch <= 127):
                raise ValueError("GAME 非法音符时长或 MIDI 范围")
            notes.append(_event(cursor, cursor + float(d), "note" if active else "rest",
                midi=float(pitch) if active else None, rest=not bool(active)))
            cursor += float(d)
        validate_events(notes, duration, kind="raw_game_note")
        if not any(not n["rest"] for n in notes):
            raise ValueError("GAME 全部为 rest，不能制作假歌词音符")
        if not all(v > 0 for v in counts.values()):
            raise ValueError("GAME 存在未实际执行的图")
        return {"real_model_inference": True, "note_events": notes, "graphs": counts,
                "providers": {n: s.get_providers() for n, s in originals.items()},
                "score_semantics": "midi_semitones_not_confidence", "tail_grid_correction_s": delta}


def _event(start, end, label, **extra):
    return {"start": float(start), "end": float(end), "duration": float(end - start), "label": label, **extra}


def vowel_units(words, duration, language):
    """按测得元音起拍分割词/多音节；辅音仍在独立 phone_events 保留原位置。"""
    from preprocessing.vocal2midi_primary.inference.API.game_api import _is_singable_phone
    syllables = []
    lexical = [(i, w) for i, w in enumerate(words) if w["text"] not in SILENCE]
    for wi, word in lexical:
        vowels = [p for p in word["phones"] if _is_singable_phone(p["label"], language)]
        if not vowels:
            raise ValueError(f"word_without_vowel: {word['text']}")
        if language != "en":
            vowels = vowels[:1]
        for vi, ph in enumerate(vowels):
            syllables.append({"start": ph["start"], "word_end": word["end"], "word_index": wi,
                              "vowel_phone_index": ph["phone_index"], "lyric": word["text"] if vi == 0 else "+",
                              "syllable_index": vi, "source_word_index": ph.get("source_word_index", wi),
                              "source_group_index": ph.get("source_group_index", -1)})
    if not syllables:
        raise ValueError("无元音起拍，不允许退回无关联音符")
    units, cursor = [], 0.
    for i, item in enumerate(syllables):
        start = item["start"]
        if start < cursor - 1e-7:
            raise ValueError("元音起拍乱序")
        if start > cursor + 1e-7:
            units.append(_event(cursor, start, "rest", word_index=-1, vowel_phone_index=-1, lyric=""))
        end = item["word_end"]
        if i + 1 < len(syllables):
            nxt = syllables[i + 1]
            # 无SP/AP隔断时，后一个词的字头允许落在上一个音符末尾。
            a, b = item["word_index"], nxt["word_index"]
            interrupted = any(w["text"] in SILENCE for w in words[a + 1:b])
            if a == b or not interrupted:
                end = nxt["start"]
        units.append(_event(start, end, "syllable", **{k: v for k, v in item.items() if k not in ("start", "word_end")}))
        cursor = end
    if cursor < duration:
        units.append(_event(cursor, duration, "rest", word_index=-1, vowel_phone_index=-1, lyric=""))
    validate_events(units, duration, kind="vowel_units")
    return units


def align_word_notes(alignment, game, duration, *, onset_tolerance=.035):
    """复用 primary 单调词音 DP，保留多音节与 melisma 的真实 slur 关系。"""
    from preprocessing.vocal2midi_primary.inference.game.alignment_utils import align_notes_to_words
    import librosa
    units, raw_notes = alignment["units"], game["note_events"]
    names = ["rest" if n["rest"] else librosa.midi_to_note(n["midi"], unicode=False, cents=True) for n in raw_notes]
    labels, durations, slurs = align_notes_to_words(
        [u["duration"] for u in units], [int(u["label"] != "rest") for u in units], names,
        [n["duration"] for n in raw_notes], tol=0., apply_word_uv=True, assign_by_onset=False)
    if not labels or not (len(labels) == len(durations) == len(slurs)):
        raise ValueError("word_note_alignment: 词音符关系不完整")
    notes, cursor, ui = [], 0., 0
    for label, d, slur in zip(labels, durations, slurs):
        if d <= 0:
            raise ValueError("word_note_alignment: 不接受零长占位音符")
        while ui + 1 < len(units) and cursor >= units[ui]["end"] - 1e-7:
            ui += 1
        unit = units[ui]
        end = cursor + float(d)
        if end > unit["end"] + 1e-6:
            raise ValueError("word_note_alignment: 音符横跨尚未声明的词/音节")
        rest = label == "rest"
        note = _event(cursor, end, label, rest=rest,
            midi=None if rest else float(librosa.note_to_midi(label, round_midi=False)),
            slur=int(slur), unit_index=ui, word_index=unit["word_index"],
            vowel_phone_index=unit["vowel_phone_index"], source_word_index=unit.get("source_word_index", -1),
            source_group_index=unit.get("source_group_index", -1), lyric=unit["lyric"] if slur == 0 else "-")
        notes.append(note)
        cursor = end
    validate_events(notes, duration, kind="aligned_note")
    onset_errors = []
    for i, u in enumerate(units):
        if u["label"] == "rest":
            continue
        ns = [n for n in notes if n["unit_index"] == i and not n["rest"]]
        if not ns:
            raise ValueError(f"word_note_alignment: 元音单元{i}缺少有声音符")
        error = abs(ns[0]["start"] - u["start"])
        if error > onset_tolerance:
            raise ValueError(f"word_note_alignment: 元音起拍偏移{error:.6g}秒")
        onset_errors.append(error)
    return {"note_events": notes, "phone_events": alignment["phone_events"], "words": alignment["words"],
            "units": units, "vowel_onset_errors_s": onset_errors, "monotonic": True, "closed": True,
            "slur_semantics": "0_new_syllable_1_melisma_plus_marks_later_english_syllable"}
