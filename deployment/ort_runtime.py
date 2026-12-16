"""独立ORT解释器可加载的严格会话工具；不导入torch、不更换provider兜底。"""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np

from deployment.contracts import (INTERFACE, relative_path, safe_member, read_json,
    validate_manifest, verify_files, validate_external_data)


def load_package(path, task=None, *, exact_contract=True):
    import onnx
    directory=relative_path(path)
    manifest=validate_manifest(read_json(safe_member(directory,'manifest.json')),task,
                               exact_contract=exact_contract)
    graph_path=verify_files(directory,manifest)
    graph=onnx.load(str(graph_path),load_external_data=False)
    validate_external_data(directory,graph,manifest['files'])
    metadata={item.key:item.value for item in graph.metadata_props}
    if metadata.get('chaosinger.performance_sha256') != manifest.get('performance_sha256'):
        raise ValueError('图内演唱层与声库清单不匹配')
    # 图本身必须在真实导出时携带同一组音素元数据，JSON重标无法替代新图导出。
    import json
    expected = {'tables_sha256': manifest['tables_sha256'], 'vocab_size': str(manifest['vocab_size']),
        'global_phonemes': json.dumps(manifest['global_phonemes'], ensure_ascii=False),
        'merged_phoneme_groups': json.dumps(manifest['merged_phoneme_groups'], ensure_ascii=False)}
    if any(metadata.get('chaosinger.' + key) != value for key, value in expected.items()):
        raise ValueError('ONNX真实图词表metadata与manifest不一致或来自旧包')
    if (metadata.get('chaosinger.interface')!=INTERFACE
            or metadata.get('chaosinger.contract_revision')!='3'
            or metadata.get('chaosinger.source_filter_revision')!='3'
            or metadata.get('chaosinger.state_contract_sha256')!=manifest['state_contract_sha256']):
        raise ValueError('ONNX真实图metadata与v3部署合同不相符')
    if [value.name for value in graph.graph.input]!=manifest['inputs'] or [value.name for value in graph.graph.output]!=manifest['outputs']:
        raise ValueError('ONNX真实输入输出与manifest不相符')
    # 必须按路径检查；不把>2GB ModelProto传给checker或SerializeToString。
    onnx.checker.check_model(str(graph_path),full_check=True)
    from deployment.voicebank_config import verify_voicebank_config
    verify_voicebank_config(directory,manifest)
    return directory,manifest,graph_path


def create_session(graph_path, *, provider='cpu', profile_prefix=None):
    """CUDA不允许整会话回落；CPU元数据仅在运行后经过逐节点profile审计后接受。"""
    import onnxruntime as ort
    if provider not in ('cpu','cuda'):
        raise ValueError('ORT provider只允许cpu/cuda')
    settings=ort.SessionOptions()
    settings.intra_op_num_threads=2
    settings.inter_op_num_threads=1
    settings.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if os.environ.get('CHAOSINGER_V3_ORT_VERBOSE')=='1':
        settings.log_severity_level=0
        settings.log_verbosity_level=1
    if profile_prefix is not None:
        prefix=relative_path(profile_prefix,output=True)
        prefix.parent.mkdir(parents=True,exist_ok=True)
        settings.enable_profiling=True
        settings.profile_file_prefix=str(prefix)
    if provider=='cuda':
        # preload_dlls实际在有CUDA13依赖的env-ort内执行；主torch环境不伪造provider。
        ort.preload_dlls()
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('当前解释器没有CUDAExecutionProvider，拒绝CPU fallback')
        providers=[('CUDAExecutionProvider',{'arena_extend_strategy':'kSameAsRequested',
            'cudnn_conv_algo_search':'HEURISTIC','cudnn_conv_use_max_workspace':'0','use_tf32':'0'})]
    else:
        providers=['CPUExecutionProvider']
    session=ort.InferenceSession(str(graph_path),sess_options=settings,providers=providers)
    session.disable_fallback()
    if provider=='cuda' and 'CUDAExecutionProvider' not in session.get_providers():
        raise RuntimeError('真实会话未启用CUDA，禁止替换provider')
    return session


def _metadata_nodes(graph_path):
    """只证明Shape派生的元数据计算；小浮点常量自身不能被当成模型数据的豁免。"""
    import math
    import onnx
    graph=onnx.load(str(graph_path),load_external_data=False).graph
    allowed={'Gather','Unsqueeze','Concat','Add','Div','Mul','Cast','Slice','Equal','Sqrt','Reshape','Where'}
    nodes={}
    def visit(graph,outer_constants=frozenset(),outer_values=frozenset()):
        constants=set(outer_constants)
        values=set(outer_values)
        for tensor in graph.initializer:
            if math.prod(tensor.dims)<=64 and len(tensor.dims)<=1:
                constants.add(tensor.name)
        for node in graph.node:
            if node.op_type=='Constant':
                for attribute in node.attribute:
                    if attribute.HasField('t') and math.prod(attribute.t.dims)<=64 and len(attribute.t.dims)<=1:
                        constants.update(node.output)
            if node.op_type=='Shape':
                values.update(node.output)
                nodes[node.name]=('Shape',True)
            elif node.op_type=='ConstantOfShape' and node.input[0] in values:
                # 实测Expand的-1占位修复链会从shape创建整数填充值，仍不读取模型数值。
                import onnx
                integer_fill=any(attribute.HasField('t') and attribute.t.data_type in
                    (onnx.TensorProto.INT64,onnx.TensorProto.INT32,onnx.TensorProto.BOOL)
                    for attribute in node.attribute)
                if integer_fill:
                    values.update(node.output)
            elif node.op_type in allowed:
                inputs=[name for name in node.input if name]
                # 至少一个非字面量输入必须由Shape得到，防止将浮点头/偏置归入元数据。
                if (inputs and all(name in constants or name in values for name in inputs)
                        and any(name in values for name in inputs)):
                    values.update(node.output)
                    nodes[node.name]=(node.op_type,True)
            for attribute in node.attribute:
                if attribute.HasField('g'):
                    visit(attribute.g,constants,values)
                for child in attribute.graphs:
                    visit(child,constants,values)
    visit(graph)
    return nodes


def inspect_cuda_profile(path, graph_path):
    """逐项审计真实CPU节点op/dtype/shape，并用原图证明它仅依赖Shape元数据。

    仅根据Gather/Div之类算子名称放行会隐藏浮点模型回退，所以必须同时满足
    来源证明和实际张量几何；矩阵、卷积、激活和浮点Gather一律不获豁免。
    """
    import math
    events=read_json(path)
    kernels=[event for event in events if event.get('cat')=='Node'
             and event.get('name','').endswith('_kernel_time')]
    cuda=[event for event in kernels if event.get('args',{}).get('provider')=='CUDAExecutionProvider']
    cpu=[event for event in kernels if event.get('args',{}).get('provider')=='CPUExecutionProvider']
    if not cuda:
        raise RuntimeError('profile没有真实CUDA计算节点，不能声称GPU验收通过')
    proof=_metadata_nodes(graph_path)
    audit=[]
    rejected=[]
    seen=set()
    for event in cpu:
        arguments=event['args']
        name=event['name'].removesuffix('_kernel_time')
        operation=arguments.get('op_name')
        inputs=arguments.get('input_type_shape',[])
        outputs=arguments.get('output_type_shape',[])
        certified=proof.get(name)==(operation,True)
        def small_metadata(entries):
            if not isinstance(entries,list) or not entries:
                return False
            for entry in entries:
                if not isinstance(entry,dict) or len(entry)!=1:
                    return False
                dtype,shape=next(iter(entry.items()))
                if not isinstance(shape,list) or any(type(size) is not int or size<0 for size in shape):
                    return False
                if dtype not in ('int64','int32','bool','float','double'):
                    return False
                if len(shape)>1 or math.prod(shape)>64:
                    return False
                if dtype in ('float','double') and math.prod(shape)>8:
                    return False
            return True
        # Shape本身可以读取大浮点激活的尺寸；它不能读取激活的数值。
        accepted=certified and small_metadata(outputs) and (operation=='Shape' or small_metadata(inputs))
        if operation=='Gather' and inputs and any(dtype not in ('int64','int32') for dtype in inputs[0]):
            accepted=False
        record={'name':name,'op':operation,'inputs':inputs,'outputs':outputs,
                'classification':'shape_metadata' if accepted else 'cpu_compute'}
        signature=str(record)
        if signature not in seen:
            audit.append(record)
            seen.add(signature)
        if not accepted:
            rejected.append(record)
    if rejected:
        raise RuntimeError('profile发现未认证CPU数学节点：'+str(rejected[:8]))
    return {'cuda_nodes':len(cuda),'cpu_metadata_nodes':len(cpu),'cpu_compute_nodes':0,
        'cuda_operators':sorted({event.get('args',{}).get('op_name','') for event in cuda}),
        'cpu_metadata_audit':audit}


def validate_feed(session, values):
    """在ORT前验证类型和固定维度；不广播、不悄悄转换旧19维状态。"""
    dtypes={'tensor(float)':np.dtype('float32'),'tensor(double)':np.dtype('float64'),
            'tensor(int64)':np.dtype('int64'),'tensor(bool)':np.dtype('bool')}
    feed={}
    for entry in session.get_inputs():
        value=values.get(entry.name)
        if not isinstance(value,np.ndarray) or value.dtype!=dtypes.get(entry.type):
            raise ValueError(f'{entry.name}需要真实ORT声明的numpy类型{entry.type}')
        if value.ndim!=len(entry.shape) or any(isinstance(size,int) and actual!=size
                for actual,size in zip(value.shape,entry.shape,strict=True)):
            raise ValueError(f'{entry.name}形状与图接口不符')
        if not np.isfinite(value).all():
            raise ValueError(f'{entry.name}不能包含NaN/Inf')
        feed[entry.name]=np.ascontiguousarray(value)
    return feed
