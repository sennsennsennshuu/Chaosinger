"""跨解释器ORT数值门禁：相同序列化输入与torch输出，不依赖第二份torch安装。"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np

from deployment.contracts import (INTERFACE, read_json, relative_path, safe_member, sha256_file)
from deployment.ort_runtime import create_session, inspect_cuda_profile, load_package, validate_feed


def validate_reference(package_path, output_path, *, provider='cpu'):
    """CUDA模式必须同时满足禁止fallback、数值一致、profile真实CUDA kernel。"""
    output=relative_path(output_path,output=True)
    if output.suffix!='.json':
        raise ValueError('验收报告必须为artifacts内.json')
    directory,manifest,graph_path=load_package(package_path,exact_contract=False)
    reference=read_json(safe_member(directory,'torch_reference.json'))
    if (reference.get('schema_version')!=3 or reference.get('interface')!=INTERFACE
            or reference.get('graph_sha256')!=manifest['files'][manifest['model']]
            or reference.get('state_contract_sha256')!=manifest['state_contract_sha256']):
        raise ValueError('参考输出未绑定同一个v3图和状态合同')
    arrays_path=safe_member(directory,reference['arrays'])
    if sha256_file(arrays_path)!=reference.get('arrays_sha256'):
        raise ValueError('参考输入输出数组SHA256不符')
    prefix=(output.parent/(output.stem+'.'+uuid4().hex)).relative_to(Path(__file__).resolve().parents[1]).as_posix()
    session=create_session(graph_path,provider=provider,profile_prefix=prefix if provider=='cuda' else None)
    checks=[]
    profile=None
    try:
        with np.load(arrays_path,allow_pickle=False) as arrays:
            for index,geometry in enumerate(reference['cases']):
                supplied={name:arrays[f'case{index}/input/{name}'] for name in manifest['inputs']}
                actual=session.run(manifest['outputs'],validate_feed(session,supplied))
                errors={}
                for name,observed in zip(manifest['outputs'],actual,strict=True):
                    expected=arrays[f'case{index}/output/{name}']
                    if observed.shape!=expected.shape or observed.dtype!=expected.dtype or not np.isfinite(observed).all():
                        raise RuntimeError(f'{name}形状/类型/有限值不一致')
                    if observed.dtype.kind in 'biu':
                        np.testing.assert_array_equal(observed,expected,err_msg=name)
                        errors[name]=0.
                    else:
                        np.testing.assert_allclose(observed,expected,atol=reference['atol'],rtol=reference['rtol'],err_msg=name)
                        errors[name]=float(np.max(np.abs(observed-expected),initial=0.))
                checks.append({**geometry,'max_absolute_error':errors})
        if provider=='cuda':
            profile=session.end_profiling()
            profile_summary=inspect_cuda_profile(profile,graph_path)
        else:
            profile_summary=None
    finally:
        # 失败时也结束profiler，保留诊断证据；不得误写success报告。
        if provider=='cuda' and profile is None:
            session.end_profiling()
        del session
    report={'schema_version':3,'interface':INTERFACE,'provider':provider,'success':True,
        'manifest_sha256':sha256_file(directory/'manifest.json'),
        'parameter_count':manifest['parameter_count'],'production_architecture':manifest['production_architecture'],
        'atol':reference['atol'],'rtol':reference['rtol'],'cases':checks,'profile':profile_summary,
        'profile_path':None if profile is None else Path(profile).relative_to(Path(__file__).resolve().parents[1]).as_posix()}
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name('.'+output.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        os.replace(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description='v3跨解释器ORT验真，CUDA严格拒绝fallback')
    parser.add_argument('--package',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--provider',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args(argv)
    print(json.dumps(validate_reference(args.package,args.output,provider=args.provider),ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
