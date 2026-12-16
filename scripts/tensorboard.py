"""启动按所选 run 隐藏空 Scalar 卡片的 TensorBoard，原始事件与安装包保持不变。"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from collections.abc import Callable
from functools import wraps


PATCH_VERSION = 'chaosinger-selected-run-scalars-v1'
PREVIEW_PATCH_VERSION = 'chaosinger-preview-sample-groups-v1'
# 只匹配 Scalars 的实际方法，不修改被 Images、Audio 等页面共用的分组函数。
# 编译后的变量名在 2.20/2.21 中不同，因此只允许这两个位置使用标识符匹配。
_SCALAR_PREFIX = re.compile(
    r'(_updateCategories\(\)\{var t=this\._runToTagInfo,'
    r'r=this\._selectedRuns,n=this\._tagFilter;let i,o=n,a='
    r'[\w$]+\.mapValues\(t,s=>Object\.keys\(s\)\);i=[\w$]+\(a,r,o\),)'
    r'(?=i\.forEach\(s=>\{s\.items=s\.items\.map\(l=>\(\{tag:l\.tag,)'
)
_FILTER = (
    f'/*{PATCH_VERSION}*/'
    'i=i.map(s=>({...s,items:s.items.filter(l=>l.runs.length>0)}))'
    '.filter(s=>s.items.length>0),'
)
_SCRIPT_REFERENCE = re.compile(
    r'(<script\b[^>]*\bsrc=["\']index\.js\?_file_hash=)[0-9a-f]+(["\'])'
)
_MEDIA_PREFIXES = (
    ('audio', 'o', re.compile(
        r'(get _categories\(\)\{var t=this\._runToTagInfo,r=this\._selectedRuns,n=this\._tagFilter;'
        r'let i=[\w$]+\.mapValues\(t,l=>Object\.keys\(l\)\),o=[\w$]+\(i,r,n\);'
        r'function a\(l\)\{let c=t\[l\.run\]\[l\.tag\]\.samples;return [\w$]+\.range\(c\)'
        r'\.map\(u=>Object\.assign\(\{\},l,\{sample:u,totalSamples:c\}\)\)\})'
        r'(?=return o\.map\(l=>Object\.assign\(\{\},l,\{items:)')),
    ('images', 'a', re.compile(
        r'(get _categories\(\)\{var t=this\._runToTagInfo,r=this\._selectedRuns,n=this\._tagFilter,'
        r'i=this\._categoriesDomReady;let o=[\w$]+\.mapValues\(t,c=>Object\.keys\(c\)\),'
        r'a=[\w$]+\(o,r,n\);function s\(c\)\{let u=t\[c\.run\]\[c\.tag\]\.samples;'
        r'return [\w$]+\.range\(u\)\.map\(h=>Object\.assign\(\{\},c,\{sample:h,ofSamples:u\}\)\)\})'
        r'(?=return a\.map\(c=>Object\.assign\(\{\},c,\{items:)')),
)


def preview_sample_groups(script: str) -> str:
    """只调整Audio/Images各自的分组，保持原tag、请求及媒体内容不变。

    每个preview/sample编号成为独立折叠组。早期独立GT只有在同run对应
    aux/diff/gt三路齐全后才隐藏；搜索结果归入样本组，避免再显示一份副本。
    其它媒体标签、run选择和Scalars分组沿用原版。
    """
    if script.count(PREVIEW_PATCH_VERSION) == 2:
        return script
    if PREVIEW_PATCH_VERSION in script:
        raise RuntimeError('TensorBoard媒体分组补丁不完整，未发布资产')
    prefix = re.findall(r'\.PREFIX_GROUP=(\d+)\]', script)
    search = re.findall(r'\.SEARCH_RESULTS=(\d+)\]', script)
    if len(prefix) != 1 or len(search) != 1:
        raise RuntimeError('不支持当前TensorBoard媒体类别定义，未修改事件')
    # 输入和输出都是新数组/新类别对象；原元信息与run/tag身份不做改写。
    helper = r'''(function(cats){
      const match=tag=>/^((?:finetune\/)?preview\/sample_\d+)\//.exec(tag);
      const key=item=>item.run+"\u0000"+item.tag;
      const found=cats.find(c=>c.metadata.type===__SEARCH__);
      const wanted=n?new Set((found?found.items:[]).map(key)):null;
      const output=[];
      for(const category of cats){
        let rows=category.items.filter(item=>{
          if(__KIND__!=="audio")return true;
          const old=/^gt_(\d+)$/.exec(item.tag);
          if(!old)return true;
          const start="preview/sample_"+old[1].padStart(2,"0")+"/";
          const info=t[item.run]||{};
          return !["aux","diff","gt"].every(name=>Object.hasOwn(info,start+name));
        });
        if(category.metadata.type===__SEARCH__){
          rows=rows.filter(item=>!match(item.tag));
        }else if(category.metadata.type===__PREFIX__&&["preview","finetune"].includes(category.name)){
          const groups=new Map();
          const other=[];
          for(const item of rows){
            const name=match(item.tag);
            if(!name){other.push(item);continue;}
            if(wanted&&!wanted.has(key(item)))continue;
            if(!groups.has(name[1]))groups.set(name[1],[]);
            groups.get(name[1]).push(item);
          }
          for(const [name,items]of groups){
            if(__KIND__==="audio"){
              const rank={aux:0,diff:1,gt:2};
              items.sort((a,b)=>(rank[a.tag.split("/").pop()]??3)-(rank[b.tag.split("/").pop()]??3));
            }
            output.push({...category,name,items});
          }
          rows=other;
        }
        if(rows.length)output.push({...category,items:rows});
      }
      return output;
    })(__RESULT__);'''
    helper = ''.join(line.strip() for line in helper.splitlines())
    for kind, result, pattern in _MEDIA_PREFIXES:
        if len(pattern.findall(script)) != 1:
            raise RuntimeError(f'不支持当前TensorBoard {kind}分组方法，未发布不完整资产')
        addition = (f'/*{PREVIEW_PATCH_VERSION}*/{result}=' + helper
                    .replace('__SEARCH__', search[0]).replace('__PREFIX__', prefix[0])
                    .replace('__KIND__', json.dumps(kind)).replace('__RESULT__', result))
        script = pattern.sub(lambda match: match[1] + addition, script)
    return script


def patch_assets(payload: bytes) -> tuple[bytes, dict]:
    """仅替换内存副本中的 Scalar 方法和脚本缓存摘要。

    未选 run 的标签会被原版分组器建为空卡。先移除这些 item，再移除空组，
    保留原版搜索、顺序、组元信息及实际有数据的 series。零值曲线也保留。
    源码结构未知时明确失败，避免升级后误改其它方法或悄悄退回空卡行为。
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        original_js = source.read('index.js')
        original_html = source.read('index.html')
        script = original_js.decode('utf-8')
        old_sha = hashlib.sha256(original_js).hexdigest()
        scalar_patched = script.count(_FILTER) == 1 and script.count(PATCH_VERSION) == 1
        if scalar_patched and script.count(PREVIEW_PATCH_VERSION) == 2:
            return payload, {
                'patch': PATCH_VERSION, 'already_patched': True,
                'original_js_sha256': old_sha, 'served_js_sha256': old_sha,
                'changed_entries': [],
            }
        if not scalar_patched and (PATCH_VERSION in script or len(_SCALAR_PREFIX.findall(script)) != 1):
            raise RuntimeError('不支持当前 TensorBoard Scalars 前端结构，未修改安装包或事件')
        if not scalar_patched:
            script = _SCALAR_PREFIX.sub(lambda match: match[1] + _FILTER, script)
        script = preview_sample_groups(script)
        served_js = script.encode('utf-8')
        new_sha = hashlib.sha256(served_js).hexdigest()
        html, count = _SCRIPT_REFERENCE.subn(
            lambda match: match[1] + new_sha[:8] + match[2],
            original_html.decode('utf-8'),
        )
        if count != 1:
            raise RuntimeError('TensorBoard 脚本引用不唯一，未发布不完整前端')
        result = io.BytesIO()
        with zipfile.ZipFile(result, 'w') as destination:
            destination.comment = source.comment
            for entry in source.infolist():
                content = source.read(entry.filename)
                if entry.filename == 'index.js':
                    content = served_js
                elif entry.filename == 'index.html':
                    content = html.encode('utf-8')
                # 复用原 ZipInfo，保留原资产路径、压缩方式及许可证等全部内容。
                destination.writestr(entry, content)
    return result.getvalue(), {
        'patch': PATCH_VERSION, 'already_patched': False,
        'original_js_sha256': old_sha, 'served_js_sha256': new_sha,
        'changed_entries': ['index.js', 'index.html'],
    }


def selected_run_assets(
    source_provider: Callable[[], object],
) -> tuple[Callable[[], io.BytesIO], dict]:
    """构建官方资产提供器的内存副本，源环境无需打补丁或备份。"""
    with source_provider() as source:
        payload, report = patch_assets(source.read())
    return lambda: io.BytesIO(payload), report


def live_reader_arguments(argv):
    """异步回填默认读取全部活跃事件文件，防止较旧节点遮掉新媒体。

    Rust fast loader 在本项目同run多writer/乱序回填中实测丢失较新显示点；
    保留官方 Python 多文件读取与恢复 purge，显式用户参数仍优先。
    """
    arguments = list(argv)
    for name, value in (('load_fast', 'false'), ('reload_multifile', 'true')):
        flag = '--' + name
        if not any(item == flag or item.startswith(flag + '=') for item in arguments[1:]):
            arguments.append(flag + '=' + value)
    return arguments


def step_ordered_scalar_reader(reader):
    """按训练步数稳定排序读取副本，避免异步验证回填把折线连回旧步数。

    原始事件、真实时间戳、数值及同一步的重复点全部保留；只改变提供给
    前端的点序，使平滑在训练时间轴上计算。不能原地排序共享读取结果，
    否则其它请求和后端缓存可能被一次图表读取意外修改。
    """
    if getattr(reader, '_chaosinger_step_ordered', False) is True:
        return reader

    @wraps(reader)
    def ordered(*args, **kwargs):
        result = reader(*args, **kwargs)
        return {
            run: {tag: sorted(points, key=lambda point: point.step)
                  for tag, points in tags.items()}
            for run, tags in result.items()
        }

    ordered._chaosinger_step_ordered = True
    return ordered


def task_tensorboard(**kwargs):
    """只包装当前服务的本地读取器，原生累加器继续按各自的阶段处理恢复。"""
    from tensorboard import program
    from training.tensorboard_runs import TaskDataProvider

    class TaskTensorBoard(program.TensorBoard):
        def _make_data_provider(self):
            provider, multiplexer = super()._make_data_provider()
            # 用户显式选择外部服务或快速读取器时，遵从官方后端的原生布局。
            if multiplexer is not None:
                provider = TaskDataProvider(multiplexer, self.flags.logdir or self.flags.logdir_spec)
                provider.read_scalars = step_ordered_scalar_reader(provider.read_scalars)
            return provider, multiplexer

    return TaskTensorBoard(**kwargs)


def main() -> None:
    """沿用官方命令参数、插件及服务器，仅提供经过守卫的前端资产。"""
    from absl import app
    from tensorboard import assets, default, main_lib
    from tensorboard.plugins import base_plugin

    main_lib.global_init()
    original = assets.get_default_assets_zip_provider()
    if original is None:
        raise RuntimeError('当前环境缺少 TensorBoard 官方前端资产')
    provider, report = selected_run_assets(original)
    print(json.dumps(report, ensure_ascii=False), file=sys.stderr, flush=True)
    tensorboard = task_tensorboard(
        plugins=default.get_plugins(), assets_zip_provider=provider,
    )
    try:
        app.run(tensorboard.main, argv=live_reader_arguments(sys.argv), flags_parser=tensorboard.configure)
    except base_plugin.FlagsError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
