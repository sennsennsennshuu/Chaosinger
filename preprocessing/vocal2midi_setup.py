"""固定 llama.cpp b9453 的项目内可复现 bootstrap；不下载或更换 ASR 模型。

Windows 校验官方 release digest 后部署 CPU DLL。Linux 仅从同 tag 构建共享库，
运行库仅写显式 work 目录或固定 checkpoints/vocal2midi2/llama_runtime；
下载包、源码检出和构建仍留在 work；不写系统、原始 data 或其他 checkpoints。
只有用户/部署显式运行本入口才联网，模型推理与预检均不自动安装。
"""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from uuid import uuid4

from preprocessing.auto_label_contract import (relative_path, canonical, sha256_file, UPSTREAM_COMMIT)

TAG = "b9453"
CUDA_COMMIT = "48b88c3b0057fcf1171f8d62ff9f6b10de27a11e"


# 只有该目录是运行库归位的特例；不能把整个 checkpoints 开放为输出目录。
CHECKPOINT_RUNTIME = Path("checkpoints/vocal2midi2/llama_runtime")


def _reject_runtime_links(path):
    """逐级检查未解析的路径，拒绝软链接、悬空链接和 Windows 目录联接。"""
    path = Path(path)
    # 先检查祖先，再检查子项，避免通过已存在的链接访问项目外目录。
    for current in (*reversed(path.parents), path):
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"运行库路径不允许软链接或 junction: {current}")


def _runtime_target(value):
    """保留公共合同的项目根校验，只为固定运行库目录增加受限写入例外。"""
    target = relative_path(value)
    # 不接受先穿越再归一化的路径，也拒绝 Windows 文件流与尾部别名。
    if any(part == ".." or ":" in part or part.endswith((" ", ".")) for part in target.parts):
        raise ValueError(f"运行库路径不允许路径穿越或别名: {value}")
    if target != CHECKPOINT_RUNTIME and not target.is_relative_to(Path("work")):
        raise ValueError(f"运行库仅允许 work 或 {CHECKPOINT_RUNTIME.as_posix()}: {value}")
    _reject_runtime_links(target)
    if target != CHECKPOINT_RUNTIME:
        relative_path(target, output=True)
    return target


def _atomic_runtime_bytes(path, data):
    """仅向校验过的运行库目录原子发布文件，不放宽公共 atomic_json 的写域。"""
    path = Path(path)
    _runtime_target(path.parent)
    _reject_runtime_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # 下载或构建期间路径可能发生变化，发布前必须重新验证。
        _runtime_target(path.parent)
        _reject_runtime_links(path)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_runtime(runtime_dir, *, build_jobs=1, cuda_arch=None):
    # 无卡实例通常有独立的小内存配额；可见CPU核数不能作为编译并行度依据。
    # 单任务可避免cc1plus被OOM杀死；显式--build-jobs可在资源充足时提速。
    if type(build_jobs) is not int or build_jobs < 1:
        raise ValueError("build_jobs 必须为正整数")
    target = _runtime_target(runtime_dir)
    if cuda_arch is not None:
        if sys.platform != "linux" or type(cuda_arch) is not int or cuda_arch < 75:
            raise ValueError("cuda_arch 仅支持 Linux CUDA 计算能力整数，如 120")
        if target == CHECKPOINT_RUNTIME:
            raise ValueError("CUDA 解码库需使用独立的 work 目录，保留原 CPU 运行库")
        if (target / "runtime_manifest.json").exists():
            previous = json.loads((target / "runtime_manifest.json").read_bytes())
            if previous.get("backend") != "cuda":
                raise ValueError("不能覆盖现有 CPU 运行库")
    elif (target / "libggml-cuda.so").exists():
        raise ValueError("不能在 CUDA 运行库目录中混装 CPU 构建")
    # 归位仅影响最终运行库；下载和构建不得落进冻结模型所在的 checkpoints。
    workspace = target.parent if target.is_relative_to(Path("work")) else Path("work/vocal2midi_runtime")
    workspace = _runtime_target(target if workspace == Path(".") else workspace)
    # CPU 和 CUDA 的 CMake 缓存必须分离，否则缓存中的架构会污染下次构建。
    build_name = f"llama.cpp-{TAG}-build" + (f"-cuda{cuda_arch}" if cuda_arch else "")
    for name in (f"llama-{TAG}-bin-win-cpu-x64.zip", f"llama.cpp-{TAG}", build_name):
        _reject_runtime_links(workspace / name)
    if target.is_dir():
        for path in target.iterdir():
            _reject_runtime_links(path)
    target.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    source = {}
    if sys.platform == "win32":
        name = f"llama-{TAG}-bin-win-cpu-x64.zip"
        api = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{TAG}"
        req = urllib.request.Request(api, headers={"User-Agent": "Chaosinger-v3-local-runtime"})
        with urllib.request.urlopen(req, timeout=60) as f:
            release = json.load(f)
        asset = next(a for a in release["assets"] if a["name"] == name)
        archive = workspace / name
        _reject_runtime_links(archive)
        # 既有压缩包仍逐字节复核，不靠文件名/大小确认其身份。
        if not archive.is_file():
            urllib.request.urlretrieve(asset["browser_download_url"], archive)
        actual = sha256_file(archive)
        if asset.get("digest") != "sha256:" + actual:
            raise ValueError("官方 b9453 release SHA 不匹配或没有可验证摘要")
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if not member.filename.endswith(".dll"):
                    continue
                if (Path(member.filename).name != member.filename
                        or PureWindowsPath(member.filename).name != member.filename
                        or ":" in member.filename):
                    raise ValueError("运行库压缩包存在目录穿越或非预期布局")
                p = target / member.filename
                data = z.read(member)
                # 安装为同目录原子替换，已有相同库可安全重跑。
                _atomic_runtime_bytes(p, data)
        source = {"url": asset["browser_download_url"], "archive_sha256": actual}
        mandatory = ("llama.dll", "ggml.dll", "ggml-base.dll")
    elif sys.platform.startswith("linux"):
        for command in ("git", "cmake"):
            if shutil.which(command) is None:
                raise RuntimeError(f"Linux b9453 CPU 构建需要 {command} 与 C/C++ 编译器；未静默换运行库")
        checkout, build = workspace / f"llama.cpp-{TAG}", workspace / build_name
        if not checkout.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG,
                "https://github.com/ggml-org/llama.cpp.git", checkout.as_posix()], check=True, cwd=Path.cwd())
        commit = subprocess.check_output(["git", "-C", checkout.as_posix(), "rev-parse", "HEAD"], cwd=Path.cwd(), text=True).strip()
        tag_commit = subprocess.check_output(["git", "-C", checkout.as_posix(), "rev-parse", TAG + "^{commit}"], cwd=Path.cwd(), text=True).strip()
        if commit != tag_commit or (cuda_arch and commit != CUDA_COMMIT):
            raise ValueError("Linux 检出不等于 b9453 tag")
        flags = ["-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF", "-DGGML_CUDA_GRAPHS=ON",
                 f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}-real"] if cuda_arch else ["-DGGML_CUDA=OFF"]
        subprocess.run(["cmake", "-S", checkout.as_posix(), "-B", build.as_posix(),
            *flags, "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_COMMON=OFF",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=OFF",
            "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_APP=OFF", "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN"], check=True, cwd=Path.cwd())
        # b9453 的统一命令行 app 在关闭 common/examples 时会缺 build-info.h。
        # 自动标注只消费共享库；显式构建 llama 目标及其依赖，不能误编无关 app。
        subprocess.run(["cmake", "--build", build.as_posix(), "--target", "llama", "--config", "Release", "-j", str(build_jobs)],
                       check=True, cwd=Path.cwd())
        for p in (build / "bin").glob("*.so*"):
            if p.name.startswith(("libllama", "libggml")):
                _atomic_runtime_bytes(target / p.name, p.read_bytes())
        source = {"repository": "https://github.com/ggml-org/llama.cpp.git", "tag": TAG, "commit": commit}
        mandatory = ("libllama.so", "libggml.so", "libggml-base.so")
        if cuda_arch:
            mandatory += ("libggml-cuda.so", "libggml-cpu.so")
            source["cuda_arch"] = cuda_arch
    else:
        raise RuntimeError("本 bootstrap 仅支持 Windows x64 / Linux；不冒充未验证的平台支持")
    _runtime_target(target)
    for path in target.iterdir():
        _reject_runtime_links(path)
    for name in mandatory:
        if not (target / name).is_file():
            raise FileNotFoundError(target / name)
    libraries = {p.name: sha256_file(p) for p in sorted(target.iterdir()) if p.is_file() and (p.suffix == ".dll" or ".so" in p.name)}
    manifest = {"schema_version": 3, "llama_cpp_tag": TAG, "platform": sys.platform,
                "backend": "cuda" if cuda_arch else "cpu", "upstream_vocal2midi_commit": UPSTREAM_COMMIT,
                "source": source, "library_files": libraries, "verification": "build_or_official_release_digest"}
    _atomic_runtime_bytes(target / "runtime_manifest.json", canonical(manifest) + b"\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", required=True, help="显式项目相对运行库目录：work/... 或 checkpoints/vocal2midi2/llama_runtime")
    parser.add_argument("--build-jobs", type=int, default=1, help="Linux共享库编译并行度；无卡环境默认1避免OOM")
    parser.add_argument("--cuda-arch", type=int, help="Linux 实例的计算能力，如 120；默认构建 CPU 库")
    args = parser.parse_args()
    receipt = prepare_runtime(args.runtime_dir, build_jobs=args.build_jobs, cuda_arch=args.cuda_arch)
    print(json.dumps({"llama_cpp_tag": TAG, "runtime_dir": args.runtime_dir, "libraries": len(receipt["library_files"])}, ensure_ascii=False))
