# 在项目根目录执行：.\scripts\setup_env.ps1。安装始终写入项目真实 env。
param([string]$PythonPath = '.\runtime\python315\python.exe')
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$v2ProjectRoot = Split-Path -Parent $PSScriptRoot
if ((Get-Location).Path -ne $v2ProjectRoot) {
    throw '请先进入项目根目录，再执行 .\scripts\setup_env.ps1。'
}
# 公开仓库不附本机编译的运行库。先校验清单中的相对 wheel 路径，
# 避免创建环境或安装一半后，才发现当前 CPython ABI 没有对应安装文件。
# 不改写唯一依赖清单，也不静默换成其它 Python/运行库版本。
$v2LocalWheels = @(Get-Content -LiteralPath '.\requirements.txt' -Encoding utf8 |
    Where-Object { $_ -match '^\./runtime/.+\.whl$' })
foreach ($v2LocalWheel in $v2LocalWheels) {
    if (-not (Test-Path -LiteralPath $v2LocalWheel -PathType Leaf)) {
        throw ('缺少匹配 CPython 3.15 的本地运行库安装文件：' + $v2LocalWheel +
            '。公开仓库不附二进制运行库；请按 README 准备/构建后重试，未开始安装。')
    }
}
# 官方 Torch wheel 的目标是标准 CPython 3.15 / Windows x64；先检查再创建或改动环境。
# 不把不兼容解释器的安装失败伪装成依赖问题，也不自动切换 Python 版本。
# Python 源码内部只使用单引号，使 Windows PowerShell 5.1 的原生命令传参也能保留引号。
$v2CheckInterpreter = "import platform,struct,sys,sysconfig; assert sys.implementation.name == 'cpython' and sys.version_info[:2] == (3,15) and sys.platform == 'win32' and struct.calcsize('P') == 8 and platform.machine().upper() in ('AMD64','X86_64') and not sysconfig.get_config_var('Py_GIL_DISABLED'), '需要标准 CPython 3.15 / Windows x64（非自由线程版本）'"
if (-not (Test-Path -LiteralPath '.\env\Scripts\python.exe')) {
    if (-not (Test-Path -LiteralPath $PythonPath)) { throw '未找到 Python 3.15；用 -PythonPath 指定相对解释器路径。' }
    & $PythonPath -c $v2CheckInterpreter
    if ($LASTEXITCODE -ne 0) { throw 'Python 版本不符合当前已验证依赖契约。' }
    & $PythonPath -m venv '.\env'
    if ($LASTEXITCODE -ne 0) { throw '创建 env 失败。' }
}
& '.\env\Scripts\python.exe' -c $v2CheckInterpreter
if ($LASTEXITCODE -ne 0) { throw '已有 env 版本不匹配；不会自动删除用户环境。' }
New-Item -ItemType Directory -Path '.\.cache' -Force | Out-Null
$v2Mirrors = @('https://pypi.tuna.tsinghua.edu.cn/simple', 'https://mirrors.aliyun.com/pypi/simple/', 'https://pypi.org/simple')
$v2Installed = $false
foreach ($v2Mirror in $v2Mirrors) {
    Write-Host ('使用依赖源：' + $v2Mirror)
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        # 每次只选择一个普通依赖源；Torch 的官方直链和摘要由唯一清单固定。
        # 明确 copy，安装结果不依赖缓存硬链接；缓存也保留在本项目内。
        uv pip install --python '.\env\Scripts\python.exe' --index-url $v2Mirror --index-strategy first-index --link-mode copy --only-binary :all: --strict --cache-dir '.\.cache\uv' -r '.\requirements.txt'
    } else {
        & '.\env\Scripts\python.exe' -m pip install --only-binary :all: --cache-dir '.\.cache\pip' --index-url $v2Mirror -r '.\requirements.txt'
    }
    if ($LASTEXITCODE -eq 0) { $v2Installed = $true; break }
}
if (-not $v2Installed) { throw '清华、阿里云及 PyPI 依赖安装均失败；保留 env 与诊断，不会静默切换 Python 版本。' }
& '.\env\Scripts\python.exe' -m pip check
if ($LASTEXITCODE -ne 0) { throw '依赖一致性检查失败。' }
& '.\env\Scripts\python.exe' -m scripts.doctor
if ($LASTEXITCODE -ne 0) { throw '环境/声码器规格检查失败。' }
