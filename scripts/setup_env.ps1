# Windows PowerShell5.1入口：只在当前v3真实目录创建/修复环境。
param([string]$PythonPath='./runtime/python315/python.exe')
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
if((Get-Location).Path -ne $projectRoot){throw '请从v3项目根目录执行。'}
if(!(Test-Path -LiteralPath $PythonPath -PathType Leaf)){throw '缺少指定的实际Python解释器。'}
& $PythonPath -B -m scripts.setup_env --python $PythonPath
if($LASTEXITCODE -ne 0){throw 'v3环境安装或门禁失败；保留诊断，不启动训练。'}
