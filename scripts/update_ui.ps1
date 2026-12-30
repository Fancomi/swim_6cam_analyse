<#
独立隔离的软件更新窗口启动器（仿 lidar_projects/tools/light_update）。

把 swim_cos.exe 临时拷贝到系统 TEMP 私有目录后再启动 `update ui`：
  - 彻底脱离交付包目录，安装更新时绝不锁住包内 swim_cos.exe / swim_analyse.exe 或脚本；
  - 独立于主看板进程运行，主看板安全停机与替换期间更新窗口持续留在屏幕上显示进度；
  - 安装成功并确认新版看板重启就绪后自动关闭窗口，退出时顺手清理临时副本。
#>
param(
    [int]$Port = 8080,
    [switch]$NoBrowser,
    [string]$ReadyFile = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $root 'swim_cos.exe') -PathType Leaf)) {
    $root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
}
$root = [IO.Path]::GetFullPath($root)
$cosSrc = Join-Path $root 'swim_cos.exe'
if (-not (Test-Path -LiteralPath $cosSrc -PathType Leaf)) {
    throw "缺少 swim_cos.exe，无法打开独立更新窗口。"
}

$hostDir = Join-Path ([IO.Path]::GetTempPath()) ('swim-upd-host-' + [guid]::NewGuid().ToString('N').Substring(0, 12))
[void](New-Item -ItemType Directory -Path $hostDir -Force)
$cosTmp = Join-Path $hostDir 'swim_cos.exe'

try {
    Copy-Item -LiteralPath $cosSrc -Destination $cosTmp -Force
    $uiArgs = @('update', 'ui', '--package-dir', $root, '--service-port', [string]$Port)
    if ($NoBrowser) { $uiArgs += '--no-browser' }
    if ($ReadyFile) { $uiArgs += @('--ready-file', $ReadyFile) }
    & $cosTmp @uiArgs
    exit $LASTEXITCODE
} finally {
    for ($i = 0; $i -lt 6; $i++) {
        try {
            if (Test-Path -LiteralPath $hostDir) {
                Remove-Item -LiteralPath $hostDir -Recurse -Force -ErrorAction Stop
            }
            break
        } catch {
            Start-Sleep -Milliseconds 150
        }
    }
}
