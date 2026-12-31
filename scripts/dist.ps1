<#
打交付包。两级，对应「第一次拷过去」与「之后每次更新」：

  scripts\dist.bat            全能包  dist\swim_analyse\         约 3.0 GB
  scripts\dist.bat inc        增量包  dist\swim_analyse_update\  约 0.5 MB
  scripts\dist.bat rebase     把「目标机手上是哪一份」更新为当前全能包
  scripts\dist.bat zip        顺手压一个同名 .zip
  powershell -File scripts\dist.ps1 -Out D:\x    换输出位置

平常双击 scripts\dist.bat 即可（它先跑 build.bat 再调本脚本）。本脚本用
PowerShell 而非 bash：交付链路只在 Windows 上跑，不该拖上 Git Bash 这个依赖
（cmd 调起的 bash 是非登录 shell，连 dirname/md5sum 都找不到）。

**全能包 = 目标机零安装**：exe、全部运行期 DLL、CUDA 运行库、VC 运行库、
ffmpeg/ffprobe、预烘 engine、ONNX + TRT 构建资源、拼接查找表、三个双击入口。
目标机只需要 NVIDIA 卡 + 驱动 >= 550，别的什么都不用装。

带上 ONNX（133 MB）与 nvinfer_builder_resource（1.7 GB）是刻意的：engine 与
「GPU 架构 + TRT 版本」烘死，换代机器上预烘的那份用不了；带着这两样它能自己现烘
（几分钟，之后秒开），不必回来重新打包。要省这 1.8 GB 就 SWIM_DIST_LEAN=1，
代价是换架构即失效（trt_engine.cpp 会给出「请在本机重新构建后再打包」）。

**换代显卡分两件事，别混**：engine 靠上面的 ONNX 现烘解决；**我们自己的 CUDA
kernel 只能靠编进 exe 的 cubin**，ONNX 帮不上。所以 build.bat 默认按 89;120
（RTX40 + RTX50/Blackwell）双架构编译，本脚本用 cuobjdump 核一遍并写进 README.txt。

**增量包 = 基础件（每次必带）+ 变了的大件** + 一个 update.bat（拷进目标目录）。
基础件只有 exe、入口脚本与 README，合起来约 0.5 MB —— 改代码
只动这几个，不值得为省这点体积去赌「检测对不对」，所以一律带上，不做判断。
大件（DLL / ffmpeg / engine / ONNX / stitch.lut）按 dist\<名>.manifest 比 md5，
真变了才进包；有大件进包就说明该重打一次全能包，日志会点出来。

manifest 只在**第一次**全能包时写，之后要用 dist.bat rebase 才重写。它记的是
「目标机手上是哪一份」，而本地多打一次全能包并不等于拷过去了：旧实现每次全能包
都覆盖它，于是「打了全能包 #2 没部署、接着打增量」会把 #2 当基准，漏掉目标机其实
还缺的大件（现场表现为更新完仍是旧行为）。把全能包拷去部署之后再 rebase。
基准偏旧只会让增量多带几个大件，不会漏 —— 方向是安全的那一边。
#>
[CmdletBinding()]
param(
  [switch]$Inc,
  [switch]$Light,
  [switch]$Rebase,
  [switch]$Zip,
  [string]$Out,
  [string]$OtaCompatDepsSha
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# 本脚本在 scripts\ 下，但所有路径都以仓库根为基准
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
if (-not $Out) { $Out = Join-Path $Root 'dist\swim_analyse' }

$Bin      = Join-Path $Root 'cpp\build\Release'
$TrtLib   = if ($env:SWIM_TRT_LIB) { $env:SWIM_TRT_LIB }
            else { 'D:\WindowsProject\workspace\TRT\TensorRT-10.11.0.33\lib' }
$Lean     = $env:SWIM_DIST_LEAN -eq '1'
# 「目标机手上是哪一份」。全能包首次写，之后只有 -Rebase 会重写 —— 见文件头。
$Manifest = "$Out.manifest"

# 生成的文本文件（清单模板 / 入口 / README）先落到这里，再与拷贝的文件走同一条
# 「md5 -> 比清单 -> 入包」的路，增量包才能自动带上改过的入口脚本。
$Gen = Join-Path $env:TEMP ('swimdist_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $Gen -Force | Out-Null

function Remove-Gen { Remove-Item -LiteralPath $Gen -Recurse -Force -EA SilentlyContinue }
function Say ($m) { Write-Host "[dist] $m" -ForegroundColor Green }
function Die ($m) { Write-Host "[dist] $m" -ForegroundColor Red; Remove-Gen; exit 1 }

# ── 依赖定位 ────────────────────────────────────────────────────────────────
# 这三样都不在仓库里，得去系统里找。找不到就停 —— 少一个都会让目标机在启动瞬间
# 以 -1073741515（找不到 DLL）死掉，什么都不打印，是最难被现场描述清楚的故障。
function Find-First {   # 返回第一个存在的路径（支持通配），都不存在则 $null
  foreach ($p in $args) {
    if (-not $p) { continue }
    $hit = Get-Item -Path $p -EA SilentlyContinue | Select-Object -First 1
    if ($hit) { return $hit.FullName }
  }
  return $null
}

$cand = @()
if ($env:SWIM_CUDA_BIN) { $cand += Join-Path $env:SWIM_CUDA_BIN 'cudart64_12.dll' }
if ($env:CUDA_PATH)     { $cand += Join-Path $env:CUDA_PATH 'bin\cudart64_12.dll' }
$cand += 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*\bin\cudart64_12.dll'
$Cudart = Find-First @cand
if (-not $Cudart) { Die '找不到 cudart64_12.dll（装 CUDA Toolkit 12.x，或用 SWIM_CUDA_BIN= 指定其 bin 目录）' }

# 只带 exe 真正 import 的四个（dumpbin /dependents 核过），不整目录搬 VC143.CRT
$cand = @()
if ($env:SWIM_VCRT) { $cand += Join-Path $env:SWIM_VCRT 'msvcp140.dll' }
$cand += 'C:\Program Files\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT\msvcp140.dll'
$vcrt = Find-First @cand
if (-not $vcrt) { Die '找不到 VC 运行库 msvcp140.dll（用 SWIM_VCRT= 指定 Microsoft.VC143.CRT 目录）' }
$VcrtDir = Split-Path -Parent $vcrt

# ffmpeg/ffprobe：支持 SWIM_FFMPEG_BIN 指定，否则从 PATH 查找（winget 软链接 Copy-Item 会取真身）
$Ffmpeg = if ($env:SWIM_FFMPEG_BIN) { Find-First (Join-Path $env:SWIM_FFMPEG_BIN 'ffmpeg.exe') } else { $null }
if (-not $Ffmpeg) { $cmdFf = Get-Command ffmpeg.exe -EA SilentlyContinue; if ($cmdFf) { $Ffmpeg = $cmdFf.Source } }
$Ffprobe = if ($env:SWIM_FFMPEG_BIN) { Find-First (Join-Path $env:SWIM_FFMPEG_BIN 'ffprobe.exe') } else { $null }
if (-not $Ffprobe) { $cmdFp = Get-Command ffprobe.exe -EA SilentlyContinue; if ($cmdFp) { $Ffprobe = $cmdFp.Source } }
if (-not $Ffmpeg)  { Die 'PATH 里没有 ffmpeg（可设 SWIM_FFMPEG_BIN= 或 winget install Gyan.FFmpeg）' }
if (-not $Ffprobe) { Die 'PATH 里没有 ffprobe（同上）' }

if (-not (Test-Path -LiteralPath (Join-Path $Bin 'swim_analyse.exe'))) {
  Die "缺少 $Bin\swim_analyse.exe，先跑 scripts\build.bat"
}
if (-not (Test-Path -LiteralPath (Join-Path $Root 'cpp\models\stitch.lut'))) {
  Die '缺少 cpp\models\stitch.lut，先跑 scripts\build.bat'
}

# exe 里带了哪些 GPU 架构的机器码。engine 能靠包内 ONNX 在目标机现烘，**我们自己的
# CUDA kernel 不能** —— 它只有编进 exe 的那几档 cubin，缺了就退化成驱动 JIT 那份
# PTX（首次启动多等几十秒，且是没验证过的路径）。build.bat 默认 89;120 覆盖
# RTX40/50，这里只是拦住「用单架构构建目录打包」的情况，不改行为。
# 优先问 cuobjdump（查的是真二进制），没装 CUDA 工具链就退到 CMakeCache 的配置值。
$Arches = @()
if (Get-Command cuobjdump.exe -EA SilentlyContinue) {
  $Arches = (cuobjdump.exe --list-elf (Join-Path $Bin 'swim_analyse.exe') 2>$null |
             Select-String -Pattern 'sm_\d+a?' -AllMatches).Matches.Value | Sort-Object -Unique
}
if (-not $Arches) {
  $cache = Join-Path $Root 'cpp\build\CMakeCache.txt'
  if (Test-Path -LiteralPath $cache) {
    $line = Select-String -LiteralPath $cache -Pattern '^CMAKE_CUDA_ARCHITECTURES:.*=(.*)$' |
            Select-Object -First 1
    if ($line) { $Arches = $line.Matches[0].Groups[1].Value -split '[;, ]+' |
                           Where-Object { $_ } | ForEach-Object { "sm_$_" } }
  }
}
$missing = @('sm_89', 'sm_120') | Where-Object { $Arches -notcontains $_ }
# 按数字排序而不是字符串（否则 sm_120 排在 sm_89 前面，读起来像漏了低档）
$Arches = $Arches | Sort-Object { [int]($_ -replace '\D', '') }
if ($Arches -and $missing) {
  Say "警告：exe 只含 $($Arches -join ' ')，缺 $($missing -join ' ')"
  Say '     那些卡上只能靠驱动 JIT。要原生支持就 set SWIM_CUDA_ARCH=89;120 后重跑 build.bat'
}

# engine 的文件名带身份戳（sm/TRT/batch/精度/onnx 戳），包里统一改成裸名 ——
# 目标机的身份戳必然与本机不同（ONNX 的 mtime 变了），裸名才是它能认的那条路
# （见 trt_engine.cpp 的三种来源：身份戳名 / 裸名 / 现烘）。
function Get-Engine ($what) {   # detect|pose -> 最新那份的完整路径
  $hit = Get-ChildItem -Path (Join-Path $Root "cpp\models\$what.*.engine") -EA SilentlyContinue |
         Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if (-not $hit) { Die "缺少 $what 的 engine，先在本机跑一次分析让它构建（scripts\analyse.bat）" }
  return $hit.FullName
}

# ── 清单：先把「包里该有什么」列全，再决定拷哪些 ─────────────────────────────
# 一份清单同时喂全能包与增量包，两者对「包里该有什么」的理解不可能分叉。
# 顺手拿到的 md5 又当了拷贝校验：engine 有一百多兆，一次静默的坏拷贝会让目标机报
# 「反序列化失败 / 与本机架构不匹配」，把人引向完全错误的方向（实测踩过一次）。
#
# Base=$true 的是「基础件」：改代码就会变、又小（合起来 0.5 MB），增量包一律带上
# 不做 md5 判断 —— 判断本身才是风险源（基准偏了就静默漏更新），省的体积不值当。
# 其余是「大件」，按 manifest 比 md5，真变了才进包。
$Plan = New-Object Collections.ArrayList   # 每项：@{ Md5; Sha256; Rel; Src; Base }
function Get-Md5 ($p) { (Get-FileHash -LiteralPath $p -Algorithm MD5).Hash.ToLower() }
function Get-Sha256 ($p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() }
function Add-File ($src, $rel, [switch]$Base) {   # $rel 省略则取源的文件名
  if (-not $rel) { $rel = Split-Path -Leaf $src }
  if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { Die "清单里的文件不存在: $src" }
  $Plan.Add(@{ Md5 = (Get-Md5 $src); Sha256 = (Get-Sha256 $src); Rel = $rel; Src = $src; Base = [bool]$Base }) | Out-Null
}

Add-File (Join-Path $Bin 'swim_analyse.exe') -Base
$CosExe = Join-Path $Bin 'swim_cos.exe'
if (Test-Path -LiteralPath $CosExe) {
  Add-File $CosExe -Base
} else {
  Say '提示：未找到 swim_cos.exe（运行 cpp\tools\build_cos.py 编译后即可带入自动上传与在线更新）'
}
foreach ($opFile in @(
  @('scripts\live_schedule.bat',    'live_schedule.bat'),
  @('scripts\update_online.bat',    'update_online.bat'),
  @('scripts\live_schedule.ps1',    'scripts\live_schedule.ps1'),
  @('scripts\update_light.ps1',     'scripts\update_light.ps1'),
  @('scripts\update_ui.ps1',        'scripts\update_ui.ps1'),
  @('scripts\run_managed.ps1',      'scripts\run_managed.ps1'),
  @('scripts\_run_logs.ps1',        'scripts\_run_logs.ps1'),
  @('scripts\_managed_browser.ps1', 'scripts\_managed_browser.ps1')
)) {
  $srcOp = Join-Path $Root $opFile[0]
  if (Test-Path -LiteralPath $srcOp) { Add-File $srcOp $opFile[1] -Base }
}
Get-ChildItem -Path (Join-Path $Bin '*.dll') | ForEach-Object { Add-File $_.FullName }
foreach ($d in 'nvinfer_10.dll', 'nvonnxparser_10.dll') {
  $p = Join-Path $TrtLib $d
  if (-not (Test-Path -LiteralPath $p)) { Die "缺少 $p（用 SWIM_TRT_LIB= 指定 TRT 的 lib 目录）" }
  Add-File $p
}
Add-File $Cudart
foreach ($d in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll') {
  Add-File (Join-Path $VcrtDir $d)
}
Add-File $Ffmpeg  'ffmpeg.exe'
Add-File $Ffprobe 'ffprobe.exe'
# 若选中的 ffmpeg 为 shared 构建（如 third_party\ffmpeg\bin），需一并带上同目录的
# avdevice/avfilter/swscale 等运行期 DLL，避免交付包内 ffmpeg 报 -1073741515 缺库。
$FfDir = Split-Path -Parent $Ffmpeg
$HaveNames = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($pItem in $Plan) { [void]$HaveNames.Add($pItem.Rel) }
Get-ChildItem -LiteralPath $FfDir -Filter '*.dll' -File -EA SilentlyContinue | ForEach-Object {
  if (-not $HaveNames.Contains($_.Name)) {
    Add-File $_.FullName
    [void]$HaveNames.Add($_.Name)
  }
}
$DetectEngine = Get-Engine detect
Add-File $DetectEngine 'models\detect.engine'
$PoseEngine = Get-Engine pose
Add-File $PoseEngine 'models\pose.engine'
Add-File (Join-Path $Root 'cpp\models\stitch.lut')     'models\stitch.lut'

# Keep the ZCam setup logic in one source file.  The delivery copy is placed at
# the package root so it can be double-clicked next to cameras.txt and run_6cam.bat.
Add-File (Join-Path $Root 'scripts\zcam_setup.bat') 'zcam_setup.bat' -Base

# ONNX + 构建资源：让目标机在架构不符时能自己现烘 engine（见文件头的理由）
if ($Lean) {
  Say '精简模式：不带 ONNX 与 TRT 构建资源，换 GPU 架构即失效'
} else {
  foreach ($m in 'detect', 'pose') {
    Add-File (Join-Path $Root "cpp\models\$m.onnx") "models\$m.onnx"
  }
  $br = Join-Path $TrtLib 'nvinfer_builder_resource_10.dll'
  if (-not (Test-Path -LiteralPath $br)) { Die "缺少 $br（现烘 engine 要它；不想带就 SWIM_DIST_LEAN=1）" }
  Add-File $br
}

# ── 生成的文本文件 ──────────────────────────────────────────────────────────
# 两种编码，各有硬理由，别混（同 docs\windows.md 的约定）：
#   .txt 给人在记事本里改，含中文 -> UTF-8 带 BOM + CRLF（老记事本无 BOM 按 ANSI 解）
#   .bat 由 cmd.exe 解析        -> UTF-8 无 BOM + CRLF + 纯 ASCII（BOM 会被当成
#        第一条命令的一部分，中文按系统 ANSI 代码页解，换台机器就是乱码）
# 程序会剥掉 cameras.txt 首行的 BOM（见 stitch_source.cpp 的 uris_from_list）。
function Write-Text ($path, $text, $bom) {
  # 统一成 CRLF 并补上末行换行：这些文件要被 cmd.exe 解析或给人在记事本里改，
  # 缺末尾换行时最后一条命令在某些 cmd 版本下会被吞掉。
  $text = (($text -replace "`r`n", "`n").TrimEnd("`n") + "`n") -replace "`n", "`r`n"
  [IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding $bom))
}
function Write-Gen ($name, $text, $bom, [switch]$Base) {
  Write-Text (Join-Path $Gen $name) $text $bom
  Add-File (Join-Path $Gen $name) $name -Base:$Base
}

# 相机名必须与 stitch.lut 里的一致（由 configs\pool_mesh.json 的 meshes 顺序定），
# 用「相机=地址」而不是按行序：现场 IP 尾数与 mesh 顺序不同，按行序写迟早错位。
Write-Gen cameras.txt @'
# 六路 ZCam 相机清单。现场只改右边的 IP。
#
# 相机名（左边）不要改：它必须与 models/stitch.lut 里的一致，由泳池标定决定。
# 注释掉某一行 = 那台相机不接，画布上它的区域留黑（分批上线时用得上）。
#
# 相机侧要先配好：4K + 30fps（movfmt=4KP29.97）、h264。
# 用仓库的 scripts/cams.sh setup 下发，或手工：
#   curl "http://<ip>/ctrl/rec?action=stop"          # movfmt 在录制中只读
#   curl "http://<ip>/ctrl/set?movfmt=4KP29.97"
#   curl "http://<ip>/ctrl/stream_setting?index=stream0&venc=h264"
#   curl "http://<ip>/ctrl/get?k=movfmt"             # 回读校验，相机会静默拒绝

cam1=rtsp://192.168.3.101/live_stream
cam2=rtsp://192.168.3.102/live_stream
cam3=rtsp://192.168.3.103/live_stream
cam4=rtsp://192.168.3.104/live_stream
cam5=rtsp://192.168.3.105/live_stream
cam6=rtsp://192.168.3.106/live_stream
'@ $true

Write-Gen schedule.json @'
{
  "start": "07:00",
  "restart": "13:00",
  "stop": "22:00",
  "port": 8080,
  "bind": "127.0.0.1",
  "open_browser": true
}
'@ $false

# 三个入口只差四处：源的默认值、必需的模型文件、传 --input 还是 --cam-dir、
# 结果去哪（预览窗口 / 浏览器看板）。所以共同骨架（cd、绝对路径调 exe、shift
# 循环解析参数、退出码提示）由这里拼，差异靠参数传进去 —— 每份 .bat 各自完整
# 可读，但骨架只维护一份。
function Write-Launcher ($name, $head, $default, $need, $flag, $sink, $hint, [switch]$Managed) {
  # 只有 --cam-dir 要查源：它必须是一份清单文件，缺了就得把人指回 cameras.txt。
  # --input 的源可以是 rtsp:// 也可以是视频文件，交给 exe 自己判断。
  $srcCheck = if ($flag -eq '--cam-dir') { @'
if not exist "%SRC%" (
  echo [error] camera list not found: %SRC%
  echo         edit cameras.txt, or pass a list file as the first argument.
  goto :end
)

'@ } else { '' }
  $invokeLine = if ($Managed) {
    @"
if exist "%~dp0scripts\run_managed.ps1" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_managed.ps1" -ExePath "%EXE%" $flag "%SRC%" --models models $sink --show-fps --rot180%ARGS%
) else (
  "%EXE%" $flag "%SRC%" --models models $sink --auto-record --show-fps --rot180%ARGS%
)
"@
  } else {
    "`"%EXE%`" $flag `"%SRC%`" --models models $sink --show-fps --rot180%ARGS%"
  }
  $endPause = if ($Managed) {
    @"
:end
if "%RC%"=="0" goto :quit
if defined SWIM_NO_PAUSE goto :quit
echo.
echo Press any key to close...
pause >nul
:quit
"@
  } else {
    @"
:end
if defined SWIM_NO_PAUSE goto :quit
echo.
echo Press any key to close...
pause >nul
:quit
"@
  }
  Write-Gen $name @"
$head

setlocal
cd /d "%~dp0"
rem Call the exe by its full path, not by bare name: some environments set
rem NoDefaultCurrentDirectoryInExePath=1 (Git Bash does), and then cmd refuses
rem to search the current directory - the launcher would fail with 9009.
set "EXE=%~dp0swim_analyse.exe"
rem Bundled ffmpeg/ffprobe and CUDA runtime live right here, so prepend this
rem folder to PATH: the target machine needs nothing installed.
set "PATH=%~dp0;%PATH%"

rem Arg 1 is the source only when it is not a flag; the rest passes through.
rem Shift loop rather than %1..%9 so quoting survives and there is no 9-arg cap.
rem Two separate ifs, NOT `if defined A if not "%A:~0,1%"=="-"`: cmd expands the
rem whole line before running any of it, so ":~0,1" is applied even when A is
rem empty, expands to the bare text ~0,1 and eats the quotes - the line ends up
rem unbalanced and cmd aborts with "The syntax of the command is incorrect."
rem That is the no-argument path, i.e. exactly what a double-click does.
set "SRC="
set "ARGS="
set "A=%~1"
if not defined A goto :collect
if "%A:~0,1%"=="-" goto :collect
set "SRC=%~1"
shift
:collect
if "%~1"=="" goto :parsed
set "ARGS=%ARGS% %1"
shift
goto :collect
:parsed

if not defined SRC set "SRC=$default"

if not exist "%EXE%" (
  echo [error] swim_analyse.exe missing - is this the unpacked dist folder?
  goto :end
)
if not exist "$need" (
  echo [error] $need missing - incomplete package.
  goto :end
)
$srcCheck
echo.
echo   source : %SRC%
echo   $hint
echo.

rem The canvas is rendered rotated 180 degrees (the rig hangs upside down).
rem It costs nothing: the stitch kernel just writes each pixel to the mirrored
rem slot, and the single-camera path lets the decoder do it. Append
rem --no-rot180 to turn it off - later flags win over the ones set here.
$invokeLine
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [error] exited with code %RC% - see README.txt

$endPause
endlocal & exit /b %RC%
"@ $false -Base
}

Write-Launcher run_1cam.bat @'
@echo off
rem Local single-camera run: analyse ONE camera's raw 4K stream directly.
rem No stitching - the panorama needs all six. Use this to verify a camera,
rem the network, and the GPU pipeline before the full rig is up.
rem
rem   double-click                 use the URL below
rem   run_1cam.bat rtsp://1.2.3.4/live_stream    override it
rem   run_1cam.bat <file.mp4>      any video file works too
rem   run_1cam.bat --max-frames 300              flags pass through
rem   run_1cam.bat --no-rot180     render upright (180 rotation is the default)
rem
rem In the preview window: 1 = keypoints, 2 = boxes/labels, 3 = metre grid,
rem q/ESC = quit. Resize or maximize it freely - the picture is scaled to
rem fit and stays centred.
rem
rem Every frame runs detect + pose + tracking; nothing is replayed.
rem Decoding goes through the bundled ffmpeg (about 78 fps here).
rem
rem ASCII only on purpose: cmd.exe parses .bat with the system ANSI codepage.
rem Chinese notes are in README.txt.
'@ 'rtsp://192.168.1.199/live_stream' 'models\detect.engine' '--input' '--preview' `
   'press q or ESC on the preview window to stop'

Write-Launcher run_6cam.bat @'
@echo off
rem Production six-camera run: pull six 4K streams, stitch on the GPU, analyse.
rem Nothing touches the CPU between decode and inference.
rem
rem   double-click                 read cameras.txt, live preview window
rem   run_6cam.bat --json out.json      also write per-swimmer results
rem   run_6cam.bat --out out.mp4        also write an annotated video
rem   run_6cam.bat --fps 30        force the time axis to 30fps
rem   run_6cam.bat --ghost 0       stop holding boxes over detector misses
rem   run_6cam.bat --no-rot180     render upright (180 rotation is the default)
rem   run_6cam.bat <list.txt>      use a different camera list
rem
rem A box that the detector missed is held in place for 5 frames, drawn just
rem like a real one; held boxes never enter the counts or --json.
rem
rem The picture comes out rotated 180 degrees, which is how the rig is hung.
rem The rotation is free: it happens where the pixels are already being written
rem (stitch destination index / decoder filter), not in a second pass.
rem
rem In the preview window: 1 = keypoints, 2 = boxes/labels, 3 = metre grid,
rem q/ESC = quit. Toggles also apply to what --out writes. Resize or
rem maximize the window freely - the picture is scaled to fit and centred.
rem
rem Edit cameras.txt to match the venue's IPs. Camera names on the left must
rem stay as they are - they are tied to the pool calibration in stitch.lut.
rem Six 4K streams -> NVDEC -> GPU stitch -> detect + pose, about 38 fps.
rem
rem ASCII only on purpose: cmd.exe parses .bat with the system ANSI codepage.
rem Chinese notes are in README.txt.
'@ 'cameras.txt' 'models\stitch.lut' '--cam-dir' '--preview' `
   'press q or ESC on the preview window to stop'

Write-Launcher run_6cam_web.bat @'
@echo off
rem Production six-camera run, viewed in a browser instead of a window.
rem Same pipeline as run_6cam.bat: six 4K streams -> NVDEC -> GPU stitch ->
rem detect + pose. Only the output differs.
rem
rem   double-click                 read cameras.txt, open the dashboard
rem   run_6cam_web.bat --web-port 9000        serve on another port
rem   run_6cam_web.bat --web-bind 0.0.0.0     let other machines watch - READ BELOW
rem   run_6cam_web.bat --no-browser           do not open the browser
rem   run_6cam_web.bat --json out.json        also write per-swimmer results
rem   run_6cam_web.bat --no-rot180            render upright (180 is the default)
rem   run_6cam_web.bat <list.txt>             use a different camera list
rem
rem WARNING: the dashboard has NO password and NO encryption, so it listens on
rem 127.0.0.1 (this machine only) by default. --web-bind 0.0.0.0 puts the live
rem pool footage in front of everyone on the subnet. Only do that on a network
rem you control.
rem
rem The page has two layouts (both go fullscreen): panorama + venue stats, and
rem panorama + follow view + that swimmer's stats. Click a swimmer in the
rem panorama to follow them. Keypoints / analysis / pool grid are checkboxes,
rem drawn by the browser on top of the video, so toggling them costs nothing.
rem
rem Press Ctrl-C in this window to stop the server.
rem
rem ASCII only on purpose: cmd.exe parses .bat with the system ANSI codepage.
rem Chinese notes are in README.txt.
'@ 'cameras.txt' 'models\stitch.lut' '--cam-dir' '--web' `
   'opens a dedicated app window (close window = clean stop, single active page); auto-record + COS upload enabled' -Managed

$Arch = if ((Split-Path -Leaf $DetectEngine) -match '\.(sm\d+)-') { $Matches[1] } else { '未知架构' }
$ArchList = if ($Arches) { $Arches -join ' ' } else { '未探测' }
$Readme = @"
游泳动作分析 —— 交付包
========================

**目标机什么都不用装**（除了 NVIDIA 驱动）。CUDA 运行库、VC 运行库、ffmpeg
都在本目录里，入口脚本会把本目录加到 PATH。整个目录拷到哪都能跑，别拆散。

三个分析入口，双击即可：

  run_1cam.bat    单相机联调。直接分析一路 4K 原始画面，不拼接。
                  用来验相机、验网络、验这台机器的 GPU 链路。
  run_6cam.bat    六路上线。拉六路 4K，在 GPU 上拼成全景后分析，
                  中间不落文件、不回 CPU。结果显示在一个 OpenCV 窗口里。
  run_6cam_web.bat 同上，但结果显示在**浏览器看板**里（自动弹出）：全景画布 +
                  全场统计栏 + 点人跟随视角与个人统计。叠加层是复选框（全景与
                  跟随各一组），由浏览器重绘，勾选不占分析算力。
                  详见下面「浏览器看板」。

另有一个相机配置工具：

  zcam_setup.bat    一键把现场六台 ZCam 配成 3840x2160 / 29.97fps / H.264
                    主流。相机地址固定为 192.168.3.101-106。

上线前只需要改一个文件：**cameras.txt**，把右边的 IP 换成现场的。
左边的相机名不要动 —— 它与泳池标定（models/stitch.lut）绑定，改了会接缝错位。
某台相机还没接就注释掉那一行，画布上它的区域留黑，其余五路照常工作。

现场相机第一次接入或分辨率不对时，先双击 zcam_setup.bat；它会停止录制、设置
主流并逐台回读校验。设置完成后再双击 run_6cam_web.bat。

前置要求
--------
* NVIDIA 显卡，驱动 >= 550。就这一条。
* 支持的显卡代次：本包的 exe 编进了 $ArchList 的机器码
  （sm_89 = RTX 40 系，sm_120 = RTX 50 系 / Blackwell）。这两代开箱即用。
  更老的卡（30 系 sm_86 等）也能跑，但 CUDA kernel 要由驱动现场 JIT，
  首次启动多等几十秒。
* 换了显卡代次时 TensorRT engine 会自动重烘：包里预烘的那份是 $Arch，
  与本机不符时程序用包内的 ONNX 现场重建，**首次运行多花几分钟**，之后秒开。
  重烘的 engine 落在 models/ 下，带 sm/TRT 版本戳，不会覆盖原来那份。

相机侧配置（4K + 30fps）
------------------------
zcam_setup.bat 已把下面的动作按 192.168.3.101-106 逐台执行；需要手工排障时：

movfmt 决定主流的分辨率与帧率，**它在录制中是只读的** —— 查询会看到 "ro":1，
写入返回 code:-1 且不报原因。所以要先停录：

  curl "http://<ip>/ctrl/rec?action=stop"
  curl "http://<ip>/ctrl/set?movfmt=4KP29.97"
  curl "http://<ip>/ctrl/stream_setting?index=stream0&venc=h264"
  curl "http://<ip>/ctrl/get?k=movfmt"          回读校验，必须看到 4KP29.97

回读只说明相机认了；流里自报的帧率**可能仍是 59.94**（实测该字段跟不上 movfmt
切换）。时间轴按错帧率走会让速度整体翻倍，这时加 --fps 30 把它摆正 ——
它只改时间轴，不改解码。

RTSP 只有一个挂载点 rtsp://<ip>/live_stream，它给出的是相机当前 send_stream
选中的那一路（默认 Stream0，即 4K 主流）。同一台相机最多约 4 个并发会话。

常用参数
--------
  run_6cam.bat --json out.json      每个泳者的划水次数与末速
  run_6cam.bat --out out.mp4        标注视频（编码会吃掉一半帧率）
  run_6cam.bat --max-frames 300     只跑前 300 帧
  run_6cam.bat --preview-scale 0.4  预览窗口缩放比
  run_6cam.bat --fps 30             按 30fps 算时间轴（流报错帧率时用）
  run_6cam.bat --ghost 0            关掉丢检占位（默认停 5 帧，画法同真检出）
  run_6cam.bat --no-rot180          画面转回正向（三个入口默认都转 180°）
  run_6cam_web.bat --web-port 9000  看板换端口（默认 8080）
  run_6cam_web.bat --web-bind 0.0.0.0   允许别的机器看（无认证，看上面的告警）
  swim_analyse.exe --help           全部参数

画面为什么是转 180° 的
----------------------
机位是倒挂的，所以三个入口都默认加了 --rot180。这个旋转**不是后处理**：六路那条
路只是把拼接 kernel 的写入落点改成对角镜像（读写次数一模一样），单相机那条路交给
解码器的滤镜顺手做掉，两者都不多花一帧的时间、也不多占一块显存。画布尺寸不变，
相机顺序与标定都不受影响（检测本身非旋转等变，统计略有差异属正常）。临时想看正向就追加 --no-rot180 ——
后写的参数生效。

预览窗口的热键（焦点要在窗口上）
--------------------------------
  1     人体关键点（骨架）开关
  2     分析框与 编号/划水/速度 标签开关（编号见下面「运动员编号」）
  3     米制标尺网格开关（粗线=泳道分割线每 2.5 m，细线均分 0.5 m）
  q/ESC 退出

窗口可随意拖拽缩放或最大化：画面按窗口等比放到最大并居中，四周补黑边，
不会只占左上一角。--preview-scale 只决定初始窗口大小。

窗口里看到的就是 --out 写进 mp4 的：热键切换会同时作用于落盘。
想一开始就是某个状态，用 --no-kpts / --no-boxes / --grid。

浏览器看板（run_6cam_web.bat）
------------------------------
双击后自动弹出独立的 Chrome/Edge 应用窗口（不混入默认浏览器），并与后台服务双向绑定：
关掉看板窗口会自动优雅收尾录像并退出后台程序，关闭后台程序也会自动关闭看板窗口。
同一时刻只允许一个网页连接看板；若在别处新开页面，旧页面会被立即断开并显示锁屏提示。
页面分两种布局，都能全屏：

  全景          完整画布 + 上方全场统计栏（画布是扁的，统计放上面不挤画布）
  全景 + 个人   再加一块个人跟随视角与该运动员的个人统计（统计改到右侧）
  回放          直接回看已录制的原分辨率视频与逐帧对齐分析，支持拖动、倍速、逐帧进退与点人 5K 近景放大跟随（回放期间后台实时分析与录制不受影响）

**在画布上点一名运动员**就切到后者并开始跟随（框重叠时取面积最小的那个，
一般就是想点的人）。跟随视角纵向锁在他那一条泳道上（上下各多留半米），
横向做延迟跟随，所以既不会随检测框忽大忽小而变焦，也不会跟着抖。

顶栏有两组复选框（关键点 / 检测 / 分析 / 泳池网格），全景一组、跟随一组，各自独立：
两组都默认关掉「检测」（框线压在入水的手臂上会挡泳姿），跟随还默认关掉关键点，
只留分析标签与网格 —— 速度与划数还要读。「检测」是框本身，「分析」是那行
文字标签，两者分开控制。跟随视角里标签钉在左上角固定位置，不跟着检测框上下抖；
全景则贴各自的框沿，因为同一条道可能两个人并列游。
**正在跟随的那个人，在全景里骨架会亮一圈白光并加粗**，所以即使不开检测框也一眼
看得出锁定的是谁（他还会被画在最上层，不会被别人的骨架压住）。
它们对应窗口版的 1/2/3 热键，但**是浏览器自己画的**，不是把画好的像素传过来：
勾选与取消完全不影响分析帧率，多人同时看各自的叠加层勾选也互不干扰（跟随目标全局共享）。刻度口径与窗口版
同一份（粗线 = 分道绳每 2.5 m，细线均分 0.5 m），因为两边都取自同一处标定；
跟随视角里只画他这一道，每米一条刻度、每 5 米标米数，字号加大并换成橙黄
（青色混在水色里读不清），一划推进几米直接读得出来。

跟随那一组还多一个「自动接管」（默认开），作用是让跟随画面在有人游的时候永不空着：
刚切到「全景 + 个人」还没点过人时立刻跟上，正在跟的人游出画面或丢检超过 1.5 秒
就换人，落点都是「近 5 秒平均速度最快」的那个人，也就是统计栏里显示的那一位。
用平均速度而不是瞬时速度，是为了让读数与镜头都不闪。池里没人时它就等着，
有人下水约 3 秒后自动跟上。不想让它自己挑人就取消勾选（勾着时点空水面会被立刻
接管回来）。手工点人随时接管回来。

统计栏只报「此刻在场的人」：在场人数、平均速度、平均划频、平均每划距离、
近 5 秒平均速度最快者及其编号、八条泳道各自的当前占用。
个人栏标题就是他的编号，内容为划水次数、当前/平均/峰值速度、划频 spm、
在场时长、累计里程、每划距离、划水指数（均速 × 每划距离，同样速度下越大越省力）。

运动员编号
----------
界面上一律是「x 道 y 号」：网页写作「7 道 1 号」，窗口与落盘 mp4 因为字体没有中文
写作 L7-1（同一个号；站在池岸、不在任何泳道里的人显示「池岸」/ SIDE）。

道内的号是**占位式**，从 1 开始：
  * 有人退出腾出的号会被下一个入场的人补上（5 号退了，下一人就是 5 号）
  * 号全被占满才往后加（10 人占满，下一人是 11 号）
  * 短暂被水花挡住不会换号（保留约 1.5 秒），压着分道绳游也不会在两道之间跳
  * 同一人从一条道游到另一条道，会还掉旧道的号、在新道拿一个号

所有统计（速度、划水、里程、排名）都按程序内部的唯一编号算，与显示的号无关，
所以换道、补号都不会把两个人的数据串在一起。

几点现场须知：
* **无密码、无加密**，所以默认只监听本机。要在别的机器上看就加
  --web-bind 0.0.0.0（画面对同网段全部开放，只在自己可控的网络上这么做），
  然后在那台机器上访问 http://<本机IP>:8080/ 。
* 画面走 MJPEG、统计走 SSE，浏览器原生支持，不需要装插件。看的人多了也不会
  拖慢分析：网络跟不上时只会丢帧，绝不会把背压顶回推理流水线。
* 没人打开页面时，缩放与编码整个跳过，等于零开销；只看「全景」布局时跟随视角
  那一路也不编码。
* 全景流默认缩到 1280 宽再编码（--web-width 改），跟随视角原尺寸推。想更清就调大，
  代价是带宽与一点编码时间（在独立线程上，不占分析帧预算）。

怎么更新与定时运维
------------------
* 在线一键更新：双击 update_online.bat（或在浏览器看板右上角点「软件更新」），
  会弹出独立隔离的软件更新窗口（脱离主看板运行），自动检查云端最新兼容 Light 包、
  展示下载进度、安全停机保存录制、原子替换并自动重启新版看板；保留 cameras.txt、
  schedule.json 与 local_data\ 下全部录像。
* 每日自动开关时刻表：双击 live_schedule.bat 启用每日定时任务（默认 07:00 启动、
  13:00 优雅重启、22:00 停止；改时段请编辑 schedule.json 后重跑 live_schedule.bat）。
  查看状态：live_schedule.bat status；取消定时：live_schedule.bat disable。
* 自动录制与云端上传：run_6cam_web.bat 默认开启人数自动录制（现场 >=3 人自动开录，
  少于 3 人且持续超过 10 秒容错后自动收尾，录下原分辨率 H.264 干净画布与逐帧对齐分析），
  并在后台自动上传已完结会话到 COS（national-swimming-raw-1306404449/swimlane-topdown/）。
  如需临时关闭可追加 --no-auto-record 或 --no-upload。
* 离线增量更新：开发侧 scripts\dist.bat inc 出离线增量目录，整文件夹拷入双击 update.bat。

看不懂报错时
------------
"0xC0000135" / "-1073741515" / 启动即退，什么都不打印
    缺 DLL。本包自带了全部依赖，出现这个说明目录被拆散了或拷贝不完整
    —— 重新整目录拷一遍。

"[TRT] … 不可用（…），改用 ONNX 现烘"
    正常，换机器/换显卡后的第一次运行就这样，等几分钟。
    若紧跟着报"新烘的 engine 仍不可用"，才是真出了问题。

"预构建 engine … 不可用：…请在本机重新构建"
    只有精简包（SWIM_DIST_LEAN=1 打的）会这样，它不带 ONNX 无从重烘。
    找开发侧要一个全能包。

"9009" / "'swim_analyse.exe' 不是内部或外部命令"
    不该出现（入口用绝对路径调用）。若出现说明包被拆散了，exe 与 .bat 不同目录。

"读取失败(-138)，重试中"
    相机流断了或网络抖动。单次是正常的，持续出现要查网线与相机状态。

"直播流累计丢弃 N 帧"
    正常。这台机器追不上相机帧率时会丢旧帧保实时；N 持续暴涨说明该降负载。

性能参考（RTX 4080 Laptop）
---------------------------
  单相机直分析      约 78 fps
  六路现拼 + 分析   约 38 fps（瓶颈是 NVDEC，六路 4K 已把解码器跑满）
  加 --out 落盘     约 27~35 fps（libx264 与解码抢 CPU）
  开着浏览器看板    与不开基本同档（缩放与 JPEG 在独立线程上，发布侧只多一次
                    整帧 memcpy 约 1.4 ms）
"@
Write-Gen README.txt $Readme $true -Base

# ── 出包 ────────────────────────────────────────────────────────────────────
# 拷完逐字节复核。目标是 engine/lut 这些一百多兆的大文件：一次静默的坏拷贝在
# 目标机上表现为「反序列化失败」，跟「换了显卡架构」的症状一模一样（实测踩过）。
function Copy-Verified ($md5, $src, $dst) {
  $dir = Split-Path -Parent $dst
  if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
  Copy-Item -LiteralPath $src -Destination $dst -Force   # 会跟随 winget 的软链接取到真身
  $b = Get-Md5 $dst
  if ($b -ne $md5) { Die "拷贝校验失败: $src -> $dst（md5 $md5 vs $b，重跑一次）" }
}

# ── 依赖指纹与 Light 包清单（仿 lidar_projects）────────────────────────────
$PackagedUtc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss.fffZ', [Globalization.CultureInfo]::InvariantCulture)
$StampLocal  = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$ProtectedRel = @('cameras.txt', 'schedule.json')

$DepItems = @($Plan | Where-Object { -not $_.Base -and ($ProtectedRel -notcontains $_.Rel) } | Sort-Object Rel)
$DepLines = ($DepItems | ForEach-Object { "$($_.Sha256) $($_.Rel -replace '\\', '/')" }) -join "`n"
$ShaObj = [Security.Cryptography.SHA256]::Create()
try {
  $DepSha256 = [BitConverter]::ToString($ShaObj.ComputeHash([Text.Encoding]::UTF8.GetBytes($DepLines))).Replace('-', '').ToLowerInvariant()
} finally { $ShaObj.Dispose() }

$BinHashes = [ordered]@{}
foreach ($it in ($Plan | Where-Object { $_.Base -and $_.Rel -like '*.exe' } | Sort-Object Rel)) {
  $BinHashes[($it.Rel -replace '\\', '/')] = $it.Sha256
}
$LightItems = @($Plan | Where-Object { $_.Base } | Sort-Object Rel)

function Write-LightZip ($targetDir, [string]$CompatSha = '') {
  $lightStage = Join-Path $Gen 'light_stage'
  if (Test-Path -LiteralPath $lightStage) { Remove-Item -LiteralPath $lightStage -Recurse -Force }
  New-Item -ItemType Directory -Path $lightStage -Force | Out-Null
  $relList = @()
  foreach ($it in $LightItems) {
    $relUnix = $it.Rel -replace '\\', '/'
    $relList += $relUnix
    Copy-Verified $it.Md5 $it.Src (Join-Path $lightStage $it.Rel)
  }
  $reqSha = $DepSha256
  if ($CompatSha) {
    $reqSha = $CompatSha.ToLowerInvariant()
    $detOnnxSrc = Join-Path $Root 'cpp\models\detect.onnx'
    Copy-Verified (Get-Md5 $detOnnxSrc) $detOnnxSrc (Join-Path $lightStage 'model_updates\detect.onnx')
    $relList += 'model_updates/detect.onnx'
    Copy-Verified (Get-Md5 $DetectEngine) $DetectEngine (Join-Path $lightStage 'model_updates\detect_ota.engine')
    $relList += 'model_updates/detect_ota.engine'
    $poseOnnxSrc = Join-Path $Root 'cpp\models\pose.onnx'
    Copy-Verified (Get-Md5 $poseOnnxSrc) $poseOnnxSrc (Join-Path $lightStage 'model_updates\pose.onnx')
    $relList += 'model_updates/pose.onnx'
    Copy-Verified (Get-Md5 $PoseEngine) $PoseEngine (Join-Path $lightStage 'model_updates\pose_ota.engine')
    $relList += 'model_updates/pose_ota.engine'
  }
  $lightMeta = [ordered]@{
    schema        = 'swim-light-package-v1'
    mode          = 'light'
    sport         = 'swimming'
    kind          = 'live'
    packaged_utc  = $PackagedUtc
    requires      = [ordered]@{ schema = 'swim-package-dependencies-v1'; sha256 = $reqSha }
    binary_sha256 = $BinHashes
    files         = $relList
  }
  $lightJson = ($lightMeta | ConvertTo-Json -Depth 5)
  Write-Text (Join-Path $lightStage 'light-package.json') $lightJson $false

  New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
  $lightZip = Join-Path $targetDir "swim_analyse_light_$StampLocal.zip"
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  if (Test-Path -LiteralPath $lightZip) { Remove-Item -LiteralPath $lightZip -Force }
  [IO.Compression.ZipFile]::CreateFromDirectory($lightStage, $lightZip, [IO.Compression.CompressionLevel]::Optimal, $false)
  if (-not (Test-Path -LiteralPath $lightZip)) { Die "生成 Light 包失败: $lightZip" }
  Say "Light 轻量更新包：$lightZip  $(Show-Size $lightZip)（$($relList.Count) 个文件，依赖指纹 $reqSha）"
  return $lightZip
}

function Show-Size ($p) {   # 目录或文件的总字节 -> 人话
  $b = (Get-ChildItem -LiteralPath $p -Recurse -File | Measure-Object -Sum Length).Sum
  if (-not $b) { $b = (Get-Item -LiteralPath $p).Length }
  if ($b -ge 1GB) { '{0:N1} GB' -f ($b / 1GB) } else { '{0:N1} MB' -f ($b / 1MB) }
}

if ($Light) {
  $distParent = Split-Path -Parent $Out
  [void](Write-LightZip $distParent $OtaCompatDepsSha)
  Remove-Gen
  exit 0
}

if ($Inc) {
  $Out = "${Out}_update"
  if (-not (Test-Path -LiteralPath $Manifest)) {
    Die "找不到 $Manifest：先跑一次 scripts\dist.bat 出全能包（它建立这个基准）"
  }
}

# rebase 只重写基准，不出包。语义是「刚把全能包部署到目标机了」——
# 之后的增量就相对这一份算大件差异。刻意做成显式动作：本地多打几次全能包
# 并不等于部署过，让打包去猜就会静默漏更新（这正是旧实现的问题）。
if ($Rebase) {
  if (-not (Test-Path -LiteralPath $Manifest)) { Die "找不到 $Manifest：先跑一次 scripts\dist.bat" }
  Write-Text $Manifest (($Plan | ForEach-Object { "$($_.Md5) $($_.Rel)" }) -join "`n") $false
  Say "已把基准更新为当前全能包（$($Plan.Count) 个文件）。之后的增量只带基础件 + 变了的大件"
  Remove-Gen
  exit 0
}

Remove-Item -LiteralPath $Out -Recurse -Force -EA SilentlyContinue
New-Item -ItemType Directory -Path $Out -Force | Out-Null

# 增量包的取舍：基础件（exe + 入口 + README）无条件带；大件按整行
# 比对基准（md5 + 包内路径，避免「md5 同而路径不同」或反之被当成命中）。
$Have = if ($Inc) {
  [Collections.Generic.HashSet[string]] @(Get-Content -LiteralPath $Manifest)
} else { $null }
$n = 0
$bigs = New-Object Collections.ArrayList
foreach ($it in $Plan) {
  if ($Inc -and -not $it.Base) {
    if ($Have.Contains("$($it.Md5) $($it.Rel)")) { continue }
    if ($ProtectedRel -notcontains $it.Rel) { $bigs.Add($it.Rel) | Out-Null }
  }
  Copy-Verified $it.Md5 $it.Src (Join-Path $Out $it.Rel)
  $n++
}

if (-not $Inc) {
  # 写出 package-files.json（供一键在线更新与时刻表校验依赖指纹和版本）
  $fullMeta = [ordered]@{
    schema        = 'swim-full-package-v1'
    sport         = 'swimming'
    kind          = 'live'
    packaged_utc  = $PackagedUtc
    dependencies  = [ordered]@{ schema = 'swim-package-dependencies-v1'; sha256 = $DepSha256; count = $DepItems.Count }
    binary_sha256 = $BinHashes
    files         = @($Plan | ForEach-Object { $_.Rel -replace '\\', '/' } | Sort-Object)
  }
  Write-Text (Join-Path $Out 'package-files.json') ($fullMeta | ConvertTo-Json -Depth 5) $false

  # 隔离 PATH 实测包内 ffmpeg/ffprobe 自启动，彻底杜绝交付包缺 DLL（-1073741515）
  foreach ($toolName in 'ffmpeg.exe', 'ffprobe.exe') {
    $toolExe = Join-Path $Out $toolName
    $psiCheck = New-Object Diagnostics.ProcessStartInfo
    $psiCheck.FileName = $toolExe
    $psiCheck.Arguments = '-version'
    $psiCheck.WorkingDirectory = $Out
    $psiCheck.UseShellExecute = $false
    $psiCheck.RedirectStandardOutput = $true
    $psiCheck.RedirectStandardError = $true
    $psiCheck.EnvironmentVariables['PATH'] = "$Out;$env:SystemRoot\System32"
    $pCheck = [Diagnostics.Process]::Start($psiCheck)
    [void]$pCheck.StandardOutput.ReadToEnd()
    $errCheck = $pCheck.StandardError.ReadToEnd()
    $pCheck.WaitForExit()
    $rcCheck = $pCheck.ExitCode
    $pCheck.Dispose()
    if ($rcCheck -ne 0) {
      Die "交付包自检失败：$toolName 在隔离 PATH 下退出码 $rcCheck（$($errCheck.Trim())）"
    }
  }
  Say '自检通过：交付包内 ffmpeg.exe / ffprobe.exe 在隔离 PATH 下均可正常启动'

  # 基准只在第一次建立，之后要 dist.bat rebase 才动 —— 见文件头那段。
  if (Test-Path -LiteralPath $Manifest) {
    Say "基准保持不变（$(Split-Path -Leaf $Manifest)）。这份全能包部署到目标机后跑 scripts\dist.bat rebase"
  } else {
    Write-Text $Manifest (($Plan | ForEach-Object { "$($_.Md5) $($_.Rel)" }) -join "`n") $false
    Say "已建立基准 $(Split-Path -Leaf $Manifest)：之后的增量相对这一份算"
  }
  Say "全能包 $n 个文件 $(Show-Size $Out)$(if ($Lean) { '（精简）' })"
  Say "engine: $(Split-Path -Leaf $DetectEngine) -> models\detect.engine"
  Say "目标机零安装：自带 cudart / VC 运行库 / ffmpeg / swim_cos$(if (-not $Lean) { ' / ONNX + TRT 构建资源' })"
  # 与 lidar_projects 一致：全能包末尾顺手生成一个带时间戳的 Light 更新 ZIP
  [void](Write-LightZip (Split-Path -Parent $Out))
} else {
  # 覆盖脚本。刻意不删目标目录里的旧文件：增量只做覆盖，删文件要人来判断
  # （目标机上可能有现场改过的 cameras.txt、跑出来的 json、重烘的 engine）。
  $upd = @'
@echo off
rem Apply this update to an unpacked swim_analyse folder.
rem Put this whole update folder inside the swim_analyse folder and double-click,
rem or: update.bat D:\path\to\swim_analyse
rem
rem Only copies; never deletes. cameras.txt is skipped even when it is in here:
rem the venue IPs live in that file, and clobbering them silently would take the
rem rig offline. Diff it by hand if this update mentions it.
rem
rem ASCII only on purpose: cmd.exe parses .bat with the system ANSI codepage.

setlocal
cd /d "%~dp0"
set "DST=%~1"
if not defined DST set "DST=%~dp0.."

if not exist "%DST%\swim_analyse.exe" (
  echo [error] "%DST%" does not look like an unpacked swim_analyse folder.
  echo         Pass the target folder: update.bat D:\path\to\swim_analyse
  set "RC=1"
  goto :end
)

echo Updating "%DST%" ...
set "RC=0"
rem Loose files, then subdirectories (models\). Skip ourselves and cameras.txt.
rem "cmd && echo || set" rather than "if errorlevel": cmd splits a line on & or |
rem before evaluating an if, so "if errorlevel 1 set RC=1 & goto :eof" would jump
rem unconditionally. Failures only mark RC - a goto out of a called subroutine
rem would land in :end and pause once per file.
for %%f in (*) do call :one "%%~nxf"
for /d %%d in (*) do xcopy /y /i /q "%%d" "%DST%\%%d\" >nul && echo   %%d\ || set "RC=1"
if not "%RC%"=="0" goto :copyfail
echo.
echo Done. Launch run_6cam.bat in "%DST%".
goto :end

:one
if /I "%~1"=="update.bat" goto :eof
if /I "%~1"=="cameras.txt" (
  echo   cameras.txt  SKIPPED - your venue IPs are in it. Diff by hand.
  goto :eof
)
if /I "%~1"=="schedule.json" (
  echo   schedule.json  SKIPPED - your venue schedule is in it. Diff by hand.
  goto :eof
)
copy /y "%~1" "%DST%\" >nul && echo   %~1 || set "RC=1"
goto :eof

:copyfail
echo.
echo [error] copy failed - is the target folder in use or read-only?
echo         Close any running swim_analyse.exe and retry.

:end
echo.
echo Press any key to close...
pause >nul
endlocal & exit /b %RC%
'@
  Write-Text (Join-Path $Out 'update.bat') $upd $false
  Say "增量包 $n 个文件 $(Show-Size $Out) + update.bat"
  if ($bigs.Count) {
    # 大件进了增量包，说明目标机手上那份的模型/依赖已经过时。增量能覆盖，
    # 但一路累积下去就不再是「几百 KB 的小更新」，该重打一次全能包并 rebase。
    Say "注意：本次带上了大件（$($bigs -join ' ')）—— 建议改打全能包，部署后 scripts\dist.bat rebase"
  }
  Say "用法：整个 $(Split-Path -Leaf $Out)\ 拷到目标机，双击里面的 update.bat"
}

# 按大小降序列出，让人一眼看到大头在哪
Get-ChildItem -LiteralPath $Out -Recurse -File | Sort-Object Length -Descending |
  Select-Object -First 8 | ForEach-Object {
    '{0,10:N1} MB  {1}' -f ($_.Length / 1MB), $_.FullName.Substring($Out.Length + 1)
  }

if ($Zip) {
  # Compress-Archive（5.1 自带）有 2 GB 单条目上限，全能包里的
  # nvinfer_builder_resource 1.7 GB 已经贴脸，所以优先用 Windows 自带的 bsdtar
  # （System32\tar.exe -a 按扩展名选格式，出标准 zip），它没有这个限制。
  # 两者都在 $Out 的父目录里执行，压出来的顶层就是 <包名>\，解压即得完整目录。
  $zipName = (Split-Path -Leaf $Out) + '.zip'
  $parent  = Split-Path -Parent $Out
  $zipPath = Join-Path $parent $zipName
  Remove-Item -LiteralPath $zipPath -Force -EA SilentlyContinue
  $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
  if (Test-Path -LiteralPath $tar) {
    Push-Location -LiteralPath $parent
    try { & $tar -a -c -f $zipName (Split-Path -Leaf $Out) } finally { Pop-Location }
  } else {
    Compress-Archive -Path $Out -DestinationPath $zipPath
  }
  if (-not (Test-Path -LiteralPath $zipPath)) { Die "压缩失败，没生成 $zipPath" }
  Say "打包: $zipPath  $(Show-Size $zipPath)"
}

Remove-Gen

