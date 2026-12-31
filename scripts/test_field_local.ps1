<#
本机模拟现场一键测试脚本（仅留开发机使用，不打入交付包）。

作用：直接启动刚打好的 dist\swim_analyse 完整交付包，用本机六路 4K 原片模拟现场六路直播，
自动弹出浏览器看板、开启人数自动录制（>=3 人开录、<3 人容错 10 秒停录、原分辨率 H.264 +
逐帧对齐分析），把测试录像隔离写到 output\_local_field_test\sessions（不污染交付包目录，
默认关闭正式桶上传，避免把测试录像传到生产桶；传 -WithUpload 可联调上传）。
#>
$ErrorActionPreference = 'Stop'
$CamDir = ''
$Port = 8080
$WithUpload = $false
$DryRun = $false
$ExtraArgs = New-Object Collections.Generic.List[string]
$passOnly = $false

for ($i = 0; $i -lt $args.Count; $i++) {
    $a = [string]$args[$i]
    if ($passOnly) { $ExtraArgs.Add($a); continue }
    if ($a -ceq '--') { $passOnly = $true; continue }
    if ($a -ieq '-CamDir' -and ($i + 1) -lt $args.Count) { $CamDir = [string]$args[++$i]; continue }
    if ($a -ieq '-Port' -and ($i + 1) -lt $args.Count) { $Port = [int]$args[++$i]; continue }
    if ($a -ieq '-WithUpload') { $WithUpload = $true; continue }
    if ($a -ieq '-DryRun') { $DryRun = $true; continue }
    $ExtraArgs.Add($a)
}

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$dist = Join-Path $root 'dist\swim_analyse'
$entry = Join-Path $dist 'run_6cam_web.bat'

if (-not (Test-Path -LiteralPath $entry -PathType Leaf)) {
    Write-Host "[local-test] 找不到交付包入口，请先运行 scripts\dist.bat 打出完整交付包。" -ForegroundColor Red
    exit 1
}

# 自动查找本机六路 4K 原片目录（不写死个人路径）
if (-not $CamDir) { $CamDir = $env:SWIM_TEST_CAM_DIR }
if (-not $CamDir) {
    $parent = Split-Path -Parent $root
    $candidates = @(
        (Join-Path $parent 'SWIM\20260730-4k-raw'),
        (Join-Path $parent '20260730-4k-raw'),
        (Join-Path $root 'data\20260730-4k-raw')
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Container) { $CamDir = $c; break }
    }
}
if (-not $CamDir -or -not (Test-Path -LiteralPath $CamDir -PathType Container)) {
    Write-Host "[local-test] 未找到六路 4K 原片目录，请设置环境变量 SWIM_TEST_CAM_DIR 或传入 -CamDir。" -ForegroundColor Red
    exit 1
}

# 为本机六路离线原片生成临时相机清单，不改动交付包内 cameras.txt
$workDir = Join-Path $root 'output\_local_field_test'
$recDir  = Join-Path $workDir 'sessions'
[void](New-Item -ItemType Directory -Path $recDir -Force)

$listLines = New-Object Collections.Generic.List[string]
$listLines.Add('# Auto-generated local 6-cam test list (offline 4K files)')
$foundCams = 0
foreach ($cam in @('cam1','cam2','cam3','cam4','cam5','cam6')) {
    $hit = Get-ChildItem -LiteralPath $CamDir -File -Filter "*_$cam.mp4" | Select-Object -First 1
    if (-not $hit) { $hit = Get-ChildItem -LiteralPath $CamDir -File -Filter "$cam.mp4" | Select-Object -First 1 }
    if ($hit) {
        $listLines.Add("$cam=$($hit.FullName)")
        $foundCams++
    }
}
if ($foundCams -eq 0) {
    Write-Host "[local-test] 目录中未找到 cam1..cam6 视频片段: $CamDir" -ForegroundColor Red
    exit 1
}
$listPath = Join-Path $workDir 'cameras_local.txt'
[IO.File]::WriteAllText($listPath, ($listLines -join "`r`n") + "`r`n", [Text.UTF8Encoding]::new($false))

Write-Host "[local-test] 交付包目录 : $dist" -ForegroundColor Cyan
Write-Host "[local-test] 模拟六路源 : $CamDir ($foundCams 路 4K 原片)" -ForegroundColor Cyan
Write-Host "[local-test] 测试录像落 : $recDir" -ForegroundColor Cyan
Write-Host "[local-test] 自动上传   : $(if ($WithUpload) { '开启（注意：将真实上传到 COS）' } else { '关闭（安全演练，不污染正式桶）' })" -ForegroundColor Cyan

$passArgs = New-Object Collections.Generic.List[string]
$passArgs.Add($listPath)
$passArgs.Add('--web-port'); $passArgs.Add([string]$Port)
$passArgs.Add('--record-dir'); $passArgs.Add($recDir)
if (-not $WithUpload) {
    $passArgs.Add('--no-upload')
    $passArgs.Add('--no-log-upload')
}
if ($ExtraArgs) {
    foreach ($a in $ExtraArgs) { $passArgs.Add($a) }
}

if ($DryRun) {
    Write-Host ("[local-test] DryRun OK: " + $entry + " " + ($passArgs -join ' ')) -ForegroundColor Green
    exit 0
}

& $entry @passArgs
exit $LASTEXITCODE
