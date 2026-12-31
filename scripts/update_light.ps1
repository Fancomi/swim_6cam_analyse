<#
泳池六路实时分析 —— Light 包在线一键更新（仿 lidar_projects/_apply_light_update.ps1）。

流程：
  1) 读取本机 package-files.json（以及历史 light-package.json）获取已安装时间与依赖指纹
  2) 调用 swim_cos.exe update check 查询 COS 上最新兼容 Light 包
  3) 下载到私有临时目录并逐项核对大小、SHA-256 与包内 light-package.json
  4) 若本机服务正在运行，通过本机 /api/service/stop 优雅停机（确保录制安全收尾）
  5) 备份将被覆盖的文件 -> 原子替换 -> 启动自检（swim_analyse.exe --help）
     任一步失败自动完整回滚恢复旧版；绝不动 cameras.txt、schedule.json、local_data\
  6) 更新前若服务在跑，自动重新拉起新版（新版默认开启自动录制与 COS 自动上传）
#>
param(
    [switch]$CheckOnly,
    [string]$LocalZip = '',
    [int]$Port = 8080,
    [switch]$NoRestart
)

$ErrorActionPreference = 'Stop'
$utf8NoBom = [Text.UTF8Encoding]::new($false, $true)
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $root 'swim_analyse.exe') -PathType Leaf)) {
    $root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
}
$root = [IO.Path]::GetFullPath($root)

function Say($m) { Write-Host "[update] $m" -ForegroundColor Cyan }
function Ok($m)  { Write-Host "[update] $m" -ForegroundColor Green }
function Die($m) { Write-Host "[update] $m" -ForegroundColor Red; exit 1 }

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-JsonFile([string]$Path) {
    $raw = [IO.File]::ReadAllText($Path, [Text.Encoding]::UTF8).TrimStart([char]0xfeff)
    return ($raw | ConvertFrom-Json)
}

function Get-InstalledState {
    $basePath = Join-Path $root 'package-files.json'
    if (-not (Test-Path -LiteralPath $basePath -PathType Leaf)) {
        Die "缺少 package-files.json：在线更新需要先部署新版完整交付包。"
    }
    $base = Read-JsonFile $basePath
    if (-not $base.dependencies -or -not $base.dependencies.sha256) {
        Die "package-files.json 缺少依赖指纹（dependencies.sha256）。"
    }
    $installedUtc = [string]$base.packaged_utc
    $depsSha      = [string]$base.dependencies.sha256

    $lightPath = Join-Path $root 'light-package.json'
    if (Test-Path -LiteralPath $lightPath -PathType Leaf) {
        try {
            $prior = Read-JsonFile $lightPath
            if ($prior.mode -ceq 'light' -and $prior.requires -and $prior.requires.sha256 -ceq $depsSha) {
                $tBase  = [DateTimeOffset]::Parse($installedUtc)
                $tPrior = [DateTimeOffset]::Parse([string]$prior.packaged_utc)
                if ($tPrior -gt $tBase) { $installedUtc = [string]$prior.packaged_utc }
            }
        } catch { }
    }
    return @{ installed_utc = $installedUtc; dependencies_sha = $depsSha }
}

function Test-SafeRelativePath([string]$Rel) {
    if ([string]::IsNullOrWhiteSpace($Rel) -or $Rel.Length -gt 260) { return $false }
    if ($Rel.StartsWith('/') -or $Rel.Contains('\') -or $Rel.Contains('..')) { return $false }
    $protected = @('cameras.txt', 'schedule.json', 'package-files.json')
    if ($protected -contains $Rel.ToLowerInvariant()) { return $false }
    if ($Rel -match '^(?i)(local_data|models)/') { return $false }
    return $true
}

function Get-RunningLocalService([int]$TargetPort) {
    try {
        $req = [Net.HttpWebRequest]::Create("http://127.0.0.1:$TargetPort/api/service")
        $req.Proxy = $null; $req.Timeout = 2000; $req.ReadWriteTimeout = 2000
        $resp = $req.GetResponse()
        try {
            $r = New-Object IO.StreamReader($resp.GetResponseStream())
            try {
                $info = $r.ReadToEnd() | ConvertFrom-Json
                if ($info.service -ceq 'swim_6cam' -and $info.pid -gt 0) { return $info }
            } finally { $r.Dispose() }
        } finally { $resp.Dispose() }
    } catch { }
    return $null
}

function Stop-RunningLocalService([int]$TargetPort, $Info) {
    $proc = Get-Process -Id ([int]$Info.pid) -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    try {
        Say "检测到泳池服务正在运行（PID=$($proc.Id)），先优雅停机以保存当前录制…"
        $req = [Net.HttpWebRequest]::Create("http://127.0.0.1:$TargetPort/api/service/stop")
        $req.Proxy = $null; $req.Method = 'POST'; $req.ContentLength = 0; $req.Timeout = 3000
        $resp = $req.GetResponse(); $resp.Dispose()
        if (-not $proc.WaitForExit(120000)) {
            Die "等待原服务退出超时，请手工关闭 swim_analyse.exe 后重试。"
        }
        Start-Sleep -Milliseconds 500
    } finally { $proc.Dispose() }
}

$installed = Get-InstalledState
$cosExe = Join-Path $root 'swim_cos.exe'
$workDir = Join-Path $env:TEMP ('swim_update_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
[void](New-Item -ItemType Directory -Path $workDir -Force)

try {
    $zipPath = ''
    $release = $null
    if ($LocalZip) {
        $zipPath = [IO.Path]::GetFullPath($LocalZip)
        if (-not (Test-Path -LiteralPath $zipPath -PathType Leaf)) { Die "找不到指定的本地更新包: $zipPath" }
        Say "使用本地 Light 更新包：$zipPath"
    } else {
        if (-not (Test-Path -LiteralPath $cosExe -PathType Leaf)) {
            Die "缺少 swim_cos.exe，无法检查云端更新。"
        }
        Say "正在检查云端更新（当前版本 $($installed.installed_utc)）…"
        $raw = & $cosExe update check --installed-utc $installed.installed_utc --dependencies-sha $installed.dependencies_sha
        if ($LASTEXITCODE -ne 0) { Die "检查更新失败，请检查网络连接。" }
        $chk = $raw | ConvertFrom-Json
        if ($chk.status -eq 'current') {
            Ok "当前已是最新版本（$($chk.release.packaged_utc)），无需更新。"
            exit 0
        }
        if ($chk.status -eq 'no_release') {
            if ($chk.requires_full) {
                Die "云端已有新版（$($chk.requires_full.packaged_utc)），但运行依赖已升级，请部署新版完整交付包。"
            }
            Say "云端暂无可用更新。"
            exit 0
        }
        $release = $chk.release
        Say ("发现新版：{0}（{1:N1} MB，打包时间 {2}）" -f $release.name, ($release.size / 1MB), $release.packaged_utc)
        if ($CheckOnly) { exit 0 }

        $zipPath = Join-Path $workDir $release.name
        Say "正在下载并校验更新包…"
        $dlRaw = & $cosExe update download --name $release.name --sha256 $release.sha256 `
            --size $release.size --packaged-utc $release.packaged_utc --output $zipPath
        if ($LASTEXITCODE -ne 0) { Die "下载更新包失败。" }
        if ((Get-Sha256 $zipPath) -cne $release.sha256) { Die "下载文件 SHA-256 校验不一致。" }
    }

    # 解压到暂存目录并核对 light-package.json
    $stage = Join-Path $workDir 'staged'
    [void](New-Item -ItemType Directory -Path $stage -Force)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $stage)

    $lightManifestPath = Join-Path $stage 'light-package.json'
    if (-not (Test-Path -LiteralPath $lightManifestPath -PathType Leaf)) {
        Die "更新包缺少 light-package.json。"
    }
    $light = Read-JsonFile $lightManifestPath
    if ($light.mode -cne 'light' -or -not $light.requires -or $light.requires.sha256 -cne $installed.dependencies_sha) {
        Die "该 Light 包与本机运行依赖不兼容，请部署新版完整交付包。"
    }
    $names = @($light.files) + @('light-package.json')
    foreach ($rel in $names) {
        if (-not (Test-SafeRelativePath $rel)) { Die "更新包包含不允许覆盖的路径: $rel" }
        $srcFile = Join-Path $stage ($rel -replace '/', '\')
        if (-not (Test-Path -LiteralPath $srcFile -PathType Leaf)) { Die "更新包缺少声明的文件: $rel" }
    }
    if ($light.binary_sha256) {
        foreach ($prop in $light.binary_sha256.PSObject.Properties) {
            $binFile = Join-Path $stage $prop.Name
            if (-not (Test-Path -LiteralPath $binFile -PathType Leaf) -or (Get-Sha256 $binFile) -ine [string]$prop.Value) {
                Die "更新包二进制校验失败: $($prop.Name)"
            }
        }
    }

    # 先清理早期现场的旧版看护循环计划任务（swim-6cam-web-loop），防止停机替换时被旧循环自动拉起抢锁
    $legacyTask = Get-ScheduledTask -TaskName 'swim-6cam-web-loop' -ErrorAction SilentlyContinue
    if ($legacyTask) {
        try {
            try { Stop-ScheduledTask -TaskName 'swim-6cam-web-loop' -ErrorAction SilentlyContinue } catch { }
            Unregister-ScheduledTask -TaskName 'swim-6cam-web-loop' -Confirm:$false -ErrorAction Stop
            Say '已自动取消旧版计划任务 swim-6cam-web-loop。'
        } catch {
            Write-Host '[update] 警告：检测到旧版计划任务 swim-6cam-web-loop，但当前非管理员权限无法删除；请右键以管理员身份运行一次 live_schedule.bat 清除旧计划。' -ForegroundColor Yellow
        }
    }
    try {
        $legacyHosts = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and $_.CommandLine -like '*run_6cam_web_loop*' })
        foreach ($lh in $legacyHosts) {
            try {
                Stop-Process -Id ([int]$lh.ProcessId) -Force -ErrorAction Stop
                Say "已停止旧版看护循环宿主（PID=$($lh.ProcessId)）。"
            } catch {
                Write-Host "[update] 警告：旧版看护循环进程 PID=$($lh.ProcessId) 需要管理员权限才能停止。" -ForegroundColor Yellow
            }
        }
    } catch { }

    # 若服务正在运行则优雅停机（同时停掉旧 swim_cos.exe 以便替换）
    $running = Get-RunningLocalService $Port
    $wasRunning = $null -ne $running
    if ($wasRunning) {
        Stop-RunningLocalService $Port $running
    }
    # 等待旧后台 swim_cos.exe 随父进程退出（最多 10 秒）
    $cosProcs = @(Get-CimInstance Win32_Process -Filter "Name='swim_cos.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ExecutablePath -ieq $cosExe })
    foreach ($cp in $cosProcs) {
        $pObj = Get-Process -Id ([int]$cp.ProcessId) -ErrorAction SilentlyContinue
        if ($pObj) { [void]$pObj.WaitForExit(10000); $pObj.Dispose() }
    }

    # 备份旧文件并原子替换，失败自动回滚
    $backupDir = Join-Path $workDir 'backup'
    [void](New-Item -ItemType Directory -Path $backupDir -Force)
    $written = New-Object Collections.Generic.List[object]
    try {
        foreach ($rel in $names) {
            $src = Join-Path $stage ($rel -replace '/', '\')
            $dst = Join-Path $root  ($rel -replace '/', '\')
            # 模型 OTA 文件内容未变时跳过覆盖，保留原 mtime 以免触发现场显卡重复耗时 6 分钟重烘 TensorRT engine
            if ($rel -match '^(?i)model_updates/' -and (Test-Path -LiteralPath $dst -PathType Leaf) -and ((Get-Sha256 $dst) -ceq (Get-Sha256 $src))) {
                continue
            }
            $bak = $null
            if (Test-Path -LiteralPath $dst -PathType Leaf) {
                $bak = Join-Path $backupDir ($rel -replace '/', '\')
                [void](New-Item -ItemType Directory -Path (Split-Path -Parent $bak) -Force)
                Copy-Item -LiteralPath $dst -Destination $bak -Force
            }
            [void](New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force)
            $tmpDst = "$dst.upd-" + [guid]::NewGuid().ToString('N').Substring(0, 6)
            Copy-Item -LiteralPath $src -Destination $tmpDst -Force
            if (Test-Path -LiteralPath $dst -PathType Leaf) {
                [IO.File]::Replace($tmpDst, $dst, [NullString]::Value, $true)
            } else {
                [IO.File]::Move($tmpDst, $dst)
            }
            $written.Add([pscustomobject]@{ Target=$dst; Backup=$bak })
        }

        # 启动冒烟校验
        $env:PATH = "$root;$env:PATH"
        & (Join-Path $root 'swim_analyse.exe') --help >$null 2>&1
        if ($LASTEXITCODE -ne 0) { throw "新版 swim_analyse.exe 启动自检失败（退出码 $LASTEXITCODE）" }
    } catch {
        $errMsg = $_.Exception.Message
        Write-Host "[update] 安装失败，正在回滚旧版本：$errMsg" -ForegroundColor Yellow
        for ($i = $written.Count - 1; $i -ge 0; $i--) {
            $w = $written[$i]
            try {
                if ($w.Backup) { Copy-Item -LiteralPath $w.Backup -Destination $w.Target -Force }
                else { Remove-Item -LiteralPath $w.Target -Force -ErrorAction SilentlyContinue }
            } catch { }
        }
        Die "更新失败并已回滚到原版本：$errMsg"
    }

    Ok "更新完成！当前版本已升级至 $($light.packaged_utc)（共更新 $($names.Count) 个文件，现场配置与录像均已保留）。"
    if ($wasRunning -and -not $NoRestart) {
        Say "正在重新拉起新版服务（默认已开启自动录制与 COS 自动上传）…"
        Start-Process -FilePath (Join-Path $root 'run_6cam_web.bat') -WorkingDirectory $root | Out-Null
    }
} finally {
    Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
}
