<#
泳池六路实时分析 —— 每日定时开关时刻表（仿 lidar_projects/scripts/run/live_schedule.ps1）。

用法：
  live_schedule.bat                          双击默认启用每日定时任务
  live_schedule.bat enable [-Port 8080]      启用或更新定时任务
  live_schedule.bat status                   查看已注册任务与下次执行时间
  live_schedule.bat disable                  取消定时任务
  live_schedule.bat run / stop               由 Windows 任务计划程序回调

默认本地时间：07:00 启动、13:00 优雅重启（安全收尾录制并清内存）、22:00 优雅停止。
如需修改时段，在包根目录编辑 schedule.json 后重新运行 live_schedule.bat enable。
#>
param(
    [ValidateSet('enable','status','disable','run','stop')][string]$Action = 'enable',
    [ValidateRange(1,65535)][int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
$package = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $package 'swim_analyse.exe') -PathType Leaf)) {
    # 开发仓库下运行时 $PSScriptRoot 是 scripts/，包根在上一级
    $package = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
}
$package = [IO.Path]::GetFullPath($package)
$entry = Join-Path $package 'run_6cam_web.bat'
$exePath = Join-Path $package 'swim_analyse.exe'

# 读取包内 schedule.json（若不存在则用默认场馆时刻表）
$schedule = [pscustomobject]@{
    start        = '07:00'
    restart      = '13:00'
    stop         = '22:00'
    port         = $Port
    bind         = '127.0.0.1'
    open_browser = $true
}
$schedFile = Join-Path $package 'schedule.json'
if (Test-Path -LiteralPath $schedFile -PathType Leaf) {
    $loaded = Get-Content -LiteralPath $schedFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($loaded.start)   { $schedule.start   = [string]$loaded.start }
    if ($null -ne $loaded.PSObject.Properties['restart']) { $schedule.restart = [string]$loaded.restart }
    if ($loaded.stop)    { $schedule.stop    = [string]$loaded.stop }
    if ($loaded.bind)    { $schedule.bind    = [string]$loaded.bind }
    if ($null -ne $loaded.PSObject.Properties['open_browser']) { $schedule.open_browser = [bool]$loaded.open_browser }
    if (-not $PSBoundParameters.ContainsKey('Port') -and $loaded.port) { $Port = [int]$loaded.port }
}

$startSpan   = [timespan]$schedule.start
$stopSpan    = [timespan]$schedule.stop
$restartSpan = if ([string]::IsNullOrWhiteSpace($schedule.restart)) { $null } else { [timespan]$schedule.restart }
if ($startSpan -ge $stopSpan) { throw "时刻表非法：启动时间 $($schedule.start) 必须早于停止时间 $($schedule.stop)" }

$account      = [Security.Principal.WindowsIdentity]::GetCurrent()
$sid          = $account.User.Value
$taskPrefix   = 'Swim6Cam Live'
$taskMarker   = '[Swim6Cam Live Schedule]'
$taskPath     = '\'
$startName    = "$taskPrefix $sid Start"
$stopName     = "$taskPrefix $sid Stop"
$powershell   = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$actionPrefix = '-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File'

function Write-ScheduleLog([string]$Message) {
    $line = "$(Get-Date -Format o) [swim/$Action port=$Port] $Message"
    Write-Host $line
    try {
        $logDir = Join-Path $package 'local_data\logs'
        [void](New-Item -ItemType Directory -Path $logDir -Force)
        Add-Content -LiteralPath (Join-Path $logDir 'live-schedule.log') -Value $line -Encoding UTF8
    } catch {
        Write-Warning "无法写入 live-schedule.log: $($_.Exception.Message)"
    }
}

function Test-LiveHours([datetime]$Now) {
    return $Now.TimeOfDay -ge $startSpan -and $Now.TimeOfDay -lt $stopSpan
}

function Invoke-ServiceApi([int]$TargetPort, [string]$Path, [bool]$Post) {
    $req = [Net.HttpWebRequest]::Create("http://127.0.0.1:$TargetPort$Path")
    $req.Proxy = $null
    $req.AllowAutoRedirect = $false
    $req.Timeout = 3000
    $req.ReadWriteTimeout = 3000
    if ($Post) {
        $req.Method = 'POST'
        $req.ContentLength = 0
    }
    $resp = $req.GetResponse()
    try {
        $reader = New-Object IO.StreamReader($resp.GetResponseStream())
        try { return ($reader.ReadToEnd() | ConvertFrom-Json) } finally { $reader.Dispose() }
    } finally { $resp.Dispose() }
}

function Get-RunningService {
    try {
        $info = Invoke-ServiceApi $Port '/api/service' $false
        if ($info.service -ceq 'swim_6cam' -and $info.pid -gt 0) { return $info }
    } catch { }
    return $null
}

function Stop-LiveService([datetime]$RestartBefore = [datetime]::MinValue) {
    $info = Get-RunningService
    if (-not $info) {
        Write-ScheduleLog "端口 $Port 上未发现正在运行的泳池服务。"
        return
    }
    $proc = Get-Process -Id ([int]$info.pid) -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    try {
        if ($RestartBefore -ne [datetime]::MinValue -and $proc.StartTime -ge $RestartBefore) {
            Write-ScheduleLog "PID=$($proc.Id) 已在重启时刻之后启动，跳过停机。"
            return
        }
        Write-ScheduleLog "向 PID=$($proc.Id) 发送优雅停机请求（安全收尾录制并保存）。"
        [void](Invoke-ServiceApi $Port '/api/service/stop' $true)
        if (-not $proc.WaitForExit(120000)) {
            throw "等待 PID=$($proc.Id) 退出超时（120 秒），请查看运行日志。"
        }
        Write-ScheduleLog "服务 PID=$($proc.Id) 已优雅退出。"
    } finally {
        $proc.Dispose()
    }
}

function New-LiveTask([string]$Op, [timespan[]]$Times) {
    $arguments = '{0} "{1}" {2} -Port {3}' -f $actionPrefix, $PSCommandPath, $Op, $Port
    $actionObj = New-ScheduledTaskAction -Execute $powershell -Argument $arguments -WorkingDirectory $package
    $triggers = @(foreach ($t in $Times) {
        $at = [datetime]::Today.Add($t)
        $tr = New-ScheduledTaskTrigger -Daily -At $at
        $tr.StartBoundary = $at.ToString('yyyy-MM-ddTHH:mm:ss', [Globalization.CultureInfo]::InvariantCulture)
        $tr
    })
    $triggers += New-ScheduledTaskTrigger -AtLogOn -User $account.Name
    $principal = New-ScheduledTaskPrincipal -UserId $sid -LogonType Interactive -RunLevel Limited
    $settings  = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -WakeToRun `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -DisallowHardTerminate `
        -ExecutionTimeLimit ([timespan]::Zero)
    return New-ScheduledTask -Action $actionObj -Trigger $triggers -Principal $principal -Settings $settings `
        -Description "$taskMarker $Op for $package (local time)."
}

function Remove-LegacyLoopSchedule {
    # 清理早期现场部署的 swim-6cam-web-loop 计划任务与 run_6cam_web_loop 看护循环，
    # 避免与新版 Swim6Cam Live 时刻表冲突争抢 8080 端口或绕开自动录制/上传。
    $legacyTaskName = 'swim-6cam-web-loop'
    $legacyTask = Get-ScheduledTask -TaskName $legacyTaskName -ErrorAction SilentlyContinue
    if ($legacyTask) {
        try {
            try { Stop-ScheduledTask -TaskName $legacyTaskName -ErrorAction SilentlyContinue } catch { }
            Unregister-ScheduledTask -TaskName $legacyTaskName -Confirm:$false -ErrorAction Stop
            Write-ScheduleLog "已自动取消旧版计划任务：$legacyTaskName"
        } catch {
            Write-ScheduleLog "检测到旧版计划任务 $legacyTaskName，当前权限无法删除（$($_.Exception.Message)）；请右键以管理员身份运行一次 live_schedule.bat 以彻底清除。"
        }
    }
    try {
        $hosts = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and $_.CommandLine -like '*run_6cam_web_loop*' })
        foreach ($h in $hosts) {
            try {
                Stop-Process -Id ([int]$h.ProcessId) -Force -ErrorAction Stop
                Write-ScheduleLog "已停止旧版看护循环宿主进程 PID=$($h.ProcessId)"
            } catch {
                Write-ScheduleLog "检测到旧版看护循环进程 PID=$($h.ProcessId)，当前权限无法停止（$($_.Exception.Message)）"
            }
        }
    } catch { }
}

function Invoke-FieldZcamSetup {
    $setupScript = Join-Path $package 'pool_zcam_setup.ps1'
    if (-not (Test-Path -LiteralPath $setupScript -PathType Leaf)) { return }
    Write-ScheduleLog '检测到现场 pool_zcam_setup.ps1，先下发相机 4K/H.264 参数并回读校验（超时 240s）…'
    try {
        $p = Start-Process -FilePath $powershell -PassThru -WindowStyle Hidden `
            -WorkingDirectory $package `
            -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $setupScript, 'setup')
        if (-not $p.WaitForExit(240000)) {
            Write-ScheduleLog 'pool_zcam_setup.ps1 超过 240s 未返回，强制结束并继续拉起看板。'
            try { $p.Kill() } catch { }
        } else {
            Write-ScheduleLog "pool_zcam_setup.ps1 执行完成（退出码 $($p.ExitCode)）。"
        }
        $p.Dispose()
    } catch {
        Write-ScheduleLog "执行 pool_zcam_setup.ps1 失败（不影响继续拉起看板）：$($_.Exception.Message)"
    }
}

try {
    switch ($Action) {
        'enable' {
            if (-not (Test-Path -LiteralPath $entry -PathType Leaf) -or -not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
                throw "当前目录缺少完整交付包入口（需要 run_6cam_web.bat 与 swim_analyse.exe）"
            }
            Remove-LegacyLoopSchedule
            $stopTimes = @($stopSpan)
            if ($null -ne $restartSpan) { $stopTimes = @($restartSpan, $stopSpan) }
            $startTask = New-LiveTask 'run'  @($startSpan)
            $stopTask  = New-LiveTask 'stop' $stopTimes
            Register-ScheduledTask -TaskName $stopName  -TaskPath $taskPath -InputObject $stopTask  -Force | Out-Null
            Register-ScheduledTask -TaskName $startName -TaskPath $taskPath -InputObject $startTask -Force | Out-Null
            $desc = if ($null -ne $restartSpan) {
                "每日 $($schedule.start) 启动、$($schedule.restart) 优雅重启、$($schedule.stop) 停止（$($schedule.bind):$Port）"
            } else {
                "每日 $($schedule.start) 启动、$($schedule.stop) 停止（$($schedule.bind):$Port）"
            }
            Write-ScheduleLog "已启用时刻表：$desc"
        }
        'disable' {
            Remove-LegacyLoopSchedule
            $removed = 0
            foreach ($name in @($startName, $stopName)) {
                $t = Get-ScheduledTask -TaskName $name -TaskPath $taskPath -ErrorAction SilentlyContinue
                if ($t) {
                    Unregister-ScheduledTask -TaskName $name -TaskPath $taskPath -Confirm:$false
                    $removed++
                }
            }
            Write-ScheduleLog "已移除 $removed 条定时任务。"
        }
        'status' {
            $found = 0
            foreach ($name in @($startName, $stopName)) {
                $t = Get-ScheduledTask -TaskName $name -TaskPath $taskPath -ErrorAction SilentlyContinue
                if (-not $t) { continue }
                $found++
                $info = $t | Get-ScheduledTaskInfo
                Write-Host ("{0}: 状态={1}  下次执行={2}  上次返回={3}" -f $t.TaskName, $t.State, $info.NextRunTime, $info.LastTaskResult)
                Write-Host "  命令: $($t.Actions[0].Arguments)"
            }
            if ($found -eq 0) { Write-Host "当前未启用泳池定时任务。双击 live_schedule.bat 即可启用。" }
        }
        'run' {
            if (-not (Test-LiveHours (Get-Date))) {
                Write-ScheduleLog "当前不在运行时段（$($schedule.start)-$($schedule.stop)），跳过本次触发。"
                break
            }
            if (Get-RunningService) {
                Write-ScheduleLog "端口 $Port 上的泳池服务已在运行，跳过重复启动。"
                break
            }
            Invoke-FieldZcamSetup
            Write-ScheduleLog "开始启动 $entry（$($schedule.bind):$Port，独立窗口=$($schedule.open_browser)）。"
            $env:SWIM_NO_PAUSE = '1'
            $runArgs = @('--web-bind', $schedule.bind, '--web-port', [string]$Port)
            if (-not $schedule.open_browser) { $runArgs += '--no-browser' }
            & $entry @runArgs
            if ($LASTEXITCODE -ne 0) { throw "启动入口退出码 $LASTEXITCODE" }
            Write-ScheduleLog "本次运行已正常结束。"
        }
        'stop' {
            $now = Get-Date
            if ($null -ne $restartSpan -and $now.TimeOfDay -ge $restartSpan -and (Test-LiveHours $now)) {
                $restartAt = $now.Date.Add($restartSpan)
                $dateKey = $restartAt.ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
                $receiptDir = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Swim6Cam\live-schedules'
                $receipt = Join-Path $receiptDir 'midday-restart.txt'
                if ((Test-Path -LiteralPath $receipt -PathType Leaf) -and [IO.File]::ReadAllText($receipt) -eq $dateKey) {
                    break
                }
                [void](New-Item -ItemType Directory -Path $receiptDir -Force)
                Stop-LiveService $restartAt
                Start-Sleep -Seconds 2
                if (-not (Get-RunningService) -and (Test-LiveHours (Get-Date))) {
                    Start-ScheduledTask -TaskPath $taskPath -TaskName $startName
                    [IO.File]::WriteAllText($receipt, $dateKey)
                    Write-ScheduleLog "午间优雅重启已重新拉起任务。"
                }
            } else {
                if (Test-LiveHours $now) {
                    Write-ScheduleLog "当前仍在运行时段内，忽略延迟到达的停止触发。"
                    break
                }
                Stop-LiveService
            }
        }
    }
} catch {
    Write-ScheduleLog "ERROR: $($_.Exception.Message)"
    exit 1
}
