<#
交付包托管启动器：同时拉起 swim_analyse.exe（默认开启自动录制）、后台 swim_cos.exe
自动上传助手，以及独立的受管应用浏览器窗口（Chrome/Edge --app 模式）：
  - 程序退出 -> 自动关闭浏览器窗口并清理临时配置；
  - 关闭浏览器窗口 -> 向本机服务发优雅停机请求，安全收尾录制后退出程序。
由 run_6cam_web.bat 调用；支持透传任意 swim_analyse 参数，额外识别 --no-upload。
#>
param(
    [Parameter(Mandatory=$true)][string]$ExePath,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$PassArgs
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $ExePath
$env:PATH = "$root;$env:PATH"

$browserHelper = Join-Path $PSScriptRoot '_managed_browser.ps1'
$hasBrowserHelper = Test-Path -LiteralPath $browserHelper -PathType Leaf
if ($hasBrowserHelper) { . $browserHelper }

$logHelper = Join-Path $PSScriptRoot '_run_logs.ps1'
$hasLogHelper = Test-Path -LiteralPath $logHelper -PathType Leaf
if ($hasLogHelper) { . $logHelper }

$enableUpload    = $true
$enableLogUpload = ($env:SWIM_DISABLE_FIELD_LOGS -cne '1')
$wantBrowser     = $true
$webPort         = 8080
$webBind         = '127.0.0.1'
$recDir          = Join-Path $root 'local_data\sessions'
$finalArgs       = New-Object Collections.Generic.List[string]

# 默认录制与分段参数前置，让调用方传入的同名覆盖参数（如 --record-segment / --no-auto-record）天然生效
$finalArgs.Add('--auto-record')
$finalArgs.Add('--record-min-persons'); $finalArgs.Add('3')
$finalArgs.Add('--record-grace');       $finalArgs.Add('10')
$finalArgs.Add('--record-bitrate');     $finalArgs.Add('25')
$finalArgs.Add('--record-segment');     $finalArgs.Add('300')
$finalArgs.Add('--record-dir');         $finalArgs.Add($recDir)

for ($i = 0; $i -lt $PassArgs.Count; $i++) {
    $a = [string]$PassArgs[$i]
    if ($a -ceq '--no-upload') { $enableUpload = $false; continue }
    if ($a -ceq '--no-log-upload') { $enableLogUpload = $false; continue }
    if ($a -ceq '--no-browser') { $wantBrowser = $false; $finalArgs.Add($a); continue }
    if ($a -ceq '--record-dir' -and ($i + 1) -lt $PassArgs.Count) {
        $recDir = [string]$PassArgs[$i + 1]
    }
    if ($a -ceq '--web-port' -and ($i + 1) -lt $PassArgs.Count) {
        $parsedPort = 0
        if ([int]::TryParse([string]$PassArgs[$i + 1], [ref]$parsedPort) -and $parsedPort -ge 1 -and $parsedPort -le 65535) {
            $webPort = $parsedPort
        }
    }
    if ($a -ceq '--web-bind' -and ($i + 1) -lt $PassArgs.Count) {
        $webBind = [string]$PassArgs[$i + 1]
    }
    $finalArgs.Add($a)
}

if ($env:SWIM_OPEN_BROWSER -ceq '0') { $wantBrowser = $false }

# 由本启动器托管独立浏览器窗口时，禁止 C++ 进程再弹默认浏览器
$managedBrowser = $wantBrowser -and $hasBrowserHelper
if ($managedBrowser) {
    $finalArgs.Add('--no-browser')
} elseif (-not $wantBrowser -and ($finalArgs -notcontains '--no-browser')) {
    $finalArgs.Add('--no-browser')
}

function Quote-Arg([string]$s) {
    if ($s -match '[\s"]') { return '"' + ($s -replace '"', '\"') + '"' }
    return $s
}

function Invoke-SwimServiceApi([string]$Origin, [string]$Path, [bool]$Post) {
    $req = [Net.HttpWebRequest]::Create("$Origin$Path")
    $req.Proxy = $null
    $req.AllowAutoRedirect = $false
    $req.Timeout = 2000
    $req.ReadWriteTimeout = 2000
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

$openHost = if ($webBind -eq '0.0.0.0' -or [string]::IsNullOrWhiteSpace($webBind)) { '127.0.0.1' } else { $webBind }
$serviceOrigin = "http://${openHost}:${webPort}"
$pageUrl = "$serviceOrigin/"

$dataRoot = if ([IO.Path]::GetFileName($recDir.TrimEnd('\','/')) -ieq 'sessions') {
    Split-Path -Parent $recDir.TrimEnd('\','/')
} else {
    Join-Path $root 'local_data'
}

$runLogCtx = $null
if ($hasLogHelper) {
    try {
        $runLogCtx = New-SwimRunLogContext -DataRoot $dataRoot -PackageRoot $root -FieldLogUpload $enableLogUpload -MirrorConsole $true
    } catch {
        Write-Warning "[Log] 无法初始化运行日志目录（不影响主程序运行）：$($_.Exception.Message)"
        $runLogCtx = $null
    }
}

function Write-ManagedInfo([string]$Msg) {
    if ($runLogCtx) { Write-SwimRunLogLine $runLogCtx 'INFO' $Msg } else { Write-Host $Msg }
}
function Write-ManagedWarn([string]$Msg) {
    if ($runLogCtx) { Write-SwimRunLogLine $runLogCtx 'WARN' $Msg } else { Write-Warning $Msg }
}

$argLine = ($finalArgs | ForEach-Object { Quote-Arg $_ }) -join ' '
$psi = New-Object Diagnostics.ProcessStartInfo
$psi.FileName = $ExePath
$psi.Arguments = $argLine
$psi.WorkingDirectory = $root
$psi.UseShellExecute = $false

if ($runLogCtx) {
    $proc = Start-SwimLoggedProcess -Context $runLogCtx -StartInfo $psi -Role 'server'
    $runLogCtx.Status = 'running'
    Update-SwimRunManifest $runLogCtx
    Write-ManagedInfo "[Log] 本次运行日志已落盘（run_id=$($runLogCtx.RunId)）"
} else {
    $proc = [Diagnostics.Process]::Start($psi)
}
if (-not $proc) { throw "无法启动 $ExePath" }

$liveBrowser = $null
$browserProfile = ''
$browserOpened = $false
$browserCloseHandled = $false
$browserStartedAt = [datetime]::MinValue
$browserCrashCount = 0
$browserNextRetryAt = [datetime]::MinValue
$cosProc = $null
$cosStartedAt = [datetime]::MinValue
$cosBackoffSec = 5
$cosNextRetryAt = [datetime]::MinValue
$logProc = $null
$logStartedAt = [datetime]::MinValue
$logBackoffSec = 10
$logNextRetryAt = [datetime]::MinValue
$rc = 1

function Start-SwimCosWatcher([string]$CosExePath, [string]$WorkDir, [string]$DataRootPath, [int]$ParentPid) {
    [void](New-Item -ItemType Directory -Path $DataRootPath -Force)
    $cosArgs = @('upload', 'watch', '--data-root', (Quote-Arg $DataRootPath), '--parent-pid', [string]$ParentPid) -join ' '
    $cpsi = New-Object Diagnostics.ProcessStartInfo
    $cpsi.FileName = $CosExePath
    $cpsi.Arguments = $cosArgs
    $cpsi.WorkingDirectory = $WorkDir
    $cpsi.UseShellExecute = $false
    $cpsi.CreateNoWindow = $true
    return [Diagnostics.Process]::Start($cpsi)
}

function Start-SwimLogUploader([string]$CosExePath, [string]$WorkDir, [string]$DataRootPath, [string]$RunDirPath, [int]$LauncherPid) {
    $logArgs = @('logs', 'watch', '--data-root', (Quote-Arg $DataRootPath), '--run-dir', (Quote-Arg $RunDirPath), '--parent-pid', [string]$LauncherPid) -join ' '
    $lpsi = New-Object Diagnostics.ProcessStartInfo
    $lpsi.FileName = $CosExePath
    $lpsi.Arguments = $logArgs
    $lpsi.WorkingDirectory = $WorkDir
    $lpsi.UseShellExecute = $false
    $lpsi.CreateNoWindow = $true
    return [Diagnostics.Process]::Start($lpsi)
}

try {
    $cosExe = Join-Path $root 'swim_cos.exe'
    $hasCosBin = Test-Path -LiteralPath $cosExe -PathType Leaf
    $hasCosExe = $enableUpload -and $hasCosBin
    $hasLogUploader = $enableLogUpload -and $hasCosBin -and ($null -ne $runLogCtx)

    if ($hasCosExe) {
        try {
            $cosProc = Start-SwimCosWatcher $cosExe $root $dataRoot $proc.Id
            if ($cosProc) {
                $cosStartedAt = [datetime]::UtcNow
                Write-ManagedInfo "[COS] 自动上传助手已启动（PID=$($cosProc.Id) -> national-swimming-raw-1306404449/swimlane-topdown/）"
            }
        } catch {
            Write-ManagedWarn "[COS] 启动自动上传助手失败（不影响本地分析与录制，稍后自动重试）：$($_.Exception.Message)"
            $cosNextRetryAt = [datetime]::UtcNow.AddSeconds($cosBackoffSec)
        }
    }

    if ($hasLogUploader) {
        try {
            # 绑定父 PID 为当前启动器($PID)，这样主程序退出并落盘完整尾部日志后，助手会再完成最后一次采集与上传
            $logProc = Start-SwimLogUploader $cosExe $root $dataRoot $runLogCtx.Directory $PID
            if ($logProc) {
                $logStartedAt = [datetime]::UtcNow
                Write-ManagedInfo "[Log] 现场诊断日志脱敏上传助手已启动（PID=$($logProc.Id)，与录像上传独立并行）"
            }
        } catch {
            Write-ManagedWarn "[Log] 启动日志上传助手失败（本地日志仍正常保存，稍后自动重试）：$($_.Exception.Message)"
            $logNextRetryAt = [datetime]::UtcNow.AddSeconds($logBackoffSec)
        }
    }

    while (-not $proc.WaitForExit(200)) {
        $nowUtc = [datetime]::UtcNow
        if ($runLogCtx) { Write-SwimChildConsole $runLogCtx }

        # 独立守护后台 COS 录像上传助手：异常退出后指数退避自愈拉起，绝不影响主分析与录制
        if ($hasCosExe) {
            if ($cosProc -and $cosProc.HasExited) {
                $livedSec = ($nowUtc - $cosStartedAt).TotalSeconds
                $exitCode = $cosProc.ExitCode
                try { $cosProc.Dispose() } catch { }
                $cosProc = $null
                if ($livedSec -ge 60) { $cosBackoffSec = 5 }
                $cosNextRetryAt = $nowUtc.AddSeconds($cosBackoffSec)
                if ($runLogCtx) { $runLogCtx.CosRestarts++; Update-SwimRunManifest $runLogCtx }
                Write-ManagedWarn "[COS] 自动上传助手意外退出（退出码 $exitCode），将在 ${cosBackoffSec}s 后自动自愈重启（本地分析与录制不受影响）"
                $cosBackoffSec = [Math]::Min($cosBackoffSec * 2, 60)
            } elseif (-not $cosProc -and $nowUtc -ge $cosNextRetryAt) {
                try {
                    $cosProc = Start-SwimCosWatcher $cosExe $root $dataRoot $proc.Id
                    if ($cosProc) {
                        $cosStartedAt = $nowUtc
                        Write-ManagedInfo "[COS] 自动上传助手已自愈重启（PID=$($cosProc.Id)）"
                    }
                } catch {
                    Write-ManagedWarn "[COS] 重启自动上传助手失败（${cosBackoffSec}s 后重试）：$($_.Exception.Message)"
                    $cosNextRetryAt = $nowUtc.AddSeconds($cosBackoffSec)
                    $cosBackoffSec = [Math]::Min($cosBackoffSec * 2, 60)
                }
            }
        }

        # 独立守护现场诊断日志上传助手：异常退出自动退避自愈，与录像上传和主服务完全解耦
        if ($hasLogUploader) {
            if ($logProc -and $logProc.HasExited) {
                $livedSec = ($nowUtc - $logStartedAt).TotalSeconds
                try { $logProc.Dispose() } catch { }
                $logProc = $null
                if ($livedSec -ge 60) { $logBackoffSec = 10 }
                $logNextRetryAt = $nowUtc.AddSeconds($logBackoffSec)
                $logBackoffSec = [Math]::Min($logBackoffSec * 2, 120)
            } elseif (-not $logProc -and $nowUtc -ge $logNextRetryAt) {
                try {
                    $logProc = Start-SwimLogUploader $cosExe $root $dataRoot $runLogCtx.Directory $PID
                    if ($logProc) { $logStartedAt = $nowUtc }
                } catch {
                    $logNextRetryAt = $nowUtc.AddSeconds($logBackoffSec)
                    $logBackoffSec = [Math]::Min($logBackoffSec * 2, 120)
                }
            }
        }

        # 等 HTTP 服务就绪且 PID 归属本进程后，立即弹出独立应用窗口（崩溃后也在此按退避自愈重拉）
        if ($managedBrowser -and -not $browserOpened -and -not $browserCloseHandled -and $nowUtc -ge $browserNextRetryAt) {
            try {
                $info = Invoke-SwimServiceApi $serviceOrigin '/api/service' $false
                if ($info -and $info.service -ceq 'swim_6cam' -and [int]$info.pid -eq $proc.Id) {
                    $browserOpened = $true
                    try {
                        $bin = Find-SwimBrowser
                        $profDir = Join-Path ([IO.Path]::GetTempPath()) ('swim-app-window-' + [guid]::NewGuid().ToString('N').Substring(0, 16))
                        $browserProfile = [IO.Directory]::CreateDirectory($profDir).FullName
                        $liveBrowser = Start-SwimBrowser $bin $pageUrl $browserProfile
                        $browserStartedAt = $nowUtc
                        if ($browserCrashCount -gt 0) {
                            Write-ManagedInfo "[Web] 已自动自愈重启独立看板窗口（PID=$($liveBrowser.Id)，后台分析与录制全程未中断）"
                        } else {
                            Write-ManagedInfo "[Web] 已打开独立看板窗口（PID=$($liveBrowser.Id)，关闭窗口将自动收尾并退出程序）"
                        }
                    } catch {
                        Write-ManagedWarn "[Web] 无法打开独立浏览器窗口（$($_.Exception.Message)），请手动访问 $pageUrl"
                    }
                }
            } catch { }
        }

        # 页面关 -> 程序关（正常关闭）；若是浏览器异常崩溃，则自动清理并重拉独立窗口，后台不停机
        if ($liveBrowser -and -not $browserCloseHandled -and $liveBrowser.HasExited) {
            $bExit = $liveBrowser.ExitCode
            $bLivedSec = ($nowUtc - $browserStartedAt).TotalSeconds
            if ($bExit -eq 0) {
                $browserCloseHandled = $true
                try {
                    $info = Invoke-SwimServiceApi $serviceOrigin '/api/service' $false
                    if (-not $proc.HasExited -and $info -and $info.service -ceq 'swim_6cam' -and [int]$info.pid -eq $proc.Id) {
                        Write-ManagedInfo "[Web] 看板窗口已关闭，正在安全收尾录制并退出服务…"
                        [void](Invoke-SwimServiceApi $serviceOrigin '/api/service/stop' $true)
                    }
                } catch {
                    if (-not $proc.HasExited) {
                        Write-ManagedWarn "[Web] 看板窗口已关闭，但通知服务停机失败（$($_.Exception.Message)），请按 Ctrl-C 退出。"
                    }
                }
            } else {
                try { Close-SwimBrowser $liveBrowser } catch { }
                $liveBrowser = $null
                if ($browserProfile) {
                    try { Remove-SwimBrowserProfile $browserProfile } catch { }
                    $browserProfile = ''
                }
                if ($bLivedSec -ge 300) { $browserCrashCount = 0 }
                $browserCrashCount++
                if ($runLogCtx) { $runLogCtx.BrowserRestarts++; Update-SwimRunManifest $runLogCtx }
                if ($browserCrashCount -le 5) {
                    $waitSec = [Math]::Min(20, 3 * [int][Math]::Pow(2, [Math]::Min($browserCrashCount - 1, 3)))
                    $browserOpened = $false
                    $browserNextRetryAt = $nowUtc.AddSeconds($waitSec)
                    Write-ManagedWarn "[Web] 看板浏览器异常退出（退出码 $bExit），后台分析与录制继续运行，${waitSec}s 后自动重开窗口（第 $browserCrashCount/5 次）…"
                } else {
                    $browserCloseHandled = $true
                    Write-ManagedWarn "[Web] 看板浏览器短时间内连续异常退出超过 5 次，已暂停自动重拉；后台分析与录制继续运行，可手动访问 $pageUrl"
                }
            }
        }
    }
    $rc = $proc.ExitCode
    Write-ManagedInfo "[Launcher] 主分析服务已退出（退出码 $rc）"
} finally {
    # 程序关 -> 页面关：无论正常退出还是异常中断，都关闭受管浏览器窗口并清理临时配置
    if ($liveBrowser) {
        try { Close-SwimBrowser $liveBrowser } catch { }
        $liveBrowser = $null
    }
    if ($browserProfile) {
        try { Remove-SwimBrowserProfile $browserProfile } catch { }
        $browserProfile = ''
    }
    if ($runLogCtx) {
        $finalStatus = if ($rc -eq 0) { 'completed' } else { 'failed' }
        try { Complete-SwimRunLogs -Context $runLogCtx -LauncherExitCode $rc -Status $finalStatus -DrainMs 3000 } catch { }
    }
    if ($cosProc) {
        try { $cosProc.Dispose() } catch { }
        $cosProc = $null
    }
    if ($logProc) {
        try { $logProc.Dispose() } catch { }
        $logProc = $null
    }
    if ($proc) { $proc.Dispose() }
}
exit $rc
