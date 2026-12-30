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

$enableUpload = $true
$wantBrowser  = $true
$webPort      = 8080
$webBind      = '127.0.0.1'
$recDir       = Join-Path $root 'local_data\sessions'
$finalArgs    = New-Object Collections.Generic.List[string]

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

$argLine = ($finalArgs | ForEach-Object { Quote-Arg $_ }) -join ' '
$psi = New-Object Diagnostics.ProcessStartInfo
$psi.FileName = $ExePath
$psi.Arguments = $argLine
$psi.WorkingDirectory = $root
$psi.UseShellExecute = $false

$proc = [Diagnostics.Process]::Start($psi)
if (-not $proc) { throw "无法启动 $ExePath" }

$liveBrowser = $null
$browserProfile = ''
$browserOpened = $false
$browserCloseHandled = $false
$rc = 1

try {
    $cosExe = Join-Path $root 'swim_cos.exe'
    $dataRoot = if ([IO.Path]::GetFileName($recDir.TrimEnd('\','/')) -ieq 'sessions') {
        Split-Path -Parent $recDir.TrimEnd('\','/')
    } else {
        Join-Path $root 'local_data'
    }
    if ($enableUpload -and (Test-Path -LiteralPath $cosExe -PathType Leaf)) {
        try {
            [void](New-Item -ItemType Directory -Path $dataRoot -Force)
            $cosArgs = @('upload', 'watch', '--data-root', (Quote-Arg $dataRoot), '--parent-pid', [string]$proc.Id) -join ' '
            $cpsi = New-Object Diagnostics.ProcessStartInfo
            $cpsi.FileName = $cosExe
            $cpsi.Arguments = $cosArgs
            $cpsi.WorkingDirectory = $root
            $cpsi.UseShellExecute = $false
            $cpsi.CreateNoWindow = $true
            $cosProc = [Diagnostics.Process]::Start($cpsi)
            if ($cosProc) {
                Write-Host "[COS] 自动上传助手已启动（PID=$($cosProc.Id) -> national-swimming-raw-1306404449/swimlane-topdown/）"
                $cosProc.Dispose()
            }
        } catch {
            Write-Warning "[COS] 启动自动上传助手失败（不影响本地分析与录制）：$($_.Exception.Message)"
        }
    }

    while (-not $proc.WaitForExit(250)) {
        # 等 HTTP 服务就绪且 PID 归属本进程后，立即弹出独立应用窗口
        if ($managedBrowser -and -not $browserOpened) {
            try {
                $info = Invoke-SwimServiceApi $serviceOrigin '/api/service' $false
                if ($info -and $info.service -ceq 'swim_6cam' -and [int]$info.pid -eq $proc.Id) {
                    $browserOpened = $true
                    try {
                        $bin = Find-SwimBrowser
                        $profDir = Join-Path ([IO.Path]::GetTempPath()) ('swim-app-window-' + [guid]::NewGuid().ToString('N').Substring(0, 16))
                        $browserProfile = [IO.Directory]::CreateDirectory($profDir).FullName
                        $liveBrowser = Start-SwimBrowser $bin $pageUrl $browserProfile
                        Write-Host "[Web] 已打开独立看板窗口（PID=$($liveBrowser.Id)，关闭窗口将自动收尾并退出程序）"
                    } catch {
                        Write-Warning "[Web] 无法打开独立浏览器窗口（$($_.Exception.Message)），请手动访问 $pageUrl"
                    }
                }
            } catch { }
        }

        # 页面关 -> 程序关：检测到独立浏览器窗口正常关闭，向本机服务发送优雅停机
        if ($liveBrowser -and -not $browserCloseHandled -and $liveBrowser.HasExited) {
            $browserCloseHandled = $true
            if ($liveBrowser.ExitCode -eq 0) {
                try {
                    $info = Invoke-SwimServiceApi $serviceOrigin '/api/service' $false
                    if (-not $proc.HasExited -and $info -and $info.service -ceq 'swim_6cam' -and [int]$info.pid -eq $proc.Id) {
                        Write-Host "[Web] 看板窗口已关闭，正在安全收尾录制并退出服务…"
                        [void](Invoke-SwimServiceApi $serviceOrigin '/api/service/stop' $true)
                    }
                } catch {
                    if (-not $proc.HasExited) {
                        Write-Warning "[Web] 看板窗口已关闭，但通知服务停机失败（$($_.Exception.Message)），请按 Ctrl-C 退出。"
                    }
                }
            } else {
                Write-Warning "[Web] 看板浏览器异常退出（退出码 $($liveBrowser.ExitCode)），后台分析与录制继续运行。"
            }
        }
    }
    $rc = $proc.ExitCode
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
    if ($proc) { $proc.Dispose() }
}
exit $rc
