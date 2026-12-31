<#
独立子进程输出采集与运行清单模块（仿 lidar_projects/scripts/run/_native_child_logs.ps1）。

特性：
  - 每次启动在 local_data/logs/runs/run-<UTC>-<PID>-<rand>/ 下生成独立目录，
    包含 run.json（原子刷新运行清单）、launcher.log（启动器事件）、
    01-server.stdout.log 与 01-server.stderr.log（异步非阻塞管道采集）。
  - 使用 .NET Stream.CopyToAsync 持续抽空子进程管道，同时把内容实时镜像到控制台；
    即便磁盘写日志失败，也会自动切换抽空到 Stream.Null，绝不阻塞主分析进程！
  - 自动清理超过保留上限的旧运行日志目录，避免长期运行占满硬盘。
#>

function Write-SwimRunLogLine {
    param($Context, [string]$Level, [string]$Message)
    $ts = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss.fffZ')
    $line = "$ts [$Level] $Message"
    if ($Context -and $Context.LauncherLog) {
        try {
            [IO.File]::AppendAllText($Context.LauncherLog, $line + "`r`n", [Text.UTF8Encoding]::new($false))
        } catch { }
    }
    try {
        if ($Level -eq 'WARN') { Write-Warning $Message }
        else { Write-Host $Message }
    } catch { }
}

function Get-SwimLogFileLength {
    param([string]$Path)
    try { return [long]([IO.FileInfo]::new($Path).Length) } catch { return [long]0 }
}

function Invoke-SwimLogRetention {
    param([string]$RunsRoot, [int]$KeepCount = 60)
    try {
        if (-not (Test-Path -LiteralPath $RunsRoot -PathType Container)) { return }
        $dirs = Get-ChildItem -LiteralPath $RunsRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -cmatch '^run-[0-9]{8}T[0-9]{9}Z-[0-9]+-[a-f0-9]{16,32}$' } |
            Sort-Object Name -Descending
        if ($dirs.Count -le $KeepCount) { return }
        foreach ($old in ($dirs | Select-Object -Skip $KeepCount)) {
            try { Remove-Item -LiteralPath $old.FullName -Recurse -Force -ErrorAction SilentlyContinue } catch { }
        }
    } catch { }
}

function Watch-SwimChildCapture {
    param($Context)
    if (-not $Context) { return $false }
    $changed = $false
    foreach ($child in $Context.Children) {
        if ($child.Finalized -or $child.Closing) { continue }
        foreach ($stream in @($child.Out, $child.Err)) {
            if (-not $stream.Task) { continue }
            if (-not $stream.CaptureError -and ($stream.Task.IsFaulted -or $stream.Task.IsCanceled)) {
                $stream.CaptureError = if ($stream.Task.IsFaulted) {
                    $stream.Task.Exception.GetBaseException().Message
                } else { 'capture task canceled' }
                $stream.Public.state = 'error'
                $stream.Public.error = $stream.CaptureError
                $child.Public.log_complete = $false
                $Context.LogComplete = $false
                # 落盘写日志失败时立刻切换为黑洞抽空管道，确保子进程永远不会因 stdout 管道满而死锁
                try {
                    $stream.DrainTask = $stream.Source.CopyToAsync([IO.Stream]::Null, 81920)
                    $stream.Public.drain_state = 'running'
                } catch {
                    $stream.Public.drain_state = 'error'
                }
                $changed = $true
            }
            if ($stream.DrainTask -and $stream.DrainTask.IsCompleted -and $stream.Public.drain_state -eq 'running') {
                $stream.Public.drain_state = if ($stream.DrainTask.IsFaulted -or $stream.DrainTask.IsCanceled) { 'error' } else { 'eof' }
                $changed = $true
            }
        }
    }
    return $changed
}

function Update-SwimChildState {
    param($Child)
    if (-not $Child.Owned) { return }
    try {
        if ($null -eq $Child.Public.native_exit_code -and $Child.Process.HasExited) {
            if (-not $Child.Public.ended_utc) { $Child.Public.ended_utc = [DateTime]::UtcNow.ToString('o') }
            $code = [int]$Child.Process.ExitCode
            $Child.Public.native_exit_code = $code
            $Child.Public.native_exit_hex = '0x' + [BitConverter]::ToUInt32([BitConverter]::GetBytes($code), 0).ToString('X8')
            if ($Child.Public.state -eq 'running') { $Child.Public.state = 'exited' }
        }
    } catch { }
    foreach ($stream in @($Child.Out, $Child.Err)) {
        if ($stream) { $stream.Public.bytes = Get-SwimLogFileLength $stream.Public.path }
    }
}

function Update-SwimRunManifest {
    param($Context)
    if (-not $Context) { return }
    $tmp = ''
    try {
        [void](Watch-SwimChildCapture $Context)
        $records = @()
        foreach ($child in $Context.Children) {
            Update-SwimChildState $child
            $records += $child.Public
        }
        $report = [ordered]@{
            version             = 1
            sport               = 'swimming'
            mode                = 'live'
            run_id              = $Context.RunId
            field_log_upload    = [bool]$Context.FieldLogUpload
            package_utc         = $Context.PackageUtc
            started_utc         = $Context.StartedUtc
            ended_utc           = $Context.EndedUtc
            status              = $Context.Status
            launcher_pid        = $PID
            launcher_exit_code  = $Context.LauncherExitCode
            browser_restarts    = [int]$Context.BrowserRestarts
            cos_restarts        = [int]$Context.CosRestarts
            log_complete        = [bool]$Context.LogComplete
            warnings            = @($Context.Warnings.ToArray())
            children            = $records
        }
        $tmp = Join-Path $Context.Directory ([guid]::NewGuid().ToString('N') + '.tmp')
        [IO.File]::WriteAllText($tmp, ($report | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))
        if ([IO.File]::Exists($Context.ManifestPath)) {
            [IO.File]::Replace($tmp, $Context.ManifestPath, [NullString]::Value)
        } else {
            [IO.File]::Move($tmp, $Context.ManifestPath)
        }
    } catch {
    } finally {
        if ($tmp -and [IO.File]::Exists($tmp)) {
            try { [IO.File]::Delete($tmp) } catch { }
        }
    }
}

function New-SwimRunLogContext {
    param(
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [string]$PackageRoot = '',
        [bool]$FieldLogUpload = $true,
        [bool]$MirrorConsole = $true
    )
    $runsRoot = Join-Path $DataRoot 'logs\runs'
    [void][IO.Directory]::CreateDirectory($runsRoot)
    Invoke-SwimLogRetention -RunsRoot $runsRoot -KeepCount 60

    $runId = 'run-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '-' + $PID + '-' + [guid]::NewGuid().ToString('N')
    $dir = Join-Path $runsRoot $runId
    [void][IO.Directory]::CreateDirectory($dir)

    $pkgUtc = ''
    if ($PackageRoot) {
        foreach ($cand in @('light-package.json', 'package-files.json')) {
            $p = Join-Path $PackageRoot $cand
            if (Test-Path -LiteralPath $p -PathType Leaf) {
                try {
                    $obj = Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
                    if ($obj -and $obj.packaged_utc) { $pkgUtc = [string]$obj.packaged_utc; break }
                } catch { }
            }
        }
    }

    $ctx = [pscustomobject]@{
        DataRoot         = $DataRoot
        RunsRoot         = $runsRoot
        RunId            = $runId
        Directory        = $dir
        ManifestPath     = (Join-Path $dir 'run.json')
        LauncherLog      = (Join-Path $dir 'launcher.log')
        PackageUtc       = $pkgUtc
        FieldLogUpload   = $FieldLogUpload
        StartedUtc       = [DateTime]::UtcNow.ToString('o')
        EndedUtc         = $null
        Status           = 'starting'
        LauncherExitCode = $null
        BrowserRestarts  = 0
        CosRestarts      = 0
        LogComplete      = $false
        MirrorConsole    = $MirrorConsole
        Children         = [Collections.Generic.List[object]]::new()
        Warnings         = [Collections.Generic.List[string]]::new()
    }
    [IO.File]::WriteAllText($ctx.LauncherLog, '', [Text.UTF8Encoding]::new($false))
    Update-SwimRunManifest $ctx
    return $ctx
}

function New-SwimChildStream {
    param([string]$Path)
    $pub = [ordered]@{
        path = $Path; state = 'not_started'; bytes = [long]0; error = $null
        drain_state = 'not_needed'; console_complete = $false
    }
    return [pscustomobject]@{
        Public = $pub; Destination = $null; Source = $null; Task = $null
        Tail = $null; TailOffset = [long]0
        Decoder = [Text.UTF8Encoding]::new($false, $false).GetDecoder()
        DecoderFlushed = $false; CaptureError = $null; DrainTask = $null
    }
}

function Start-SwimLoggedProcess {
    param(
        [Parameter(Mandatory = $true)]$Context,
        [Parameter(Mandatory = $true)][Diagnostics.ProcessStartInfo]$StartInfo,
        [Parameter(Mandatory = $true)][string]$Role
    )
    $safeRole = $Role -replace '[^A-Za-z0-9_.-]', '_'
    $stem = '{0:D2}-{1}' -f ($Context.Children.Count + 1), $safeRole
    $out = New-SwimChildStream (Join-Path $Context.Directory ($stem + '.stdout.log'))
    $err = New-SwimChildStream (Join-Path $Context.Directory ($stem + '.stderr.log'))
    $proc = New-Object Diagnostics.Process
    $proc.StartInfo = $StartInfo
    $pub = [ordered]@{
        role = $Role; pid = $null; state = 'starting'
        started_utc = $null; ended_utc = $null
        native_exit_code = $null; native_exit_hex = $null
        stop_requested = $false; error = $null
        stdout = $out.Public; stderr = $err.Public; log_complete = $false
    }
    $child = [pscustomobject]@{
        Process = $proc; Role = $Role; Owned = $false; Public = $pub
        Out = $out; Err = $err; Finalized = $false; Closing = $false
    }
    [void]$Context.Children.Add($child)
    Update-SwimRunManifest $Context

    foreach ($stream in @($out, $err)) {
        $stream.Destination = [IO.FileStream]::new($stream.Public.path, [IO.FileMode]::CreateNew,
            [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 4096, [IO.FileOptions]::None)
    }
    $StartInfo.UseShellExecute = $false
    $StartInfo.RedirectStandardOutput = $true
    $StartInfo.RedirectStandardError = $true
    if (-not $proc.Start()) { throw "无法启动子进程: $($StartInfo.FileName)" }

    $child.Owned = $true
    $pub.pid = $proc.Id
    $pub.started_utc = [DateTime]::UtcNow.ToString('o')
    $pub.state = 'running'
    $out.Source = $proc.StandardOutput.BaseStream
    $err.Source = $proc.StandardError.BaseStream
    foreach ($stream in @($out, $err)) {
        $stream.Task = $stream.Source.CopyToAsync($stream.Destination, 65536)
        $stream.Public.state = 'running'
    }
    Update-SwimRunManifest $Context
    return $proc
}

function Write-SwimChildConsole {
    param($Context, [int]$MaxBytesPerStream = 65536)
    if (Watch-SwimChildCapture $Context) { Update-SwimRunManifest $Context }
    if (-not $Context -or -not $Context.MirrorConsole) { return }
    foreach ($child in $Context.Children) {
        foreach ($stream in @($child.Out, $child.Err)) {
            if (-not $stream -or $stream.Public.console_complete -or -not [IO.File]::Exists($stream.Public.path)) { continue }
            try {
                if (-not $stream.Tail) {
                    $stream.Tail = [IO.FileStream]::new($stream.Public.path, [IO.FileMode]::Open,
                        [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite, 1)
                    $stream.Tail.Position = $stream.TailOffset
                }
                $avail = [Math]::Max([long]0, $stream.Tail.Length - $stream.Tail.Position)
                $count = [int][Math]::Min([long]$MaxBytesPerStream, $avail)
                if ($count -gt 0) {
                    $bytes = [byte[]]::new($count)
                    $read = $stream.Tail.Read($bytes, 0, $count)
                    $stream.TailOffset = $stream.Tail.Position
                    $chars = [char[]]::new($read + 2)
                    $len = $stream.Decoder.GetChars($bytes, 0, $read, $chars, 0, $false)
                    if ($len -gt 0) { [Console]::Out.Write([string]::new($chars, 0, $len)) }
                }
                if ($stream.Public.state -eq 'eof' -and $stream.Tail.Length -eq $stream.Tail.Position -and -not $stream.DecoderFlushed) {
                    $chars = [char[]]::new(4)
                    $len = $stream.Decoder.GetChars([byte[]]::new(0), 0, 0, $chars, 0, $true)
                    if ($len -gt 0) { [Console]::Out.Write([string]::new($chars, 0, $len)) }
                    $stream.DecoderFlushed = $true
                    $stream.Public.console_complete = $true
                }
            } catch { }
        }
    }
}

function Complete-SwimRunLogs {
    param($Context, [int]$LauncherExitCode = 0, [string]$Status = 'completed', [int]$DrainMs = 3000)
    if (-not $Context) { return }
    foreach ($child in $Context.Children) {
        if ($child.Finalized) { continue }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        while ($sw.ElapsedMilliseconds -lt $DrainMs) {
            [void](Watch-SwimChildCapture $Context)
            $pending = @($child.Out.Task, $child.Err.Task, $child.Out.DrainTask, $child.Err.DrainTask) |
                Where-Object { $null -ne $_ -and -not $_.IsCompleted }
            if (-not $pending.Count) { break }
            try { [void][Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$pending, 50) } catch { }
        }
        $child.Closing = $true
        foreach ($stream in @($child.Out, $child.Err)) {
            if ($stream.CaptureError) { $stream.Public.state = 'error' }
            elseif ($stream.Task -and $stream.Task.IsCompleted -and -not $stream.Task.IsFaulted) { $stream.Public.state = 'eof' }
            else { $stream.Public.state = 'incomplete' }
            foreach ($obj in @($stream.Source, $stream.Destination)) {
                if ($obj) { try { $obj.Dispose() } catch { } }
            }
            $stream.Public.bytes = Get-SwimLogFileLength $stream.Public.path
        }
        Write-SwimChildConsole $Context -MaxBytesPerStream 262144
        foreach ($stream in @($child.Out, $child.Err)) {
            if ($stream.Tail) { try { $stream.Tail.Dispose() } catch { }; $stream.Tail = $null }
        }
        Update-SwimChildState $child
        $child.Public.log_complete = ($child.Out.Public.state -eq 'eof' -and $child.Err.Public.state -eq 'eof')
        $child.Finalized = $true
    }
    $Context.LauncherExitCode = $LauncherExitCode
    $Context.Status = $Status
    if (-not $Context.EndedUtc) { $Context.EndedUtc = [DateTime]::UtcNow.ToString('o') }
    $allOk = $true
    foreach ($child in $Context.Children) { if (-not $child.Public.log_complete) { $allOk = $false } }
    $Context.LogComplete = $allOk
    Update-SwimRunManifest $Context
}
