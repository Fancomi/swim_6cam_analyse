<#
独立应用浏览器窗口托管模块（仿 lidar_projects/scripts/run/_managed_browser.ps1）。

使用独立的 --user-data-dir 与 --app=<url> 拉起 Chrome 或 Edge 应用窗口，
并通过 Win32 Job Object（JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE）绑定到当前启动器进程：
  - 启动器/主程序退出（包括直接关闭控制台黑框）时，内核自动关闭该浏览器窗口；
  - 用户主动关闭该浏览器窗口时，由调用方触发后端优雅停机并收尾录像。
#>

function ConvertTo-SwimProcessArg {
    param([AllowEmptyString()][string]$Value)
    if ($null -eq $Value) { return '""' }
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '"', '\"') + '"'
}

function Find-SwimBrowser {
    if ($env:SWIM_BROWSER) {
        $browser = Get-Item -LiteralPath $env:SWIM_BROWSER -ErrorAction Stop
        if ($browser.PSIsContainer) { throw 'SWIM_BROWSER 必须指向浏览器可执行文件。' }
        return $browser.FullName
    }
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:LOCALAPPDATA)) {
        if (-not $base) { continue }
        foreach ($relative in @('Google\Chrome\Application\chrome.exe', 'Microsoft\Edge\Application\msedge.exe')) {
            $browser = Join-Path $base $relative
            if (Test-Path -LiteralPath $browser -PathType Leaf) { return $browser }
        }
    }
    throw '未找到 Chrome 或 Edge，请安装其一或设置环境变量 SWIM_BROWSER。'
}

function Initialize-SwimBrowserOwner {
    if ('SwimManagedBrowser' -as [type]) { return }
    Add-Type -ErrorAction Stop -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

public static class SwimManagedBrowser
{
    private const uint KillOnJobClose = 0x2000;
    private const int ExtendedLimitInformation = 9;
    private const int JobListAttribute = 0x2000D;
    private const uint CreateSuspended = 0x00000004;
    private const uint ExtendedStartupInfoPresent = 0x00080000;
    private static readonly ConditionalWeakTable<Process, SafeFileHandle> Jobs =
        new ConditionalWeakTable<Process, SafeFileHandle>();

    [StructLayout(LayoutKind.Sequential)]
    private struct JobLimits
    {
        public long ProcessTime, JobTime;
        public uint Flags;
        public UIntPtr MinimumWorkingSet, MaximumWorkingSet;
        public uint ActiveProcesses;
        public UIntPtr Affinity;
        public uint PriorityClass, SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JobIoCounters
    {
        public ulong ReadOperations, WriteOperations, OtherOperations;
        public ulong ReadBytes, WriteBytes, OtherBytes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedJobLimits
    {
        public JobLimits Basic;
        public JobIoCounters Io;
        public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StartupInfo
    {
        public uint Size;
        public IntPtr Reserved, Desktop, Title;
        public uint X, Y, Width, Height, Columns, Rows, Fill, Flags;
        public ushort ShowWindow, ReservedBytes;
        public IntPtr ReservedData, StandardInput, StandardOutput, StandardError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedStartupInfo
    {
        public StartupInfo Startup;
        public IntPtr Attributes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessInformation
    {
        public IntPtr Process, Thread;
        public int ProcessId, ThreadId;
    }

    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern SafeFileHandle CreateJobObjectW(IntPtr security, IntPtr name);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(SafeFileHandle job, int informationClass,
        ref ExtendedJobLimits limits, int length);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, int flags, ref UIntPtr size);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool UpdateProcThreadAttribute(IntPtr list, uint flags, IntPtr attribute, IntPtr value,
        UIntPtr size, IntPtr previousValue, IntPtr returnSize);

    [DllImport("kernel32.dll")]
    private static extern void DeleteProcThreadAttributeList(IntPtr list);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, ExactSpelling = true, SetLastError = true)]
    private static extern bool CreateProcessW(string binary, StringBuilder commandLine, IntPtr processSecurity,
        IntPtr threadSecurity, bool inheritHandles, uint flags, IntPtr environment, string directory,
        ref ExtendedStartupInfo startup, out ProcessInformation created);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint ResumeThread(SafeFileHandle thread);

    private static Win32Exception Failed(string operation)
    {
        int error = Marshal.GetLastWin32Error();
        return new Win32Exception(error, operation + ": " + new Win32Exception(error).Message);
    }

    public static Process Start(string binary, string arguments)
    {
        SafeFileHandle job = CreateJobObjectW(IntPtr.Zero, IntPtr.Zero);
        IntPtr attributes = IntPtr.Zero;
        IntPtr jobList = IntPtr.Zero;
        bool initialized = false;
        try
        {
            if (job.IsInvalid) throw Failed("CreateJobObject");
            var limits = new ExtendedJobLimits { Basic = new JobLimits { Flags = KillOnJobClose } };
            if (!SetInformationJobObject(job, ExtendedLimitInformation, ref limits, Marshal.SizeOf(typeof(ExtendedJobLimits))))
                throw Failed("SetInformationJobObject");

            UIntPtr size = UIntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref size);
            if (size == UIntPtr.Zero) throw Failed("Size process attribute list");
            attributes = Marshal.AllocHGlobal(checked((int)size.ToUInt64()));
            if (!InitializeProcThreadAttributeList(attributes, 1, 0, ref size))
                throw Failed("Initialize process attribute list");
            initialized = true;
            jobList = Marshal.AllocHGlobal(IntPtr.Size);
            Marshal.WriteIntPtr(jobList, job.DangerousGetHandle());
            if (!UpdateProcThreadAttribute(attributes, 0, new IntPtr(JobListAttribute), jobList,
                    new UIntPtr((uint)IntPtr.Size), IntPtr.Zero, IntPtr.Zero))
                throw Failed("Set browser job attribute");

            var info = new ExtendedStartupInfo { Attributes = attributes };
            info.Startup.Size = (uint)Marshal.SizeOf(typeof(ExtendedStartupInfo));
            var commandLine = new StringBuilder("\"" + binary + "\" " + arguments);
            ProcessInformation created;
            if (!CreateProcessW(binary, commandLine, IntPtr.Zero, IntPtr.Zero, false,
                    ExtendedStartupInfoPresent | CreateSuspended, IntPtr.Zero, null, ref info, out created))
                throw Failed("Create private browser process");

            using (var nativeProcess = new SafeFileHandle(created.Process, true))
            using (var thread = new SafeFileHandle(created.Thread, true))
            {
                var browser = Process.GetProcessById(created.ProcessId);
                try
                {
                    if (browser.Handle == IntPtr.Zero) throw Failed("Open private browser process");
                    if (ResumeThread(thread) == uint.MaxValue) throw Failed("Start private browser thread");
                    Jobs.Add(browser, job);
                    job = null;
                    return browser;
                }
                catch
                {
                    browser.Dispose();
                    throw;
                }
            }
        }
        finally
        {
            if (initialized) DeleteProcThreadAttributeList(attributes);
            if (jobList != IntPtr.Zero) Marshal.FreeHGlobal(jobList);
            if (attributes != IntPtr.Zero) Marshal.FreeHGlobal(attributes);
            if (job != null) job.Dispose();
        }
    }

    public static void Release(Process browser)
    {
        SafeFileHandle job;
        if (!Jobs.TryGetValue(browser, out job)) return;
        Jobs.Remove(browser);
        job.Dispose();
    }
}
'@
}

function Start-SwimBrowser([string]$Binary, [string]$Page, [string]$Profile) {
    $arguments = @(
        "--user-data-dir=$Profile",
        "--app=$Page",
        '--start-maximized',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-background-mode'
    )
    if ([IO.Path]::GetFileName($Binary) -ieq 'msedge.exe') {
        $defaultProfile = [IO.Directory]::CreateDirectory((Join-Path $Profile 'Default'))
        $prefPath = Join-Path $defaultProfile.FullName 'Preferences'
        $prefJson = '{"edge_mouse_gesture":{"enabled":false}}'
        [IO.File]::WriteAllText($prefPath, $prefJson, [Text.UTF8Encoding]::new($false))
    }
    Initialize-SwimBrowserOwner
    $command = ($arguments | ForEach-Object { ConvertTo-SwimProcessArg $_ }) -join ' '
    return [SwimManagedBrowser]::Start($Binary, $command)
}

function Close-SwimBrowser([Diagnostics.Process]$Process) {
    if ($null -eq $Process) { return }
    try {
        if (-not $Process.HasExited) {
            [void]$Process.CloseMainWindow()
            if (-not $Process.WaitForExit(2000)) {
                if (-not $Process.HasExited) { $Process.Kill() }
                [void]$Process.WaitForExit(3000)
            }
        }
    } finally {
        try { [SwimManagedBrowser]::Release($Process) }
        finally { $Process.Dispose() }
    }
}

function Remove-SwimBrowserProfile([string]$Profile) {
    if ([string]::IsNullOrWhiteSpace($Profile)) { return }
    $tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
    for ($attempt = 0; $attempt -lt 8; $attempt++) {
        $dir = Get-Item -LiteralPath $Profile -Force -ErrorAction SilentlyContinue
        if (-not $dir) { return }
        if ($dir -isnot [IO.DirectoryInfo] -or
            $dir.Parent.FullName.TrimEnd('\') -ine $tempRoot -or
            $dir.Name -cnotmatch '^swim-app-window-[a-f0-9]{16}$' -or
            ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            return
        }
        try {
            [IO.Directory]::Delete($dir.FullName, $true)
            return
        } catch {
            Start-Sleep -Milliseconds 150
        }
    }
}
