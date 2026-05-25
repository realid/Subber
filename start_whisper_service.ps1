$ErrorActionPreference = "Stop"

$root = "D:\ai\whisper"
$python = "D:\ai\demucs\.venv\Scripts\python.exe"
$service = Join-Path $root "whisper_remote_service.py"
$existing = Get-CimInstance Win32_Process |
    Where-Object {
        ($_.Name -like "python*.exe") -and
        ($_.CommandLine -like "*whisper_remote_service.py*")
    }
if ($existing) {
    exit 0
}

$run = Join-Path $root "run_whisper_service.ps1"
$body = @"
`$env:PYTHONUTF8 = "1"
`$env:PYTHONIOENCODING = "utf-8"
& '$python' '$service' *> 'D:\ai\whisper\whisper_service.log'
"@
Set-Content -Encoding UTF8 $run $body

$command = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $run"
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $command
    CurrentDirectory = $root
}
if ($result.ReturnValue -ne 0) {
    throw "failed to create Whisper service process: $($result.ReturnValue)"
}
Write-Host "started Whisper service wrapper pid $($result.ProcessId)"
