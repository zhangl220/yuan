$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$listeners = @(Get-NetTCPConnection -State Listen -LocalPort 5001 -ErrorAction SilentlyContinue)
foreach ($backendProcessId in ($listeners.OwningProcess | Sort-Object -Unique)) {
    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $backendProcessId"
    if ($processInfo.Name -notmatch '^python(w)?\.exe$' -or
        $processInfo.CommandLine -notmatch '(run_backend_clean|backend_runner|start|app)\.py') {
        throw 'Port 5001 is owned by an unrecognised process; it was not stopped.'
    }
    Stop-Process -Id $backendProcessId -Force
}
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
$taskRunDir = Join-Path $projectRoot '.run'
New-Item -ItemType Directory -Force -Path $taskRunDir | Out-Null
$backend = Start-Process -FilePath $pythonExe -ArgumentList 'run_backend_clean.py' -WorkingDirectory $projectRoot `
    -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRunDir 'food-service-backend.out.log') `
    -RedirectStandardError (Join-Path $taskRunDir 'food-service-backend.err.log') -PassThru
Set-Content -LiteralPath (Join-Path $taskRunDir 'food-service-backend.pid') -Value $backend.Id -Encoding ASCII
Write-Output "Backend started. Launcher PID: $($backend.Id)"
