$ErrorActionPreference = 'Stop'
$dashboardRoot = $PSScriptRoot
$dashboardPort = 8770
if (Get-NetTCPConnection -State Listen -LocalPort $dashboardPort -ErrorAction SilentlyContinue) {
    Write-Host "Port $dashboardPort is already listening. Open http://127.0.0.1:$dashboardPort/"
    exit 0
}
$dashboardPython = (Get-Command python -ErrorAction Stop).Source
$dashboardProcess = Start-Process -WindowStyle Hidden -FilePath $dashboardPython -ArgumentList @('-B', ('"' + (Join-Path $dashboardRoot 'server.py') + '"'), '--port', $dashboardPort) -RedirectStandardOutput (Join-Path $dashboardRoot 'monitor.stdout.log') -RedirectStandardError (Join-Path $dashboardRoot 'monitor.stderr.log') -PassThru
$dashboardProcess.Id | Set-Content (Join-Path $dashboardRoot 'server.pid')
$dashboardReady = $false
for ($dashboardAttempt = 0; $dashboardAttempt -lt 20; $dashboardAttempt++) {
    $dashboardProcess.Refresh()
    if ($dashboardProcess.HasExited) {
        $dashboardFailure = Get-Content (Join-Path $dashboardRoot 'monitor.stderr.log') -Tail 12 -ErrorAction SilentlyContinue
        throw "Training monitor exited during startup: $dashboardFailure"
    }
    try {
        $dashboardHealth = Invoke-RestMethod -Uri "http://127.0.0.1:$dashboardPort/api/health" -TimeoutSec 1
        if ($dashboardHealth.ok -and $dashboardHealth.read_only) { $dashboardReady = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 250
}
if (-not $dashboardReady) { throw "Training monitor did not become ready. See dashboard/monitor.stderr.log (PID $($dashboardProcess.Id))." }
Write-Host "Training monitor ready: http://127.0.0.1:$dashboardPort/ (PID $($dashboardProcess.Id))"
