[CmdletBinding()]
param(
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [ValidateRange(1, 65535)][int]$OrientationPort = 8186,
    [switch]$Cpu,
    [switch]$NoBrowser,
    [switch]$UseInstalledPython
)

$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
$runtime = Join-Path $root 'offline-runtime'
$server = Join-Path $runtime 'llama-vulkan\llama-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    $runtime = Join-Path $root 'outputs\four-class'
    $server = Join-Path $runtime 'llama-vulkan\llama-server.exe'
}
$weights = Join-Path $runtime 'Qwen3VL-4B-Instruct-Q4_K_M.gguf'
$projector = Join-Path $runtime 'mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf'
foreach ($file in @($server, $weights, $projector)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw 'Four-condition assets are missing. Extract Fashion-Vision-AI-Windows.zip and run Start-Demo.cmd in the extracted folder.'
    }
}
if ($Port -eq $OrientationPort -or (Get-NetTCPConnection -LocalPort $Port,$OrientationPort -State Listen -ErrorAction SilentlyContinue)) {
    throw "Both local ports $Port and $OrientationPort must be free. Close the other demo or pass -Port and -OrientationPort."
}

$launcher = Get-Command py.exe -ErrorAction SilentlyContinue
if (-not $launcher) { throw 'Install Python 3.13 for Windows and enable the Python launcher (py.exe).' }
if ($UseInstalledPython) {
    $python = (& $launcher.Source -3.13 -c 'import sys; print(sys.executable)')
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 is required.' }
} else {
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        & $launcher.Source -3.13 -m venv (Join-Path $root '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 is required to create the demo environment.' }
    }
    $requirements = Join-Path $root 'requirements-demo.txt'
    $requirementsHash = (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash
    $installedStamp = Join-Path $root '.venv\demo-requirements.sha256'
    if (-not (Test-Path -LiteralPath $installedStamp) -or (Get-Content -LiteralPath $installedStamp -Raw).Trim() -ne $requirementsHash) {
        & $python -m pip install --disable-pip-version-check -r $requirements
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Restore your internet connection and rerun Start-Demo.cmd.' }
        Set-Content -LiteralPath $installedStamp -Value $requirementsHash -Encoding Ascii
    }
}

$logDir = Join-Path $root 'logs'
New-Item -Path $logDir -ItemType Directory -Force | Out-Null
$key = [guid]::NewGuid().ToString('N')
$accelerator = @('--n-gpu-layers', 99)
if ($Cpu) { $accelerator = @('--n-gpu-layers', 0, '--no-mmproj-offload') }
$servers = @()
$env:FASHION_VISION_ORIENTATION_PORT = $OrientationPort
$env:FASHION_VISION_ORIENTATION_KEY = $key

function Wait-ForHealth($process, $url, $headers, $isReady, $log) {
    $deadline = (Get-Date).AddSeconds(150)
    while ((Get-Date) -lt $deadline) {
        if ($process.HasExited) { throw "Local server exited. See $log." }
        try {
            $health = Invoke-RestMethod -Uri $url -Headers $headers -TimeoutSec 3
            if (& $isReady $health) { return }
        } catch {
            Start-Sleep -Milliseconds 700
            continue
        }
        Start-Sleep -Milliseconds 700
    }
    throw "Local server did not become ready. See $log."
}

Push-Location -LiteralPath $root
try {
    $orientationLog = Join-Path $logDir 'orientation.stderr.log'
    $orientationArguments = @(
        '--model', ('"{0}"' -f $weights), '--mmproj', ('"{0}"' -f $projector),
        '--host', '127.0.0.1', '--port', $OrientationPort, '--api-key', $key,
        '--ctx-size', '3072', '--parallel', '1',
        '--alias', 'fashion-vision-qwen'
    ) + $accelerator
    $orientation = Start-Process -FilePath $server -ArgumentList $orientationArguments -WindowStyle Hidden -PassThru -RedirectStandardError $orientationLog -RedirectStandardOutput (Join-Path $logDir 'orientation.stdout.log')
    $servers += $orientation
    Write-Host 'Loading the orientation model...'
    Wait-ForHealth $orientation "http://127.0.0.1:$OrientationPort/health" @{Authorization = "Bearer $key"} { param($health) $health.status -eq 'ok' } $orientationLog

    $apiLog = Join-Path $logDir 'demo.stderr.log'
    $api = Start-Process -FilePath $python -ArgumentList @(
        '-m', 'uvicorn', 'api:app', '--host', '127.0.0.1', '--port', $Port
    ) -WindowStyle Hidden -PassThru -WorkingDirectory $root -RedirectStandardError $apiLog -RedirectStandardOutput (Join-Path $logDir 'demo.stdout.log')
    $servers += $api
    $local = "http://127.0.0.1:$Port"
    Wait-ForHealth $api "$local/health" @{} { param($health) $health.status -eq 'ready' -and @($health.classes).Count -eq 4 } $apiLog
    Write-Host "All four conditions available at $local/demo/"
    Write-Host 'Press Ctrl+C here to close both local servers.'
    if (-not $NoBrowser) { Start-Process "$local/demo/" }
    while (-not $api.HasExited) { Start-Sleep -Seconds 1 }
    throw "The demo server stopped. See $apiLog."
} finally {
    foreach ($process in $servers) {
        if (-not $process.HasExited) { Stop-Process -InputObject $process -ErrorAction SilentlyContinue }
        $process.Dispose()
    }
    Remove-Item Env:FASHION_VISION_ORIENTATION_PORT, Env:FASHION_VISION_ORIENTATION_KEY -ErrorAction SilentlyContinue
    Pop-Location
}
