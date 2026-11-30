# ASTRA over TCP (three processes on loopback) with the native C kernels.
# Usage: .\run_tcp.ps1 [-Smoke] [-Python python] [-DataDir ..\data\tcp]
param(
    [switch]$Smoke,
    [string]$Python = $(if ($env:PYTHON) { $env:PYTHON } else { "python" }),
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$repoRoot = Split-Path -Parent $here
$res = Join-Path $repoRoot "results"
if (-not $DataDir) {
    $DataDir = Join-Path $repoRoot "data\tcp"
}
New-Item -ItemType Directory -Force $res | Out-Null
New-Item -ItemType Directory -Force $DataDir | Out-Null

$env:ASTRA_KERNEL = "native"
if (-not $env:ASTRA_LIBSODIUM) {
    $localSodium = Join-Path $here "libsodium.dll"
    if (Test-Path $localSodium) {
        $env:ASTRA_LIBSODIUM = $localSodium
    }
}

Push-Location $here
try {
    if ($Smoke) {
        & $Python -X utf8 tcp_astra.py run --sizes 1e5 1e6 --queries 6 --data $DataDir --out (Join-Path $res "smoke_tcp.json")
    } else {
        & $Python -X utf8 tcp_astra.py run --sizes 1e5 1e6 1e7 1e8 --queries 30 --data $DataDir --out (Join-Path $res "results_tcp.json")
    }
} finally {
    Pop-Location
}
