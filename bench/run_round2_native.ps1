# ASTRA and the SimplePIR baseline measured with the native single-threaded C kernels.
# Usage: .\run_round2_native.ps1 [-Smoke] [-Python python]
param(
    [switch]$Smoke,
    [string]$Python = $(if ($env:PYTHON) { $env:PYTHON } else { "python" })
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$repoRoot = Split-Path -Parent $here
$res = Join-Path $repoRoot "results"
New-Item -ItemType Directory -Force $res | Out-Null

$env:ASTRA_KERNEL = "native"
if (-not $env:ASTRA_LIBSODIUM) {
    $localSodium = Join-Path $here "libsodium.dll"
    if (Test-Path $localSodium) {
        $env:ASTRA_LIBSODIUM = $localSodium
    }
}

Push-Location (Join-Path $here "native")
try {
    gcc -O3 -march=native -static-libgcc -shared -o astra_native.dll astra_native.c
    if (-not $?) { throw "native build failed" }
} finally {
    Pop-Location
}

Push-Location $here
try {
    if ($Smoke) {
        & $Python -X utf8 bench_round1.py --sizes 1e5 --reps 6 --real --out (Join-Path $res "smoke_round2_native.json")
        & $Python -X utf8 baselines_round1.py --schemes onesrv --sizes 1e5 --reps 6 --tests 3 --out (Join-Path $res "smoke_baselines_round2_native.json")
    } else {
        & $Python -X utf8 bench_round1.py --sizes 1e5 1e6 1e7 1e8 --reps 30 --real --out (Join-Path $res "results_round2_native.json")
        & $Python -X utf8 baselines_round1.py --schemes onesrv --sizes 1e5 1e6 1e7 1e8 --reps 20 --tests 10 --out (Join-Path $res "results_baselines_round2_native.json")
    }
} finally {
    Pop-Location
}
