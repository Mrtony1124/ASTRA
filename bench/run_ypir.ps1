# YPIR+SP (Menon and Wu, USENIX Security 2024; authors' code, commit a73e550) retrieving one row of the ASTRA tag
# matrix: k rows of w bytes = 8w bits, as in the SimplePIR and DPF baselines. 5 trials after a warm-up trial.
# Usage: .\run_ypir.ps1 [-YpirBin path\to\ypir\target\release\run.exe]
param(
    [string]$YpirBin = $(if ($env:YPIR_BIN) { $env:YPIR_BIN } else { "" })
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$repoRoot = Split-Path -Parent $here
$out = Join-Path $repoRoot "results\ypir"
New-Item -ItemType Directory -Force $out | Out-Null

if (-not $YpirBin) {
    $YpirBin = Join-Path $repoRoot "ypir\target\release\run.exe"
}
if (-not (Test-Path $YpirBin)) {
    throw "YPIR binary not found at '$YpirBin'. Build github.com/menonsamir/ypir (commit a73e550) and pass -YpirBin or set `$env:YPIR_BIN."
}

$sizes = @(
    @{ m = "1e5"; k = 895;   w = 1152 },
    @{ m = "1e6"; k = 2829;  w = 3344 },
    @{ m = "1e7"; k = 8945;  w = 9984 },
    @{ m = "1e8"; k = 28285; w = 30112 }
)

foreach ($s in $sizes) {
    $bits = 8 * $s.w
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $YpirBin $s.k $bits 1 5 (Join-Path $out "ypir_sp_$($s.m).json") --is-simplepir *> (Join-Path $out "ypir_sp_$($s.m).log")
    "{0}: k={1} w={2} exit={3} wall={4:N1}s" -f $s.m, $s.k, $s.w, $LASTEXITCODE, $sw.Elapsed.TotalSeconds
}
