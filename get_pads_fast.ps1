# ---------------------------------------------------------------------------
# get_pads_fast.ps1
# Downloads the PADS smartwatch dataset from PhysioNet's public Amazon S3 copy
# (usually much faster than the PhysioNet zip). No AWS account is needed:
# --no-sign-request means an anonymous, read-only download.
#
# Run in PowerShell (VPN on helps):
#   powershell -ExecutionPolicy Bypass -File .\get_pads_fast.ps1
#
# If it stops, run it again: "sync" only fetches the files that are missing.
# ---------------------------------------------------------------------------
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dest = Join-Path $here "data\pads"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$py = "python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $py = "py" }

Write-Host "1/2 Installing the free AWS command-line tool (one time)..."
& $py -m pip install --quiet --upgrade awscli

Write-Host "2/2 Downloading PADS into $dest ..."
& $py -m awscli s3 sync --no-sign-request `
    "s3://physionet-open/parkinsons-disease-smartwatch/1.0.0/" "$dest" `
    --exclude "preprocessed/*"

$n = (Get-ChildItem -Path $dest -Recurse -Filter "*_LeftWrist.txt" | Measure-Object).Count
$p = (Get-ChildItem -Path $dest -Recurse -Filter "patient_*.json" | Measure-Object).Count
Write-Host ""
Write-Host "Done. Left-wrist files: $n (expect about 5,000)   patient files: $p (expect 469)"
Write-Host "Tell Claude 'done'."
