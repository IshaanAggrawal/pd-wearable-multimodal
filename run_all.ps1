# ---------------------------------------------------------------------------
# run_all.ps1
# Installs the Python packages and runs BOTH notebooks on the real data.
# The notebooks are saved with their outputs, so you can open them afterwards
# and read every table and plot.
#
# Run this AFTER download_data.ps1 has finished:
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#
# Takes roughly 20-40 minutes on a laptop (PADS features are the slow part).
# A log is written to run_all_log.txt in this folder.
# ---------------------------------------------------------------------------
$ErrorActionPreference = "Continue"
$wearable = Split-Path -Parent $MyInvocation.MyCommand.Path
$speech = Join-Path $wearable "..\..\pd-speech-xai" | Resolve-Path
Start-Transcript -Path (Join-Path $wearable "run_all_log.txt") -Force

# use "python" if it exists, otherwise the Windows "py" launcher
$py = "python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $py = "py" }
& $py --version

Write-Host "`n=== 1/3 installing packages ==="
& $py -m pip install --quiet -r (Join-Path $speech "requirements.txt")
& $py -m pip install --quiet -r (Join-Path $wearable "requirements.txt")
& $py -m pip install --quiet jupyter nbconvert ipykernel

Write-Host "`n=== 2/3 speech notebook ==="
Set-Location (Join-Path $speech "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_speech_walkthrough.ipynb

Write-Host "`n=== 3/3 wearable notebook ==="
Set-Location (Join-Path $wearable "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_wearable_walkthrough.ipynb

Write-Host "`nALL DONE. Results: results\notebook\summary_for_interview.csv in each project."
Stop-Transcript
