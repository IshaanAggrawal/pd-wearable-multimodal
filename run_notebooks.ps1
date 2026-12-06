# run_notebooks.ps1 - re-run both notebooks only (no CNN retraining), saving every table AND plot.
#   powershell -ExecutionPolicy Bypass -File .\run_notebooks.ps1
$ErrorActionPreference = "Continue"
$wearable = Split-Path -Parent $MyInvocation.MyCommand.Path
$speech = (Resolve-Path (Join-Path $wearable "..\..\pd-speech-xai")).Path
$py = "python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $py = "py" }
Set-Location (Join-Path $speech "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_speech_walkthrough.ipynb
Set-Location (Join-Path $wearable "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_wearable_walkthrough.ipynb
Write-Host "`nDONE - tell Claude."
