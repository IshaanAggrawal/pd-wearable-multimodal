# ---------------------------------------------------------------------------
# download_data.ps1
# Downloads the two public datasets this project uses into the data\ folder.
#
#   PADS       (PhysioNet)  ~735 MB zip  -> data\pads\
#   PPG-DaLiA  (UCI)        ~2.7 GB zip  -> data\dalia\
#
# How to run (in PowerShell, from this folder):
#   powershell -ExecutionPolicy Bypass -File .\download_data.ps1
#
# Needs about 10 GB of free disk space while unzipping. Zips are deleted after.
# If the download stops, just run the script again: curl resumes where it left off.
# ---------------------------------------------------------------------------
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$data = Join-Path $here "data"
New-Item -ItemType Directory -Force -Path $data | Out-Null

function Get-Zip($url, $zipPath) {
    Write-Host "Downloading $url"
    curl.exe -L --retry 5 --retry-delay 5 -C - -o $zipPath $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
}

# ---------- 1) PADS smartwatch dataset ----------
$padsDir = Join-Path $data "pads"
if (-not (Get-ChildItem -Path $padsDir -Recurse -Filter "patient_001.json" -ErrorAction SilentlyContinue)) {
    $padsZip = Join-Path $data "pads.zip"
    Get-Zip "https://physionet.org/content/parkinsons-disease-smartwatch/get-zip/1.0.0/" $padsZip
    New-Item -ItemType Directory -Force -Path $padsDir | Out-Null
    Write-Host "Unzipping PADS (10,000+ small files, takes a few minutes)..."
    tar.exe -xf $padsZip -C $padsDir
    Remove-Item $padsZip
} else { Write-Host "PADS already there, skipping." }

# ---------- 2) PPG-DaLiA ----------
$daliaDir = Join-Path $data "dalia"
if (-not (Get-ChildItem -Path $daliaDir -Recurse -Filter "S1.pkl" -ErrorAction SilentlyContinue)) {
    $daliaZip = Join-Path $data "dalia.zip"
    Get-Zip "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip" $daliaZip
    New-Item -ItemType Directory -Force -Path $daliaDir | Out-Null
    Write-Host "Unzipping PPG-DaLiA..."
    tar.exe -xf $daliaZip -C $daliaDir
    Remove-Item $daliaZip
    # the UCI zip may contain another zip (e.g. PPG_FieldStudy.zip) -> unzip that too
    for ($round = 0; $round -lt 2; $round++) {
        if (Get-ChildItem -Path $daliaDir -Recurse -Filter "S1.pkl" -ErrorAction SilentlyContinue) { break }
        Get-ChildItem -Path $daliaDir -Recurse -Filter "*.zip" |
            Where-Object { $_.Name -notmatch "_E4" -and $_.Name -notmatch "RespiBAN" } |
            ForEach-Object {
                Write-Host "  inner zip: $($_.Name)"
                tar.exe -xf $_.FullName -C $_.DirectoryName
                Remove-Item $_.FullName
            }
    }
} else { Write-Host "PPG-DaLiA already there, skipping." }

$p = (Get-ChildItem -Path $padsDir -Recurse -Filter "*_LeftWrist.txt" | Measure-Object).Count
$d = (Get-ChildItem -Path $daliaDir -Recurse -Filter "S*.pkl" | Measure-Object).Count
Write-Host ""
Write-Host "Done. PADS wrist files: $p (expect ~5,000)   DaLiA subject files: $d (expect 15)"
