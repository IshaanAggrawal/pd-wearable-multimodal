# ---------------------------------------------------------------------------
# run_final.ps1  -  makes both projects final, using your GPU for the deep-learning parts.
#
#   1. installs packages (and a CUDA build of PyTorch if your GPU isn't visible yet)
#   2. wearable: 1D-CNN + Integrated Gradients on PADS  (PD vs HC, PD vs DD)
#   3. speech:   spectrogram CNN + Grad-CAM  (vowel /a/ and reading task)
#   4. re-runs both notebooks so every result, plot and CNN number is saved inside them
#
# Run in PowerShell from this folder:
#   powershell -ExecutionPolicy Bypass -File .\run_final.ps1
# Everything is logged to run_final_log.txt. Expect 30-90 minutes.
# ---------------------------------------------------------------------------
$ErrorActionPreference = "Continue"
$wearable = Split-Path -Parent $MyInvocation.MyCommand.Path
$speech = (Resolve-Path (Join-Path $wearable "..\..\pd-speech-xai")).Path
Start-Transcript -Path (Join-Path $wearable "run_final_log.txt") -Force

$py = "python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $py = "py" }
& $py --version

Write-Host "`n=== 1/4 packages ==="
& $py -m pip install --quiet -r (Join-Path $speech "requirements.txt")
& $py -m pip install --quiet -r (Join-Path $wearable "requirements.txt")
& $py -m pip install --quiet jupyter nbconvert ipykernel

# GPU check: if there is an NVIDIA GPU but PyTorch can't see it, install a CUDA build
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$cuda = & $py -c "import torch; print(torch.cuda.is_available())"
Write-Host "NVIDIA GPU present: $hasNvidia   PyTorch sees CUDA: $cuda"
if ($hasNvidia -and $cuda -ne "True") {
    foreach ($cu in @("cu128", "cu126", "cu121")) {
        Write-Host "Installing PyTorch for CUDA ($cu)..."
        & $py -m pip install --quiet --force-reinstall torch --index-url "https://download.pytorch.org/whl/$cu"
        $cuda = & $py -c "import torch; print(torch.cuda.is_available())"
        if ($cuda -eq "True") { break }
    }
}
& $py -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'running on CPU')"

Write-Host "`n=== 2/4 wearable: 1D-CNN + Integrated Gradients ==="
Set-Location $wearable
& $py scripts/02_imu_cnn_ig.py --pads-root data/pads --label-mode pd_vs_hc --epochs 30
& $py scripts/02_imu_cnn_ig.py --pads-root data/pads --label-mode pd_vs_dd --epochs 30

Write-Host "`n=== 3/4 speech: spectrogram CNN + Grad-CAM ==="
Set-Location $speech
& $py scripts/04_train_cnn_gradcam.py --task vowel_a --epochs 40 --out results/cnn
& $py scripts/04_train_cnn_gradcam.py --task reading --epochs 40 --out results/cnn_reading

Write-Host "`n=== 4/4 re-running both notebooks (saves all outputs) ==="
Set-Location (Join-Path $speech "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_speech_walkthrough.ipynb
Set-Location (Join-Path $wearable "notebooks")
& $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_wearable_walkthrough.ipynb

Write-Host "`nALL DONE. Tell Claude 'done' - it will read the results and update the READMEs."
Stop-Transcript
