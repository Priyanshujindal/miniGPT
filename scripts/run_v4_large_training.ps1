param(
    [int]$Epochs = 3,
    [switch]$Resume
)

$resumeFlag = if ($Resume) { "--resume" } else { "" }

$Host.UI.RawUI.WindowTitle = "MiniGPT V4-Large Training ($Epochs Epoch(s))"
Write-Host "==========================================================" -ForegroundColor Magenta
Write-Host "     MINIGPT V4-LARGE TRAINING (50,000+ DIALOGUES)        " -ForegroundColor Magenta
Write-Host "==========================================================" -ForegroundColor Magenta
Write-Host ""
Write-Host "Architecture: 12.3M Parameters (6 Layers, 6 Heads, 384 Dim)" -ForegroundColor Yellow
Write-Host "Context Window: 256 Tokens (2x longer)" -ForegroundColor Yellow
Write-Host "Dataset: 48,437 Training Dialogues ($Epochs Full Pass(es))" -ForegroundColor Yellow
if ($Resume) {
    Write-Host "Mode: RESUMING FROM LATEST CHECKPOINT" -ForegroundColor Green
}
Write-Host ""
Write-Host "Working Directory: $PSScriptRoot\.."
Set-Location "$PSScriptRoot\.."
$env:PYTHONPATH = "."
if ($Resume) {
    .\.venv\Scripts\python.exe -u training/train_v4_large.py --resume --epochs $Epochs
} else {
    .\.venv\Scripts\python.exe -u training/train_v4_large.py --epochs $Epochs
}
Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "         V4-LARGE TRAINING COMPLETE!                      " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Read-Host "Press Enter to exit..."
