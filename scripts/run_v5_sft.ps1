<#
.SYNOPSIS
    Run MiniGPT V5 Stage 2 Instruction Fine-Tuning (SFT) (~35.8M parameters)
    Trained on 50,000+ Alpaca & conversational dialogues.

.DESCRIPTION
    Activates .venv and launches training/train_v5_sft.py.
    Loads pretrained weights from checkpoints_tokenizer_v5/pretrain/best.pt.
    Checkpoints saved to checkpoints_tokenizer_v5/sft/

.PARAMETER MaxSteps
    Total number of SFT steps (default: 3000).

.PARAMETER Epochs
    Optional full epochs over the entire conversation dataset.

.PARAMETER Resume
    Resume from the latest SFT checkpoint if interrupted.

.EXAMPLE
    .\scripts\run_v5_sft.ps1
    .\scripts\run_v5_sft.ps1 -Resume
    .\scripts\run_v5_sft.ps1 -Epochs 2
#>

param(
    [int]$MaxSteps = 3000,
    [int]$Epochs = 0,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  MINIGPT V5: INSTRUCTION FINE-TUNING (SFT) (~35.8M PARAMETERS)" -ForegroundColor Cyan
Write-Host "  Base: Wikipedia Pretrained Weights (checkpoints_tokenizer_v5/pretrain/best.pt)" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

# Activate Virtual Environment
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment (.venv)..." -ForegroundColor Green
    & ".\.venv\Scripts\Activate.ps1"
} else {
    Write-Host "Warning: .venv not found, using system Python." -ForegroundColor Yellow
}

$env:PYTHONPATH = "."

$CmdArgs = @("training/train_v5_sft.py")
if ($Epochs -gt 0) {
    $CmdArgs += @("--epochs", $Epochs)
} else {
    $CmdArgs += @("--max-steps", $MaxSteps)
}

if ($Resume) {
    $CmdArgs += "--resume"
}

Write-Host "Executing: python -u $($CmdArgs -join ' ')" -ForegroundColor Yellow
python -u @CmdArgs
