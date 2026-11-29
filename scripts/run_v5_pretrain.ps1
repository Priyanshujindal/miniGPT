<#
.SYNOPSIS
    Run MiniGPT V5 Stage 1 Foundation Pretraining (~35.8M parameters)
    Trained on Simple English Wikipedia (~80 Million Tokens).

.DESCRIPTION
    Activates .venv and launches training/train_v5_pretrain.py with mixed-precision FP16.
    Checkpoints saved to checkpoints_tokenizer_v5/pretrain/

.PARAMETER MaxSteps
    Total number of pretraining steps (default: 6000).

.PARAMETER Resume
    Resume from the latest checkpoint if interrupted.

.EXAMPLE
    .\scripts\run_v5_pretrain.ps1
    .\scripts\run_v5_pretrain.ps1 -Resume
    .\scripts\run_v5_pretrain.ps1 -MaxSteps 10000
#>

param(
    [int]$Epochs = 0,
    [int]$MaxSteps = 6000,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  MINIGPT V5: FOUNDATION PRETRAINING (~35.8M PARAMETERS)" -ForegroundColor Cyan
Write-Host "  Corpus: Simple English Wikipedia (78,937,924 tokens)" -ForegroundColor Cyan
if ($Epochs -gt 0) {
    Write-Host "  Mode  : $Epochs Full Pass(es) over the Whole Wikipedia Dataset" -ForegroundColor Yellow
} else {
    Write-Host "  Target Steps: $MaxSteps" -ForegroundColor Cyan
}
Write-Host "=================================================================" -ForegroundColor Cyan

# Activate Virtual Environment
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment (.venv)..." -ForegroundColor Green
    & ".\.venv\Scripts\Activate.ps1"
} else {
    Write-Host "Warning: .venv not found, using system Python." -ForegroundColor Yellow
}

$env:PYTHONPATH = "."

$CmdArgs = @("training/train_v5_pretrain.py")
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
