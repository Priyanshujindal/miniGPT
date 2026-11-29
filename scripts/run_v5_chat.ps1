$Host.UI.RawUI.WindowTitle = "MiniGPT V5 Chat"
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "         MINIGPT V5 (~35.8M) INTERACTIVE CHAT             " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Working Directory: $PSScriptRoot\.."
Set-Location "$PSScriptRoot\.."

# Activate Virtual Environment
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment (.venv)..." -ForegroundColor Green
    & ".\.venv\Scripts\Activate.ps1"
}

$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe generation/chat_v5.py @args
