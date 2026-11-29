$Host.UI.RawUI.WindowTitle = "MiniGPT V4-Large Chat"
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "         MINIGPT V4-LARGE (~12.3M) CONVERSATIONAL CHAT    " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Working Directory: $PSScriptRoot\.."
Set-Location "$PSScriptRoot\.."
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe generation/chat_v4_large.py --checkpoint best.pt
