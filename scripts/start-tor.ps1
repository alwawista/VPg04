# Start Tor container for local dev (SOCKS5 on localhost:9050)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "Building and starting Tor..."
try {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { throw "Docker not running" }
} catch {
    Write-Host "ERROR: Docker Desktop is not running." -ForegroundColor Red
    Write-Host "1) Start Docker Desktop and wait for Running status"
    Write-Host "2) Run again: .\scripts\start-tor.ps1"
    Write-Host ""
    Write-Host "Or use Tor Browser and set in .env:"
    Write-Host "  TELEGRAM_PROXY_URL=socks5h://127.0.0.1:9150"
    exit 1
}

docker compose up -d --build tor
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ""
Write-Host "Waiting for Bootstrapped 100% (up to 3 min)..."
$deadline = (Get-Date).AddMinutes(3)
while ((Get-Date) -lt $deadline) {
    $logs = docker compose logs tor 2>$null
    if ($logs -match "Bootstrapped 100%") {
        Write-Host "OK: Tor ready at socks5h://127.0.0.1:9050"
        Write-Host "Set in .env: TELEGRAM_PROXY_URL=socks5h://127.0.0.1:9050"
        Write-Host "Start bot: .\venv\Scripts\python.exe telegram_bot.py"
        exit 0
    }
    Start-Sleep -Seconds 5
}

Write-Host "Tor still starting. Check: docker compose logs tor -f"
exit 1
