# Установка зависимостей для Python 3.14 (langchain-pinecone без понижения numpy)
$python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    python -m venv (Join-Path $PSScriptRoot "venv")
}
& $python -m pip install --upgrade pip
& $python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
& $python -m pip install langchain-pinecone --no-deps
Write-Host "Готово."
Write-Host "Локально:  .\venv\Scripts\python.exe telegram_bot.py"
Write-Host "Docker:    docker compose up -d --build"
Write-Host "Тест Tor:  bash scripts/test-telegram-tor.sh"
