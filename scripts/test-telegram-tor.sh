#!/usr/bin/env bash
set -euo pipefail

COMPOSE=(docker compose)
TOR_PROXY="${TELEGRAM_PROXY_URL:-socks5h://tor:9050}"
TIMEOUT=180

echo "==> Ожидание Bootstrapped 100% в логах tor (до ${TIMEOUT}s)..."
deadline=$((SECONDS + TIMEOUT))
while (( SECONDS < deadline )); do
	if "${COMPOSE[@]}" logs tor 2>/dev/null | grep -q "Bootstrapped 100%"; then
		echo "OK: Tor bootstrap завершён"
		break
	fi
	sleep 3
done

if ! "${COMPOSE[@]}" logs tor 2>/dev/null | grep -q "Bootstrapped 100%"; then
	echo "FAIL: Tor не достиг Bootstrapped 100%"
	"${COMPOSE[@]}" logs tor --tail 50
	exit 1
fi

echo "==> Проверка SOCKS5 из контейнера telegram-bot..."
"${COMPOSE[@]}" exec -T telegram-bot python -c "
import os, requests
proxy = os.getenv('TELEGRAM_PROXY_URL', '${TOR_PROXY}')
if proxy.startswith('socks5://'):
    proxy = 'socks5h://' + proxy[len('socks5://'):]
r = requests.get('https://api.telegram.org/', proxies={'http': proxy, 'https': proxy}, timeout=60)
print('HTTP', r.status_code)
"

echo "==> Готово"
