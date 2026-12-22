#!/usr/bin/env bash
# Wait for the API to become ready, then check one answer and one refusal.
# usage: scripts/smoke.sh [base_url]
set -euo pipefail
BASE="${1:-http://localhost:8000}"

for i in $(seq 1 30); do
  if curl -fsS "$BASE/ready" >/dev/null 2>&1; then break; fi
  [ "$i" = 30 ] && { echo "API not ready after 60s"; exit 1; }
  sleep 2
done
curl -fsS "$BASE/health"; echo

chat() { curl -fsS -X POST "$BASE/api/chat" -H 'content-type: application/json' -d "{\"question\": \"$1\"}"; }

answer=$(chat "What torque for the low-voltage spade terminal bolts?")
echo "$answer" | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["grounded"] and "55 ft-lb" in r["answer"], r; print("answer ok")'

refusal=$(chat "What is the capital of France?")
echo "$refusal" | python3 -c 'import json,sys; r=json.load(sys.stdin); assert not r["grounded"] and not r["citations"], r; print("refusal ok")'
