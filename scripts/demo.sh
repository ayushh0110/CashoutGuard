#!/usr/bin/env bash
# One-shot demo: install, test, eval, replay the candidate policies, start the API.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
pip install -q -e ".[serve,dev]"

pytest -q
cashout-eval > /dev/null && echo "eval -> reports/eval.md"
for p in policies/v2_*.yaml; do
  if cashout-replay --candidate "$p" > /dev/null; then echo "PASS $p"; else echo "FAIL $p"; fi
done
echo "console: http://127.0.0.1:8000"
cashout-api
