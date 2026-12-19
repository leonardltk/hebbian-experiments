#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
unset RUA_ROBOT RUA_API_URL RUA_API_TOKEN
PY="$(cd ../.. && pwd)/rua/.venv/bin/python"
test -x "$PY" || { echo "Prepare the sibling rua checkout first." >&2; exit 1; }
for d in recipe sushi dance redraw kitchen duet; do
  echo "Running $d"
  if [[ "$d" == duet ]]; then
    (cd "$d" && "$PY" -B experiments/test_duet.py)
  else
    (cd "$d" && "$PY" -B -m unittest "test_$d")
  fi
done
