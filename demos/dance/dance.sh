#!/bin/bash
# Use only the pinned checkout's interpreter. No installation or automatic env load.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
unset RUA_ROBOT RUA_API_URL RUA_API_TOKEN
exec "$root/rua/.venv/bin/python" -B "$here/dance.py" "$@"
