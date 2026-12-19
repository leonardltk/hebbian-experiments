#!/bin/bash
# Run with bash. No install, credentials or shell profile changes.
set -eu
cd -- "$(dirname -- "$0")"
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-garden}" in
    garden|sunset|choice|trio)
        stem=${1:-garden}
        if [ "$#" -gt 0 ]; then shift; fi
        exec "$PY" counter.py --wav "samples/orders/$stem.wav" "$@"
        ;;
    text)
        shift
        exec "$PY" counter.py --text "$@"
        ;;
    check)
        "$PY" -m unittest -v test_kitchen
        "$PY" verify.py
        "$PY" verify.py garden=live-20261220-004049-475257 sunset=live-20261220-004217-377155 typed-hold=live-20261220-004153-961389
        ;;
    *)
        echo "Use bash demo.sh [garden|sunset|choice|trio|text 'order'|check]" >&2
        exit 2
        ;;
esac
