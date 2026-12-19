"""Bounded verification of the two independent live programs on all 24 orders."""

import json
import subprocess
import sys
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from isolate import HERE, digest
from kitchen import BINS
from solve_note import save


def main():
    rows = []
    for order in permutations(BINS, 3):
        with TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / "live"
            raw = subprocess.check_output(
                [sys.executable, HERE / "write_note.py", *order], timeout=15
            )
            assert all(
                len(row) == 3 and all(isinstance(n, float) for n in row)
                for row in json.loads(raw)
            )
            test = subprocess.run(
                [sys.executable, HERE / "solve_note.py", path],
                input=raw,
                check=False,
                capture_output=True,
                timeout=20,
            )
            read = json.loads((path / "decoded.json").read_text())
            ok = test.returncode == 0 and read.get("words") == list(order)
            row = {
                "order": order,
                "xyz_sha256": digest(raw),
                "pass": ok,
                "stdout": test.stdout.decode().splitlines(),
                "stderr": test.stderr.decode().splitlines(),
            }
            if test.returncode == 0:
                row["observed"] = json.loads((path / "execution.json").read_text())[
                    "observed_bottom_up"
                ]
                row["pass"] = ok and row["observed"] == list(order)
            rows.append(row)
            print(*order, row["pass"], flush=True)
    save(HERE / "artifacts/live-checks.json", rows, True)
    if not all(r["pass"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
