"""One-way worker pipe, executed in an otherwise empty directory."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "decoder.py"


def encode(values):
    return json.dumps(values, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def run(raw):
    code = SOURCE.read_bytes()
    with tempfile.TemporaryDirectory(dir=HERE) as blank:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", code.decode("utf8")],
            input=raw,
            env={},
            cwd=blank,
            close_fds=True,
            timeout=6,
            capture_output=True,
            check=True,
        )
    return json.loads(result.stdout), {
        "input_sha256": digest(raw),
        "worker_sha256": digest(code),
        "output_sha256": digest(result.stdout),
        "stdin_bytes": len(raw),
    }


if __name__ == "__main__":
    decoded, receipt = run(Path(sys.argv[1]).read_bytes())
    print(
        json.dumps(
            {"read": decoded.get("words"), "error": decoded.get("error"), **receipt},
            indent=2,
        )
    )
