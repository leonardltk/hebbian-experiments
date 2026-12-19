"""Optional offline layout check with the prepared, isolated Chromium headless shell."""

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROWSER = (
    Path.home()
    / "Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell"
)


def test_layout():
    html = (ROOT / "Duet.html").read_text()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        for index, width, height in [
            (0, 1280, 960),
            (2, 1280, 820),
            (4, 1280, 820),
            (3, 420, 1050),
            ("live", 1280, 720),
        ]:
            page = tmp / "test.html"
            controls = """
            <script>
            for (let i of [1,2,3,4,0,INDEX]) {
                buttons[i].click()
                if(get('turn').hidden!==(i===0) || get('movie').hidden!==(i!==0)) throw new Error('bad visibility')
                if(i>0 && !get('decision').href.endsWith('.json')) throw new Error('bad evidence link')
            }
            document.title='Checks passed'
            </script>
            """.replace("INDEX", str(index))
            page.write_text(
                html.replace("<head>", '<head><base href="../">').replace(
                    "</body>", controls + "</body>"
                )
            )
            dest = ROOT / f"artifacts/display-{index}.png"
            args = [
                BROWSER,
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-sync",
                "--disable-component-update",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={tmp}/profile",
                f"--window-size={width},{height}",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=1200",
                "--dump-dom",
                f"--screenshot={dest}",
                (
                    ROOT / "artifacts/duet04/live.html" if index == "live" else page
                ).as_uri(),
            ]
            result = subprocess.run(args, check=True, timeout=18, capture_output=True)
            expected = (
                b"live.jpg?frame="
                if index == "live"
                else b"<title>Checks passed</title>"
            )
            if expected not in result.stdout or not dest.exists():
                raise RuntimeError("Page controls or screenshot failed")
            print("Pass", index, width, height, dest.name)


if __name__ == "__main__":
    test_layout()
