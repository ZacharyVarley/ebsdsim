#!/usr/bin/env python3
"""The `ebsdsim` app launcher serves every file the web app loads, with the right types.

    python tests/test_app.py        (installed wheel, or a checkout after `zig build wasm`)

No GPU and no browser: this only checks the local server.
"""
import http.client
import sys
from pathlib import Path
from urllib.parse import quote, urlsplit

try:
    import ebsdsim.app as app
except ImportError:  # no ebsdsim, or one without the app (0.2): the checkout's
    for name in [m for m in sys.modules if m == "ebsdsim" or m.startswith("ebsdsim.")]:
        del sys.modules[name]
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
    import ebsdsim.app as app

TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm"}
NEEDED = ["/", "/ebsdsim/ebsdsim.js", "/ebsdsim/ebsdsim.wasm", "/js/app.js", "/css/app.css"]


def problems():
    """What is wrong with the files served, as a list of lines (empty: all is well)."""
    url = app.serve(port=0, open_browser=False, block=False)
    root, extra = app.site()
    paths = {"/" + p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} | set(extra) | {"/"}
    out = [f"{p}: missing from the app" for p in NEEDED if p not in paths]
    # one connection kept open, as a browser does (app.py says why it matters)
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=20)
    for p in sorted(paths):
        ext = Path(p).suffix or ".html"
        try:
            conn.request("GET", quote(p))
            r = conn.getresponse()
            status, ctype, body = r.status, r.headers.get("Content-Type", ""), r.read()
        except Exception as e:  # noqa: BLE001 - any failure is a problem to report
            out.append(f"{p}: {e!r}")
            conn.close()
            continue
        if status != 200 or not body or not ctype.startswith(TYPES.get(ext, "")):
            out.append(f"{p}: status {status}, {ctype}, {len(body)} bytes")
        elif ext == ".wasm" and not body.startswith(b"\0asm"):
            out.append(f"{p}: not a WebAssembly file")
    conn.close()
    return out


def test_app_serves_every_file():
    import pytest

    try:
        app.site()
    except SystemExit as e:
        pytest.skip(str(e))
    assert problems() == []


def test_command_line(capsys):
    import pytest

    with pytest.raises(SystemExit) as e:
        app.main(["--help"])
    assert e.value.code == 0 and "--no-browser" in capsys.readouterr().out


if __name__ == "__main__":
    bad = problems()
    print("\n".join(f"FAIL {b}" for b in bad) or "app OK")
    sys.exit(1 if bad else 0)
