"""Serve the flight reports and rebuild each page on request when its inputs changed.

Usage (from the repository root):
    pixi run serve                  # http://localhost:8000/
    pixi run serve --port 8080
    pixi run serve --host 0.0.0.0   # reachable from other machines (default: this machine only)

A page is rebuilt when it is requested and is older than any of its inputs: the run's files, a
new or removed run folder, runs.csv / labels.csv, or the report code in tools/. Changed code is
reloaded without restarting the server. So after copying new runs, editing labels.csv or
changing the plots, reloading the page in the browser is enough.
"""

from __future__ import annotations

import argparse
import html
import importlib
import sys
import threading
import time
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import build_index  # noqa: E402
import flight_report  # noqa: E402
import flightlog  # noqa: E402

ROOT = flightlog.ROOT
RUNS = ROOT / "runs"
CODE = [TOOLS / "flightlog.py", TOOLS / "flight_report.py", TOOLS / "build_index.py"]
INDEX = [ROOT / "runs.csv", ROOT / "labels.csv"]


def mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def tree_mtime(path: Path) -> float:
    """Newest modification below a folder; folder times change when runs are added or removed."""
    newest = mtime(path)
    for p in path.rglob("*"):
        newest = max(newest, mtime(p))
    return newest


class Builder:
    """Rebuilds stale pages; loaded runs are cached until their files or the code change."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.lock = threading.Lock()
        self.code_time = max(mtime(p) for p in CODE)
        self.cache: dict[Path, tuple[float, flightlog.Run]] = {}

    def _reload_code(self) -> float:
        newest = max(mtime(p) for p in CODE)
        if newest > self.code_time:
            global build_index, flightlog, flight_report
            build_index = importlib.reload(build_index)
            flightlog = importlib.reload(flightlog)
            flight_report = importlib.reload(flight_report)  # rebinds the names it imports
            self.cache.clear()
            self.code_time = newest
            print("report code changed: reloaded", flush=True)
        return newest

    def _inputs(self) -> float:
        return max(self._reload_code(), *(mtime(p) for p in INDEX))

    def _run(self, path: Path) -> flightlog.Run:
        stamp = max(tree_mtime(path), *(mtime(p) for p in INDEX))
        hit = self.cache.get(path)
        if hit and hit[0] == stamp:
            return hit[1]
        run = flightlog.load_run(path)
        self.cache[path] = (stamp, run)
        return run

    def ensure(self, url_path: str) -> None:
        """Rebuild the page behind a URL path if it is stale; other paths are left alone."""
        parts = [p for p in unquote(url_path).split("/") if p]
        if parts and parts[-1] == "index.html":
            parts = parts[:-1]
        elif parts and not parts[-1].endswith(".html"):
            if not (RUNS / Path(*parts)).is_dir():
                return  # plotly.min.js, favicon, ...
        if any(p in ("..", ".") for p in parts):
            return
        with self.lock:
            inputs = self._inputs()
            flight_report.ensure_js(self.out)
            if not parts:  # root: list of days, cheap to rebuild every time
                flight_report.write_root(self.out)
            elif len(parts) == 1 and (RUNS / parts[0]).is_dir():  # one day
                day = RUNS / parts[0]
                target = self.out / parts[0] / "index.html"
                if mtime(target) <= max(inputs, tree_mtime(day)):
                    start = time.time()
                    runs = []
                    for path in flightlog.find_runs(day):
                        try:
                            runs.append(self._run(path))
                        except Exception as e:  # a broken run should not take the day page down
                            print(f"skip {path}: {type(e).__name__}: {e}", flush=True)
                    flight_report.write_day(parts[0], runs, self.out)
                    print(f"rebuilt {target.relative_to(self.out)} ({time.time() - start:.1f} s)", flush=True)
            elif parts[-1].endswith(".html"):  # one run: reports/<date>/<group...>/<run>.html
                run_dir = RUNS.joinpath(*parts[:-1], parts[-1][: -len(".html")])
                if (run_dir / "events.jsonl").exists():
                    target = flight_report.run_output(run_dir, self.out)
                    if mtime(target) <= max(inputs, tree_mtime(run_dir)):
                        start = time.time()
                        flight_report.write_run(self._run(run_dir), self.out)
                        print(f"rebuilt {target.relative_to(self.out)} ({time.time() - start:.1f} s)", flush=True)


def handler(builder: Builder) -> type[SimpleHTTPRequestHandler]:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, directory=str(builder.out), **kwargs)

        def do_GET(self) -> None:
            try:
                builder.ensure(urlparse(self.path).path)
            except Exception:
                body = f"<h1>Report failed</h1><pre>{html.escape(traceback.format_exc())}</pre>".encode()
                self.send_response(500)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                traceback.print_exc()
                return
            super().do_GET()

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-cache")  # always revalidate, so a reload shows changes
            super().end_headers()

        def log_message(self, fmt: str, *args) -> None:
            if not self.path.endswith((".js", ".ico")):
                super().log_message(fmt, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default) or 0.0.0.0 for the network")
    parser.add_argument("--out", default=str(ROOT / "reports"), help="report folder (default: reports/)")
    args = parser.parse_args()
    builder = Builder(Path(args.out).resolve())
    server = ThreadingHTTPServer((args.host, args.port), handler(builder))
    print(f"serving {builder.out} at http://localhost:{args.port}/ (pages rebuild on reload when stale)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
