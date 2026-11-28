"""Local HTTP server for the NEURO-VIRTUAL Research Observatory (auto-binds open port starting at 8788)."""

from __future__ import annotations

import functools
import http.server
from pathlib import Path
import socketserver
import sys

ROOT = Path(__file__).resolve().parents[1]


class ObservatoryHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self.path = "/dashboard/index.html"
        return super().do_GET()

    def log_message(self, format: str, *args: object) -> None:
        sys.stdout.write("%s - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), format % args))
        sys.stdout.flush()


def main() -> None:
    handler = functools.partial(ObservatoryHandler, directory=str(ROOT))
    for port in range(8788, 8810):
        try:
            httpd = socketserver.TCPServer(("127.0.0.1", port), handler)
            print(f"NEURO-VIRTUAL Observatory serving at http://127.0.0.1:{port}/", flush=True)
            httpd.serve_forever()
            return
        except OSError:
            continue
    raise RuntimeError("No free port found in 8788..8809")


if __name__ == "__main__":
    main()
