"""Observability export smoke: runs the real app against local receivers.

Exits non-zero unless (1) an HTTP server span reaches an OTLP/HTTP endpoint,
(2) a Sentry event for an unhandled exception reaches the DSN host, and
(3) neither payload contains the request body or the bearer token.
Set nothing: it configures its own receivers on an ephemeral port.
"""

import gzip
import http.server
import os
import sys
import threading
import time

got = []


class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        b = self.rfile.read(n)
        encoding = self.headers.get("content-encoding")
        if encoding == "gzip":
            b = gzip.decompress(b)
        elif encoding == "br":
            import brotli

            b = brotli.decompress(b)
        got.append((self.path, b))
        self.send_response(200)
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ.update(
    ENVIRONMENT="test",
    SENTRY_DSN=f"http://publickey@127.0.0.1:{port}/1",
    OTEL_EXPORTER_OTLP_ENDPOINT=f"http://127.0.0.1:{port}/v1/traces",
)
import sentry_sdk
from fastapi.testclient import TestClient

from app.main import app


@app.get("/boom-test")
async def boom():
    raise ValueError("synthetic failure for observability smoke")


c = TestClient(app, raise_server_exceptions=False)
r = c.post(
    "/boom-test-missing",
    json={"question": "PRIVATE-LEGAL-TEXT"},
    headers={"authorization": "Bearer SECRET-TOKEN-123"},
)
c.get("/boom-test", headers={"authorization": "Bearer SECRET-TOKEN-123"})
sentry_sdk.flush(5)
from opentelemetry import trace

print("force_flush ->", trace.get_tracer_provider().force_flush(8000))
time.sleep(1)
paths = [p for p, _ in got]
blob = b"".join(b for _, b in got)

ok_otel = any(b"GET /boom-test" in b for p, b in got if "/v1/traces" in p)
ok_sentry = any(b"synthetic failure" in b or b"ValueError" in b for p, b in got if "/envelope" in p)
leaked = b"PRIVATE-LEGAL-TEXT" in blob or b"SECRET-TOKEN-123" in blob
print("otel_span", ok_otel, "sentry_event", ok_sentry, "leaked", leaked)
sys.exit(0 if (ok_otel and ok_sentry and not leaked) else 1)
