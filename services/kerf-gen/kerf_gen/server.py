"""Kerf's reference render server over HTTP: the standard library's server, every request checked
for a key and answered in Posterior v2, under `/v2` (`posterior_v2`).
"""
import http.server
import json
import sys

from . import posterior_v2
from .keys import Keys

# Cap JSON request bodies to prevent OOM DoS.
MAX_JSON_BYTES = 16 * 1024 * 1024


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "kerf-gen/2"

    # Set on the class the server makes for itself.
    keys = None
    posterior = None

    def log_message(self, form, *args):
        # To stderr, as the standard library's server logs: stdout says only where it listens.
        # The key is in a header, never in a line logged.
        print(f"{self.address_string()} {form % args}", file=sys.stderr, flush=True)

    def answer(self, status, body=None):
        data = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(status)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def refuse(self, status, why):
        self.answer(status, {"error": why})

    def allowed(self):
        said = self.headers.get("Authorization", "")
        if said.startswith("Bearer ") and self.keys.takes(said[len("Bearer "):].strip()):
            return True
        # What a request sends is read, so the connection stays in step for the next.
        self.drain()
        self.refuse(401, "this server takes an API key: Authorization: Bearer <key>")
        return False

    def drain(self):
        raw = self.headers.get("Content-Length")
        try:
            left = int(raw or 0)
        except ValueError:
            return
        left = max(0, min(left, MAX_JSON_BYTES))
        while left > 0:
            block = self.rfile.read(min(left, 1 << 16))
            if not block:
                break
            left -= len(block)

    def handle_posterior(self):
        if not self.allowed():
            return
        path = self.path.split("?", 1)[0]
        if path == "/v2" or path.startswith("/v2/"):
            return posterior_v2.handle(self, self.posterior)
        self.drain()
        self.refuse(404, "no such path: this server speaks Posterior v2, under /v2")

    do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = handle_posterior


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that closes a connection it kept open is no error of the server's.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def make_server(data, listen):
    """A server for the data folder `data`, at `listen` (`host:port`). A port of 0 is one the
    system picks."""
    host, _, port = listen.rpartition(":")
    handler = type("Bound", (Handler,), {"keys": Keys(data), "posterior": posterior_v2.Service(data)})
    return Server((host or "127.0.0.1", int(port)), handler)
