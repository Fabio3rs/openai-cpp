import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def respond(self, status, payload, **headers):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/limited":
            self.respond(429, {"error": {"message": "limited"}}, **{"Retry-After": "7"})
            return
        self.respond(200, {"method": "GET", "path": self.path,
                           "auth": self.headers.get("Authorization")})

    def do_DELETE(self):
        self.respond(200, {"method": "DELETE", "path": self.path})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/v1/files":
            content_type = self.headers.get("Content-Type", "")
            self.respond(200, {"valid": "boundary=" in content_type and
                               b'name="purpose"' in body and b"fine-tune" in body and
                               b'filename="sample.bin"' in body and b"A\x00\xffB" in body})
            return
        request = json.loads(body)
        if self.path == "/v1/embeddings" or not request.get("stream"):
            self.respond(200, {"path": self.path, "received": request})
            return
        scenario = request["model"]
        if scenario in {"401", "429", "500"}:
            self.respond(int(scenario), {"error": {"message": "mock failure"}},
                         **{"Retry-After": "7"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        if scenario == "partial":
            self.send_header("Content-Length", "4096")
        self.end_headers()
        self.close_connection = True
        if scenario == "idle":
            time.sleep(3)
            return
        try:
            if self.path == "/v1/responses":
                events = [{"type": "response.custom_tool_call_input.delta",
                           "delta": "return 42", "item_id": "ct_1", "output_index": 0}]
                if scenario == "completed":
                    events.append({"type": "response.completed",
                                   "response": {"status": "completed", "error": None}})
                elif scenario == "failed":
                    events.append({"type": "response.failed",
                                   "response": {"error": {"message": "model failed"}}})
                elif scenario == "incomplete":
                    events.append({"type": "response.incomplete",
                                   "response": {"error": None, "incomplete_details":
                                                {"reason": "max_output_tokens"}}})
                elif scenario == "error":
                    events.append({"type": "error", "message": "stream failure"})
                for event in events:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                if scenario == "marker_only":
                    self.wfile.write(b"data: [DONE]\n\n")
                return
            if scenario == "null_error":
                self.wfile.write(b'data: {"value":7,"error":null}\n\ndata: [DONE]\n\n')
                return
            for fragment in (b'data: {"value":', b'7}\r', b'\n\r\n'):
                self.wfile.write(fragment)
                self.wfile.flush()
                time.sleep(0.015)
            if scenario not in {"eof", "partial"}:
                self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
    unavailable = socket.socket()
    unavailable.bind(("127.0.0.1", 0))
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.bin"
            sample.write_bytes(b"A\x00\xffB")
            subprocess.run([sys.argv[1], str(server.server_port), str(sample),
                            str(unavailable.getsockname()[1])], check=True)
    finally:
        unavailable.close()
        server.shutdown()
        worker.join()
