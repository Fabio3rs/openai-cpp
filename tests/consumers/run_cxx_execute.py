import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread


class ModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models" or self.headers.get("Authorization") != "Bearer test-token":
            self.send_error(400)
            return
        body = b'{"data":[{"id":"offline-model"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    script = Path(__file__).resolve().parents[2] / "examples/cxx_execute/models.cpp"
    with ThreadingHTTPServer(("127.0.0.1", 0), ModelsHandler) as server, TemporaryDirectory() as workspace:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            env = dict(os.environ,
                       OPENAI_API_KEY="test-token",
                       OPENAI_API_BASE=f"http://127.0.0.1:{server.server_port}/v1")
            result = subprocess.run([*sys.argv[1:], "--workspace", workspace, script],
                                    env=env, check=True, stdout=subprocess.PIPE, text=True)
            assert json.loads(result.stdout) == {"data": [{"id": "offline-model"}]}
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
