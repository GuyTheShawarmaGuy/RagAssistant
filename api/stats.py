import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from rag_core import config


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        config.validate()
        body = json.dumps(config.stats()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
