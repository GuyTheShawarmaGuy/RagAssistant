import json
from http.server import BaseHTTPRequestHandler


# small landing page so the root URL isn't a 404
class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        payload = {
            "service": "Medium Article RAG Assistant",
            "endpoints": {
                "POST /api/prompt": {"question": "Your natural language question here"},
                "GET /api/stats": "current RAG configuration",
            },
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
