import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from rag_core.pipeline import answer_question


# Vercel's python runtime expects a class named exactly "handler"
class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Request body must be valid JSON."})
                return

            question = data.get("question") if isinstance(data, dict) else None
            if not isinstance(question, str) or not question.strip():
                self._send_json(
                    400,
                    {"error": 'JSON body must contain a non-empty string field "question".'},
                )
                return

            result = answer_question(question)
            self._send_json(200, result)
        except Exception as exc:
            # better a JSON error than Vercel's 502 page
            self._send_json(500, {"error": f"Internal error: {type(exc).__name__}: {exc}"})

    def do_GET(self) -> None:
        self._send_json(405, {"error": "Use POST with a JSON body: {\"question\": \"...\"}"})
