# -*- coding: utf-8 -*-
"""
server.py — 순수 표준 라이브러리 HTTP 서버 + 실시간 스트리밍(SSE)

의존성: numpy 만 필요 (Flask 등 불필요).
실행:  python3 server.py   ->  http://localhost:8000

엔드포인트:
  GET /                 정적 UI
  GET /static/*         정적 파일
  GET /api/run?target=  Server-Sent Events 로 파이프라인 이벤트 실시간 스트리밍
"""

import json
import os
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import engine

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
PORT = int(os.environ.get("PORT", "8000"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass  # 조용히

    # ---- 정적 파일 ----
    def _serve_file(self, path):
        if not os.path.isfile(path):
            self.send_error(404, "Not Found")
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") or "javascript" in ctype else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    # ---- SSE 스트리밍 ----
    def _serve_sse(self, target):
        if target not in engine.TARGETS:
            self.send_error(400, "unknown target")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True  # HTTP/1.1 이지만 스트림 종료 시 닫음
        try:
            for ev in engine.run_pipeline(target):
                chunk = "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()
            # 종료 신호
            self.wfile.write(b"event: done\ndata: {}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # 클라이언트가 먼저 닫음

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/run":
            qs = parse_qs(parsed.query)
            target = (qs.get("target") or ["oncology"])[0]
            self._serve_sse(target)
            return

        if path == "/" or path == "":
            self._serve_file(os.path.join(STATIC, "index.html"))
            return

        # /static/... 또는 기타 정적
        rel = path.lstrip("/")
        # 경로 탈출 방지
        safe = os.path.normpath(os.path.join(HERE, rel))
        if not safe.startswith(HERE):
            self.send_error(403, "forbidden")
            return
        self._serve_file(safe)


def main():
    os.makedirs(STATIC, exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"🧪 AI 신약 스크리닝 서버 실행 중 ->  http://localhost:{PORT}")
    print("   (Ctrl+C 로 종료)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")
        srv.shutdown()


if __name__ == "__main__":
    main()
