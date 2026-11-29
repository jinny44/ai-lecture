# -*- coding: utf-8 -*-
"""
server.py — 순수 표준 라이브러리 HTTP 서버 + 진행 이벤트 폴링

의존성: numpy 만 필요 (Flask 등 불필요).
실행:  python3 server.py   ->  http://localhost:8000

엔드포인트:
  GET /                 정적 UI
  GET /static/*         정적 파일
  POST /api/run         파이프라인 작업 생성
  GET /api/events?id=   새 파이프라인 이벤트 조회
"""

import json
import os
import mimetypes
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import engine

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
PORT = int(os.environ.get("PORT", "8000"))
JOBS = {}
JOBS_LOCK = threading.Lock()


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

    def _send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _run_job(job_id, target, mode):
        try:
            events = (engine.run_alphafold(target) if mode == "alphafold"
                      else engine.run_pipeline(target))
            for ev in events:
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    if job is None:
                        return
                    job["events"].append(ev)
        except Exception as exc:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is not None:
                    job["error"] = str(exc)
        finally:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is not None:
                    job["done"] = True

    def _start_job(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 2048:
                raise ValueError("invalid body size")
            payload = json.loads(self.rfile.read(length))
            target = payload.get("target", "oncology")
            mode = payload.get("mode", "screen")
        except (ValueError, json.JSONDecodeError, AttributeError):
            self._send_json(400, {"error": "invalid request"})
            return
        if not isinstance(target, str) or target not in engine.TARGETS:
            self._send_json(400, {"error": "unknown target"})
            return
        if mode not in ("screen", "alphafold"):
            self._send_json(400, {"error": "unknown mode"})
            return

        job_id = uuid.uuid4().hex
        with JOBS_LOCK:
            # 이전 실행 결과는 다음 실행이 시작되면 더 이상 필요하지 않다.
            for old_id in [key for key, job in JOBS.items() if job["done"]]:
                del JOBS[old_id]
            JOBS[job_id] = {"events": [], "done": False, "error": None}
        threading.Thread(target=self._run_job, args=(job_id, target, mode), daemon=True).start()
        self._send_json(202, {"job_id": job_id})

    def _serve_events(self, query):
        qs = parse_qs(query)
        job_id = (qs.get("id") or [""])[0]
        try:
            after = max(0, int((qs.get("after") or ["0"])[0]))
        except ValueError:
            self._send_json(400, {"error": "invalid event cursor"})
            return
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                self._send_json(404, {"error": "job not found"})
                return
            result = {"events": job["events"][after:], "next": len(job["events"]),
                      "done": job["done"], "error": job["error"]}
        self._send_json(200, result)

    def do_POST(self):
        if urlparse(self.path).path == "/api/run":
            self._start_job()
            return
        self.send_error(404, "Not Found")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/events":
            self._serve_events(parsed.query)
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
