"""
Halloway document assistant - phone edition.

Same answers as app.py, but built on Python's own http.server so it
runs anywhere Python runs: no FastAPI, no uvicorn, no pydantic. On a
phone that is the difference between working and not working.

    python serve.py          # http://localhost:8000
"""

import glob
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rag

REFUSAL = ("I don't have that in Halloway's documents. The trade counter "
           "can help — Mon-Fri 7:30am to 5pm, Sat 8am to noon.")

_store = None


def store():
    """Load the index, building it on first run if it isn't there."""
    global _store
    if _store is not None:
        return _store
    if os.path.exists("index.npz"):
        _store = rag.Store.load()
        return _store

    chunks = []
    for path in sorted(glob.glob("data/*.md")):
        with open(path, encoding="utf-8") as f:
            chunks.extend(rag.chunk(f.read(), os.path.basename(path)))
    chunks, _ = rag.drop_poor(chunks)
    print(f"building index from {len(chunks)} chunks ...", flush=True)
    vecs = rag.embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    _store = rag.Store(vecs, chunks)
    _store.save()
    print("index saved to index.npz", flush=True)
    return _store


def pretty(source, heading):
    name = source.replace("halloway-", "").replace(".md", "").replace("-", " ")
    return f"{name} - {heading}" if heading else name


def reply(question):
    """One question in, the /ask payload out."""
    if not os.environ.get("GEMINI_API_KEY"):
        return 503, {"error": "GEMINI_API_KEY is not set."}
    try:
        hits = store().search(question, k=5, mode="auto")
        answer = rag.answer(question, hits)
    except SystemExit as e:
        return 503, {"error": str(e)}
    except Exception as e:                       # noqa: BLE001
        return 500, {"error": f"{type(e).__name__}: {e}"}

    if "NOT_IN_SOURCES" in answer:
        return 200, {"answer": REFUSAL, "refused": True, "sources": []}

    sources, seen = [], set()
    for i, h in enumerate(hits, 1):
        if f"[{i}]" in answer:
            label = pretty(h["source"], h["heading"])
            if label not in seen:
                seen.add(label)
                sources.append({"n": i, "label": label})
    return 200, {"answer": answer, "refused": False, "sources": sources}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload).encode("utf-8"),
                   "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open("index.html", "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/health":
            self._json(200, {"ok": True,
                             "chat": f"{rag.CHAT_PROVIDER}/"
                                     f"{rag.chat_model_name()}"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/ask":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(n))["question"].strip()
        except Exception:                        # noqa: BLE001
            return self._json(400, {"error": "bad request"})
        if not question:
            return self._json(400, {"error": "empty question"})
        code, payload = reply(question)
        self._json(code, payload)

    def log_message(self, fmt, *args):           # one tidy line per request
        print(f"{self.command} {self.path}", flush=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Halloway assistant on http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
