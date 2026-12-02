"""
Halloway document assistant — Vercel edition.

One serverless function serves the page and answers questions, built on
Python's own http.server. Vercel's Python runtime looks for a class named
`handler`, so no web framework is needed.

Nothing heavy is imported at module level. A native extension that fails to
load — numpy built for the wrong runtime, say — can kill the process outright
rather than raise, and a crash at import time is invisible: Vercel reports it
as a bare 500 on every path, with no traceback to read. Importing inside the
request instead means the failure lands somewhere that can describe it.

Vercel gives each request a read-only filesystem, so the index cannot be built
here. `index.npz` is committed to the repository and loaded once per cold
start, on the first question.
"""

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)      # rag.py sits beside this file

REFUSAL = ("I don't have that in Halloway's documents. The trade counter "
           "can help — Mon-Fri 7:30am to 5pm, Sat 8am to noon.")

INDEX = os.path.join(HERE, "index.npz")
PAGE = os.path.join(HERE, "page.html")

_rag = None
_store = None


def rag():
    """Import the core on first use, not at module load."""
    global _rag
    if _rag is None:
        import rag as module       # noqa: PLC0415
        _rag = module
    return _rag


def store():
    """Load the committed index. Never build it: there is nowhere to write."""
    global _store
    if _store is None:
        if not os.path.exists(INDEX):
            raise RuntimeError(
                "index.npz is missing from the deployment. Build it locally "
                "with serve.py, then commit it next to api/index.py."
            )
        _store = rag().Store.load(INDEX)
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
        answer = rag().answer(question, hits)
    except SystemExit as e:
        return 503, {"error": str(e)}
    except BaseException as e:                    # noqa: BLE001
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


def health():
    """What the deployment actually contains, and whether the core loads."""
    try:
        files = sorted(os.listdir(HERE))
    except BaseException as e:                    # noqa: BLE001
        files = [f"could not list: {e}"]

    body = {
        "index_present": os.path.exists(INDEX),
        "index_bytes": os.path.getsize(INDEX) if os.path.exists(INDEX) else 0,
        "page_present": os.path.exists(PAGE),
        "key_set": bool(os.environ.get("GEMINI_API_KEY")),
        "where": HERE,
        "files": files,
        "python": sys.version.split()[0],
    }

    # Each import on its own, so the answer names the one that broke.
    for name in ("numpy", "rag"):
        try:
            __import__(name)
            body[name] = "ok"
        except BaseException:                     # noqa: BLE001
            body[name] = traceback.format_exc(limit=3).strip().split("\n")[-1]

    body["ok"] = body["numpy"] == "ok" and body["rag"] == "ok"
    return body


class handler(BaseHTTPRequestHandler):
    """Vercel instantiates this per request."""

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload).encode("utf-8"),
                   "application/json")

    # Vercel rewrites every path to this function and, since a recent
    # change, hands it the rewritten path rather than the one the browser
    # asked for. So route on the method, not the path: GET is the page,
    # POST is a question. Health is a query string, which survives a rewrite.
    def do_GET(self):
        try:
            if "health" in self.path:
                return self._json(200, health())
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        except BaseException:                     # noqa: BLE001
            self._send(500, traceback.format_exc().encode("utf-8"),
                       "text/plain; charset=utf-8")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(n))["question"].strip()
        except BaseException:                     # noqa: BLE001
            return self._json(400, {"error": "bad request"})
        if not question:
            return self._json(400, {"error": "empty question"})
        code, payload = reply(question)
        self._json(code, payload)

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path}", flush=True)
