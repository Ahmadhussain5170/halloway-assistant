"""
Halloway document assistant — Vercel edition.

One serverless function serves the page and answers questions, built on
Python's own http.server. Vercel's Python runtime looks for a class named
`handler`, so no web framework is needed: numpy is the only dependency, which
means fewer things to go wrong on a cold start and nothing to install that
could drift.

Vercel gives each request a read-only filesystem, so the index cannot be built
here. `index.npz` is committed to the repository and loaded once per cold
start, at import.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)          # rag.py sits beside this file

# Vercel swallows an import failure as a bare 500, which tells you nothing.
# Catch it and report it through /?health instead: a failure that can say
# what it was beats a failure you have to guess at.
IMPORT_ERROR = None
try:
    import rag                    # noqa: E402
except Exception as e:            # noqa: BLE001
    rag = None
    IMPORT_ERROR = f"{type(e).__name__}: {e}"

REFUSAL = ("I don't have that in Halloway's documents. The trade counter "
           "can help — Mon-Fri 7:30am to 5pm, Sat 8am to noon.")

INDEX = os.path.join(HERE, "index.npz")
PAGE = os.path.join(HERE, "page.html")

_store = None


def store():
    """Load the committed index. Never build it: there is nowhere to write."""
    global _store
    if _store is None:
        if not os.path.exists(INDEX):
            raise RuntimeError(
                "index.npz is missing from the deployment. Build it locally "
                "with serve.py, then commit it next to api/index.py."
            )
        _store = rag.Store.load(INDEX)
    return _store


def pretty(source, heading):
    name = source.replace("halloway-", "").replace(".md", "").replace("-", " ")
    return f"{name} - {heading}" if heading else name


def reply(question):
    """One question in, the /ask payload out."""
    if rag is None:
        return 500, {"error": f"rag could not be imported - {IMPORT_ERROR}"}
    if not os.environ.get("GEMINI_API_KEY"):
        return 503, {"error": "GEMINI_API_KEY is not set."}
    try:
        hits = store().search(question, k=5, mode="auto")
        answer = rag.answer(question, hits)
    except SystemExit as e:
        return 503, {"error": str(e)}
    except Exception as e:                        # noqa: BLE001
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
        if "health" in self.path:
            try:
                files = sorted(os.listdir(HERE))
            except Exception as e:                # noqa: BLE001
                files = [f"could not list: {e}"]
            body = {
                "ok": IMPORT_ERROR is None,
                "import_error": IMPORT_ERROR,
                "index_present": os.path.exists(INDEX),
                "page_present": os.path.exists(PAGE),
                "where": HERE,
                "files": files,
                "python": sys.version.split()[0],
            }
            if rag is not None:
                body["chat"] = f"{rag.CHAT_PROVIDER}/{rag.chat_model_name()}"
            self._json(200, body)
            return
        with open(PAGE, "rb") as f:
            self._send(200, f.read(), "text/html; charset=utf-8")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(n))["question"].strip()
        except Exception:                         # noqa: BLE001
            return self._json(400, {"error": "bad request"})
        if not question:
            return self._json(400, {"error": "empty question"})
        code, payload = reply(question)
        self._json(code, payload)

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path}", flush=True)
