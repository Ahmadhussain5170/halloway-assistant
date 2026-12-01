"""
Halloway Trade Fittings - document assistant.

FastAPI + one static page. Deliberately not a demo framework: a fitter
should see a tool their supplier built, not a notebook someone shared.

Local:   uvicorn app:app --reload
Render:  python app.py   (PORT comes from the environment)
"""

import glob
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import rag

REFUSAL = ("I don't have that in Halloway's documents. The trade counter "
           "can help — Mon-Fri 7:30am to 5pm, Sat 8am to noon.")

app = FastAPI(title="Halloway document assistant")
_store = None


def store():
    """Load the index, building it on first run if it isn't committed."""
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
    vecs = rag.embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    _store = rag.Store(vecs, chunks)
    _store.save()
    return _store


class Ask(BaseModel):
    question: str


def pretty(source, heading):
    name = source.replace("halloway-", "").replace(".md", "").replace("-", " ")
    return f"{name} — {heading}" if heading else name


@app.get("/")
def index():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"ok": True, "chat": f"{rag.CHAT_PROVIDER}/{rag.chat_model_name()}"}


@app.post("/ask")
def ask(body: Ask):
    question = (body.question or "").strip()
    if not question:
        return JSONResponse({"error": "empty question"}, status_code=400)
    if not os.environ.get("GEMINI_API_KEY"):
        return JSONResponse(
            {"error": "GEMINI_API_KEY is not set on this server."},
            status_code=503)

    try:
        hits = store().search(question, k=5, mode="auto")
        answer = rag.answer(question, hits)
    except SystemExit as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception as e:                       # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {e}"},
                            status_code=500)

    if "NOT_IN_SOURCES" in answer:
        return {"answer": REFUSAL, "refused": True, "sources": []}

    # only cite what the answer actually referenced
    sources, seen = [], set()
    for i, h in enumerate(hits, 1):
        if f"[{i}]" in answer:
            label = pretty(h["source"], h["heading"])
            if label not in seen:
                seen.add(label)
                sources.append({"n": i, "label": label})
    return {"answer": answer, "refused": False, "sources": sources}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
