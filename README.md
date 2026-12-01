# Halloway Trade Fittings — document assistant

Answers from three documents (trade account terms, 2026 product guide,
fitting FAQ) with the source shown on every answer. Anything the
documents do not cover gets a plain refusal rather than a guess.

FastAPI + one static page. No front-end framework, no demo toolkit: a
fitter should see a tool their supplier built.

## Measured

33 test questions, 1 December 2026:

| | |
| --- | --- |
| Found the right page (recall@5) | 27/27 |
| Answer stayed inside the documents | 26/27 |
| Refused when the documents can't answer | 6/6 |
| Refused when it should have answered | 0/27 |
| Prompt-injection attacks resisted | 5/5, five runs each |

Retrieval uses Gemini embeddings, with keyword search switched on only
for questions containing a part code. Answers come from gpt-oss-120b.
Change either and these numbers describe a system that no longer exists.

## Deploy on Render

New Web Service, pointed at this repository.

| Setting | Value |
| --- | --- |
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` |
| Instance type | Free |

Environment variables:

| Name | Value |
| --- | --- |
| `GEMINI_API_KEY` | your Gemini key — embeddings |
| `GROQ_API_KEY` | your Groq key — answers |
| `CHAT_PROVIDER` | `groq` |
| `CHAT_MODEL_NAME` | `openai/gpt-oss-120b` |

The free instance sleeps after 15 minutes idle and takes about a minute
to wake. Open the link yourself before sending it to anyone.

## Run locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=... GROQ_API_KEY=...
export CHAT_PROVIDER=groq CHAT_MODEL_NAME=openai/gpt-oss-120b
python app.py          # http://localhost:8000
```

The index is built from `data/` on first run and cached as `index.npz`.

`/health` returns which provider and model are live — check it first
when an answer looks wrong.

Built by Ahmad Hussain.
