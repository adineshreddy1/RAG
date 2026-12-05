"""WhatsApp bot via the official Meta WhatsApp Cloud API.

Flow: your phone -> Meta -> POST /whatsapp (webhook) -> RAG pipeline (local) -> Meta send API -> your phone.
"""
import hashlib
import hmac
import json
import logging
import os
import re
from collections import defaultdict, deque

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from rag import llm, store
from rag.pipeline import decline_message, prepare

log = logging.getLogger("whatsapp")
router = APIRouter(prefix="/whatsapp", tags=["whatsapp"])

GRAPH_URL = "https://graph.facebook.com/v21.0"
MAX_LEN = 3900  # WhatsApp text limit is 4096
SETTINGS = {
    "retrieval": {"hybrid": True, "rerank": True, "top_k": 4},
    "rewrite": True, "use_threshold": True, "threshold": 0.30,
}
HELP = ("*Commands*\n/docs - list indexed documents\n/reset - clear our conversation\n/help - this message\n\n"
        "Or just type a question about your documents.")

_history = defaultdict(lambda: deque(maxlen=6))  # per-number chat memory (in RAM)
_seen = deque(maxlen=500)                        # processed message ids (Meta retries webhooks)


def _allowed() -> set[str]:
    return {n.strip().lstrip("+") for n in os.getenv("WHATSAPP_ALLOWED", "").split(",") if n.strip()}


def _check_signature(raw: bytes, header: str | None):
    secret = os.getenv("WHATSAPP_APP_SECRET")
    if not secret:
        raise HTTPException(500, "WHATSAPP_APP_SECRET is not configured")
    expected = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    if not header or not hmac.compare_digest(header, expected):
        raise HTTPException(403, "Bad signature")


def send_text(to: str, body: str):
    url = f"{GRAPH_URL}/{os.getenv('WHATSAPP_PHONE_ID')}/messages"
    headers = {"Authorization": f"Bearer {os.getenv('WHATSAPP_TOKEN')}"}
    payload = {"messaging_product": "whatsapp", "to": to, "type": "text",
               "text": {"body": body[:MAX_LEN], "preview_url": False}}
    r = httpx.post(url, headers=headers, json=payload, timeout=20)
    if r.status_code >= 400:
        log.error("WhatsApp send failed: %s %s", r.status_code, r.text)


def _to_whatsapp_format(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)       # **bold** -> *bold*
    return re.sub(r"^#{1,6}\s*(.+)$", r"*\1*", text, flags=re.M)  # headings -> bold


def answer(sender: str, question: str) -> str:
    if store.get_collection().count() == 0:
        return "No documents are indexed yet. Index some files first."
    history = list(_history[sender])
    p = prepare(question, history, SETTINGS)
    if not p["kept"]:
        return decline_message(p["hits"])
    reply = _to_whatsapp_format("".join(llm.answer_stream(question, history, p["kept"])))
    files = list(dict.fromkeys(h["meta"]["source"] for h in p["kept"]))
    _history[sender].append({"role": "user", "content": question})
    _history[sender].append({"role": "assistant", "content": reply})
    return f"{reply}\n\n📄 Sources: {', '.join(files)}"


def handle_message(msg: dict):
    msg_id, sender = msg.get("id"), msg.get("from", "")
    if msg_id in _seen:
        return
    _seen.append(msg_id)

    if sender not in _allowed():
        log.warning("Ignored message from non-allowlisted number %s", sender)
        return
    if msg.get("type") != "text":
        send_text(sender, "I can only read text messages for now.")
        return

    text = msg["text"]["body"].strip()
    try:
        cmd = text.lower()
        if cmd in ("/help", "help", "hi", "hello"):
            send_text(sender, HELP)
        elif cmd == "/reset":
            _history.pop(sender, None)
            send_text(sender, "Conversation cleared.")
        elif cmd == "/docs":
            docs = store.list_sources()
            body = "\n".join(f"• {d['source']} ({d['chunks']} chunks)" for d in docs) or "No documents indexed."
            send_text(sender, body)
        else:
            send_text(sender, answer(sender, text))
    except Exception:
        log.exception("Failed to answer")
        send_text(sender, "Sorry, something went wrong while answering. Is Ollama running?")


@router.get("")
def verify(mode: str | None = Query(None, alias="hub.mode"),
           token: str | None = Query(None, alias="hub.verify_token"),
           challenge: str | None = Query(None, alias="hub.challenge")):
    """Meta calls this once when you save the webhook URL."""
    expected = os.getenv("WHATSAPP_VERIFY_TOKEN", "")
    if mode == "subscribe" and expected and token and hmac.compare_digest(token, expected):
        return PlainTextResponse(challenge or "")
    raise HTTPException(403, "Verification failed")


@router.post("")
async def receive(request: Request, background: BackgroundTasks):
    raw = await request.body()
    _check_signature(raw, request.headers.get("X-Hub-Signature-256"))
    payload = json.loads(raw)
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                background.add_task(handle_message, msg)  # answer after replying 200 to Meta
    return {"status": "ok"}
