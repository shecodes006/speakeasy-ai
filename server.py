"""
SpeakEasy server (ADK version) with login, daily tracking and progress reports.
Run: uvicorn server:app --reload     (keys live in .env)
For local use: accounts are username + password in a local SQLite file. Do not expose this to the internet as is.
"""
import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import edge_tts
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from speakeasy import db, progress, service
from speakeasy.agent import (ASSISTANT_NAMES, CATEGORIES, FIELD_MAP, FIELDS, KEEP_RECENT_MSGS,
                             SUMMARY_TRIGGER)

app = FastAPI()

BASE = Path(__file__).resolve().parent
STATIC = BASE / "static"
_page = (STATIC / "index.html")
_text = _page.read_text(encoding="utf-8") if _page.exists() else ""
print(f"[speakeasy] serving the page from: {_page}")
print("[speakeasy] page check:", "OK (new page with login)" if "id=\"authGo\"" in _text
      else "WRONG: this is an OLD or missing index.html, replace it")

# Run `edge-tts --list-voices` to see all voices you can add here.
VOICES = {
    "female": [("en-US-AriaNeural", "Aria"), ("en-US-JennyNeural", "Jenny"),
               ("en-US-AvaNeural", "Ava"), ("en-US-EmmaNeural", "Emma")],
    "male": [("en-US-GuyNeural", "Guy"), ("en-US-AndrewNeural", "Andrew"),
             ("en-US-BrianNeural", "Brian"), ("en-US-ChristopherNeural", "Christopher")],
}
ALLOWED_VOICES = {v for group in VOICES.values() for v, _ in group}
LABELS = {f["key"]: f["label"] for f in FIELDS}


# ---------- auth ----------
def auth(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Please log in.")
    user = db.user_for_token(authorization[7:].strip())
    if not user:
        raise HTTPException(status_code=401, detail="Please log in again.")
    return user


_failures: dict[str, list[float]] = {}


class Creds(BaseModel):
    username: str
    password: str


@app.post("/signup")
def signup(body: Creds):
    try:
        user = db.create_user(body.username, body.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"token": db.new_token(user), "username": user}


@app.post("/login")
def login(body: Creds):
    key = body.username.strip().lower()
    recent = [t for t in _failures.get(key, []) if time.time() - t < 600]
    if len(recent) >= 5:
        raise HTTPException(status_code=429, detail="Too many wrong attempts. Try again in 10 minutes.")
    if not db.verify_user(key, body.password):
        _failures[key] = recent + [time.time()]
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    _failures.pop(key, None)
    return {"token": db.new_token(key), "username": key}


@app.post("/logout")
def logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.lower().startswith("bearer "):
        db.delete_token(authorization[7:].strip())
    return {"ok": True}


@app.get("/me")
def me(user: str = Depends(auth)):
    u = db.get_user(user)
    return {
        "username": user,
        "prefs": {"assistant_name": u["assistant_name"], "voice": u["voice"]},
        "fields": [{"key": f["key"], "label": f["label"], "roleplay": f["roleplay"],
                    "persona_name": f.get("persona_name", "")} for f in FIELDS],
        "names": ASSISTANT_NAMES,
        "voices": {g: [{"id": i, "label": l} for i, l in vs] for g, vs in VOICES.items()},
    }


class Prefs(BaseModel):
    assistant_name: str
    voice: str


@app.post("/prefs")
def prefs(body: Prefs, user: str = Depends(auth)):
    if body.assistant_name not in ASSISTANT_NAMES or body.voice not in ALLOWED_VOICES:
        raise HTTPException(status_code=400, detail="Unknown name or voice.")
    db.set_prefs(user, body.assistant_name, body.voice)
    return {"ok": True}


# ---------- conversation ----------
class Conversation:
    """Plain Python record of the transcript. Agent state lives in ADK sessions."""
    def __init__(self, sid, username, field, name, focus=""):
        self.id, self.username, self.field, self.name, self.focus = sid, username, field, name, focus
        self.started = self.last = time.time()
        self.turns = []                 # {"role": "user"|"model", "text": str}
        self.cut = 0                    # turns before this index are covered by the summary
        self.summary = ""
        self.pending = 0                # analyses still running
        self.summarizing = False


CONVOS: dict[str, Conversation] = {}


async def analyze_task(c, user_text, assistant_line, turn_no):
    try:
        await service.analyze(c.id, turn_no, assistant_line, user_text)
    except Exception as e:
        print(f"[analyzer] failed: {e}")
    finally:
        c.pending -= 1


async def summarize_task(c):
    if c.summarizing or len(c.turns) - c.cut < SUMMARY_TRIGGER:
        return
    c.summarizing = True
    try:
        new_cut = ((len(c.turns) - (KEEP_RECENT_MSGS - 12)) // 2) * 2   # cut on a user message
        c.summary = await service.summarize_into_state(c.id, c.summary, list(c.turns[c.cut:new_cut]))
        c.cut = new_cut
    except Exception as e:
        print(f"[summary] failed: {e}")
    finally:
        c.summarizing = False


def owned(sid, user):
    c = CONVOS.get(sid)
    if c is not None and c.username != user:
        raise HTTPException(status_code=403, detail="Not your session.")
    return c


class StartIn(BaseModel):
    session_id: str
    field: str
    focus: str = ""


@app.post("/start")
async def start(body: StartIn, user: str = Depends(auth)):
    """Role-play fields: the assistant speaks first, in role, so the session is focused from the first line."""
    f = FIELD_MAP.get(body.field)
    if not f or not f["roleplay"]:
        raise HTTPException(status_code=400, detail="This field does not use an opening.")
    c = owned(body.session_id, user)
    if c is not None and c.turns:
        return {"reply": next((t["text"] for t in c.turns if t["role"] == "model"), "")}
    focus = " ".join(body.focus.split())[:80]
    name = db.get_user(user)["assistant_name"]
    c = CONVOS[body.session_id] = Conversation(body.session_id, user, body.field, name, focus)
    await service.create_conversation(c.id, c.field, c.name, c.focus)
    t0 = time.time()
    try:
        reply = await service.companion_reply(c.id, "[START]", turn_no=0)
        print(f"[timing] gemini opening: {time.time() - t0:.1f}s")
    except Exception as e:
        CONVOS.pop(body.session_id, None)
        raise HTTPException(status_code=502, detail=f"Gemini error: {e}")
    c.turns.append({"role": "model", "text": reply})      # the "[START]" cue is not one of the learner's turns
    return {"reply": reply}


class ChatIn(BaseModel):
    session_id: str
    field: str = "everyday"
    text: str


@app.post("/chat")
async def chat(body: ChatIn, bg: BackgroundTasks, user: str = Depends(auth)):
    c = owned(body.session_id, user)
    if c is None:
        if body.field not in FIELD_MAP:
            raise HTTPException(status_code=400, detail="Unknown field.")
        name = db.get_user(user)["assistant_name"]
        c = CONVOS[body.session_id] = Conversation(body.session_id, user, body.field, name)
        await service.create_conversation(c.id, c.field, c.name)
    prev = next((t["text"] for t in reversed(c.turns) if t["role"] == "model"), "")
    c.turns.append({"role": "user", "text": body.text})
    c.last = time.time()
    turn_no = sum(1 for t in c.turns if t["role"] == "user")
    c.pending += 1
    t0 = time.time()
    try:
        reply = await service.companion_reply(c.id, body.text, turn_no)
        print(f"[timing] gemini reply: {time.time() - t0:.1f}s")
    except Exception as e:
        c.turns.pop()
        c.pending -= 1
        raise HTTPException(status_code=502, detail=f"Gemini error: {e}")
    c.turns.append({"role": "model", "text": reply})
    bg.add_task(analyze_task, c, body.text, prev, turn_no)
    bg.add_task(summarize_task, c)
    return {"reply": reply}


class ReportIn(BaseModel):
    session_id: str


@app.post("/report")
async def report(body: ReportIn, user: str = Depends(auth)):
    c = owned(body.session_id, user)
    if not c or not any(t["role"] == "user" for t in c.turns):
        return {"empty": True}
    deadline = time.time() + 25
    while c.pending > 0 and time.time() < deadline:
        await asyncio.sleep(0.3)
    mistakes, good = await service.get_analysis(c.id)
    rep = await service.build_report(c.field, LABELS[c.field], c.started, c.last,
                                     list(c.turns), mistakes, good, c.focus)
    db.save_session(user, c.id, c.field, rep["score"], rep["stats"]["minutes"], rep, created=c.started)
    return rep


@app.get("/sessions/{sid}")
def one_session(sid: str, user: str = Depends(auth)):
    rep = db.get_report(user, sid)
    if rep is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return rep


# ---------- progress ----------
@app.get("/progress")
def get_progress(user: str = Depends(auth)):
    return progress.build_progress(db.list_sessions(user), LABELS, CATEGORIES)


_overall_cache: dict = {}


@app.post("/overall")
async def overall(user: str = Depends(auth)):
    rows = db.list_sessions(user)
    if not rows:
        return {"empty": True}
    data = progress.build_progress(rows, LABELS, CATEGORIES)
    key = (user, len(rows), rows[-1]["created"])        # same sessions, same report: no new AI call
    if key not in _overall_cache:
        _overall_cache[key] = await service.overall_text(data)
    return {"data": data, "ai": _overall_cache[key]}


# ---------- voice ----------
class TTSIn(BaseModel):
    text: str
    voice: str = "en-US-AriaNeural"


@app.post("/tts")
async def tts(body: TTSIn, user: str = Depends(auth)):
    voice = body.voice if body.voice in ALLOWED_VOICES else "en-US-AriaNeural"
    t0 = time.time()
    try:
        audio = b""
        async for chunk in edge_tts.Communicate(body.text, voice, rate="-4%").stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"tts failed: {e}")
    if not audio:
        raise HTTPException(status_code=502, detail="tts returned no audio")
    print(f"[timing] tts: {time.time() - t0:.1f}s for {len(body.text)} characters")
    return Response(content=audio, media_type="audio/mpeg")


@app.get("/")
def index():
    # no-store: the browser must never reuse an old copy of the page
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")