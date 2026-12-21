"""
Shared test setup. Everything runs offline: a fake model replaces Gemini, the database is a temp file,
and the HTTP client talks to the real FastAPI app. No API key or internet needed.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

ASSISTANT_LINE = "Oh nice, that sounds fun."


class FAKE:
    """What the fake model saw, plus switches to make it misbehave."""
    calls = []          # (kind, system_instruction, last_text)
    fail_next = False


class FakeLlm(BaseLlm):
    model: str = "fake-model"

    async def generate_content_async(self, llm_request, stream=False):
        sysi = str(llm_request.config.system_instruction or "")
        last = llm_request.contents[-1]
        last_text = (last.parts[0].text or "") if last.parts else ""
        text = lambda t: LlmResponse(content=types.Content(role="model", parts=[types.Part(text=t)]))
        call = lambda n, **a: types.Part(function_call=types.FunctionCall(name=n, args=a))

        if "is read aloud" in sysi:                                   # the conversation agent
            if FAKE.fail_next:
                FAKE.fail_next = False
                raise RuntimeError("simulated Gemini failure")
            FAKE.calls.append(("companion", sysi, last_text))
            yield text(ASSISTANT_LINE)
        elif "analyzing what a learner" in sysi:                      # the analyzer: it calls tools
            if last.parts and last.parts[0].function_response:
                yield text("done")
                return
            FAKE.calls.append(("analyzer", sysi, last_text))
            turn = int(last_text.split("Turn number: ")[1].split("\n")[0])
            # It tries to log two real things and two things that only the ASSISTANT said.
            yield LlmResponse(content=types.Content(role="model", parts=[
                call("log_mistake", turn=turn, category="Article", original="a apple",
                     correction="an apple", explanation="Use an before a vowel sound."),
                call("log_mistake", turn=turn, category="Tense", original="that sounds fun",
                     correction="that sounded fun", explanation="LEAK from the assistant"),
                call("log_good_phrase", phrase="discuss the price"),
                call("log_good_phrase", phrase="Oh nice, that sounds fun")]))
        elif "compress a conversation" in sysi:
            FAKE.calls.append(("summarizer", sysi, last_text))
            yield text("The learner likes apples.")
        elif "session report" in sysi:
            FAKE.calls.append(("report", sysi, last_text))
            yield text(json.dumps({"summary": "A good session.", "strengths": ["a", "b", "c"],
                                   "practice_plan": [{"title": "t", "exercise": "e"}] * 3, "focus": "articles"}))
        elif "overall progress report" in sysi:
            FAKE.calls.append(("overall", sysi, last_text))
            yield text(json.dumps({"headline": "You are improving.", "improvement_summary": "Up.",
                                   "strengths": ["s"], "weaknesses": ["w"], "next_steps": ["1", "2", "3"]}))
        else:
            yield text("unexpected prompt")


from speakeasy import db, service          # noqa: E402

service.init(FakeLlm())                    # every agent now uses the fake model

import server                              # noqa: E402


@pytest.fixture(autouse=True)
def fresh_state(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB", str(tmp_path / "test.db"))
    server.CONVOS.clear()
    server._failures.clear()
    server._overall_cache.clear()
    FAKE.calls = []
    FAKE.fail_next = False


@pytest.fixture
def client():
    return TestClient(server.app)


def make_user(client, username="tester", password="secret1"):
    token = client.post("/signup", json={"username": username, "password": password}).json()["token"]
    return {"Authorization": "Bearer " + token}


@pytest.fixture
def auth(client):
    headers = make_user(client)
    client.post("/prefs", headers=headers, json={"assistant_name": "Pal", "voice": "en-US-GuyNeural"})
    return headers


def talk(client, auth, sid, field="everyday", turns=5):
    """Send some learner turns that contain a real mistake ('a apple') and a nice phrase."""
    for i in range(turns):
        r = client.post("/chat", headers=auth, json={
            "session_id": sid, "field": field,
            "text": f"yesterday I would like a apple and I want to discuss the price please {i}"})
        assert r.status_code == 200, r.text