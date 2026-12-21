"""End to end through the HTTP API: chat, memory, session report, saved history, progress, overall report."""
import time

from conftest import FAKE, talk
from speakeasy import db


def test_chat_returns_the_assistants_reply(client, auth):
    r = client.post("/chat", headers=auth, json={"session_id": "c1", "field": "travel", "text": "hello there my friend"})
    assert r.status_code == 200 and r.json()["reply"]


def test_unknown_field_is_rejected(client, auth):
    assert client.post("/chat", headers=auth, json={"session_id": "c2", "field": "bogus", "text": "hi"}).status_code == 400


def test_gemini_failure_returns_502_and_does_not_count_the_turn(client, auth):
    FAKE.fail_next = True
    assert client.post("/chat", headers=auth, json={"session_id": "c3", "field": "everyday", "text": "hello there"}).status_code == 502
    import server
    assert [t for t in server.CONVOS["c3"].turns if t["role"] == "user"] == []


def test_long_conversations_get_summarized(client, auth):
    talk(client, auth, "long", turns=20)
    import server
    conv = server.CONVOS["long"]
    assert conv.summary == "The learner likes apples." and conv.cut > 0
    assert any(c[0] == "summarizer" for c in FAKE.calls)
    assert "The learner likes apples." in [c[1] for c in FAKE.calls if c[0] == "companion"][-1]   # memory reaches the prompt


def test_session_report_contents_and_saving(client, auth):
    talk(client, auth, "rep1", field="work", turns=5)
    rep = client.post("/report", headers=auth, json={"session_id": "rep1"}).json()
    assert rep["field"] == "work" and rep["field_label"] == "Work and career"
    assert rep["stats"]["turns"] == 5 and rep["stats"]["words"] >= 40
    assert 0 <= rep["score"] <= 100
    assert rep["by_category"] == [{"category": "article", "count": 5}]
    assert rep["ai"]["strengths"] and len(rep["ai"]["practice_plan"]) == 3
    assert client.get("/sessions/rep1", headers=auth).json()["score"] == rep["score"]


def test_report_for_a_session_with_no_speech_is_empty(client, auth):
    assert client.post("/report", headers=auth, json={"session_id": "nothing"}).json() == {"empty": True}


def test_short_sessions_are_not_scored(client, auth):
    talk(client, auth, "tiny", turns=1)                     # about 14 words
    assert client.post("/report", headers=auth, json={"session_id": "tiny"}).json()["score"] is None


def test_progress_and_overall_report(client, auth):
    talk(client, auth, "p1", field="interview", turns=5)
    client.post("/report", headers=auth, json={"session_id": "p1"})
    talk(client, auth, "p2", field="everyday", turns=5)
    client.post("/report", headers=auth, json={"session_id": "p2"})

    prog = client.get("/progress", headers=auth).json()
    assert prog["totals"]["sessions"] == 2 and prog["totals"]["days"] == 1
    assert sorted(f["label"] for f in prog["fields"]) == ["Everyday life", "Job interview"]   # only practiced fields

    first = client.post("/overall", headers=auth).json()
    assert first["ai"]["headline"] == "You are improving."
    n = sum(c[0] == "overall" for c in FAKE.calls)
    client.post("/overall", headers=auth)
    assert sum(c[0] == "overall" for c in FAKE.calls) == n          # cached: no second AI call for the same sessions


def test_overall_report_with_no_sessions_is_empty(client, auth):
    assert client.post("/overall", headers=auth).json() == {"empty": True}


def test_each_user_only_sees_their_own_progress(client, auth):
    from conftest import make_user
    talk(client, auth, "mine", turns=5)
    client.post("/report", headers=auth, json={"session_id": "mine"})
    other = make_user(client, "second_user")
    assert client.get("/progress", headers=other).json()["totals"]["sessions"] == 0


def test_daily_tracking_uses_the_session_start_day(client, auth):
    talk(client, auth, "old", turns=5)
    client.post("/report", headers=auth, json={"session_id": "old"})
    rows = db.list_sessions("tester")
    db.save_session("tester", "old", rows[0]["field"], rows[0]["score"], rows[0]["minutes"], rows[0]["report"],
                    created=time.time() - 3 * 86400)
    talk(client, auth, "today", turns=5)
    client.post("/report", headers=auth, json={"session_id": "today"})
    days = [d["day"] for d in client.get("/progress", headers=auth).json()["daily"]]
    assert len(days) == 2 and days == sorted(days)