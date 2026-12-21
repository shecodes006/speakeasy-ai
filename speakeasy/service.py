"""Glue between FastAPI and the ADK agents: runners, sessions, report data."""
import asyncio
import json
import re
import uuid
from collections import Counter, defaultdict

from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from . import progress
from .agent import MODEL, OverallText, ReportText, build_agents

APP = "speakeasy"      # must match the package folder name
USER = "learner"

session_service = InMemorySessionService()
RUNNERS: dict[str, Runner] = {}
_analysis_locks: dict[str, asyncio.Lock] = {}


def init(model=MODEL):
    """Build the agents and one Runner per agent. Tests pass a fake model here."""
    for name, agent in build_agents(model).items():
        RUNNERS[name] = Runner(app_name=APP, agent=agent, session_service=session_service)


init()


async def _run(agent_name, session_id, text, state_delta=None):
    msg = types.Content(role="user", parts=[types.Part(text=text)])
    final = ""
    async for event in RUNNERS[agent_name].run_async(user_id=USER, session_id=session_id,
                                                     new_message=msg, state_delta=state_delta):
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(p.text or "" for p in event.content.parts if p.text)
    return final.strip()


async def _fresh_session(state=None):
    sid = uuid.uuid4().hex
    await session_service.create_session(app_name=APP, user_id=USER, session_id=sid, state=state or {})
    return sid


# ---------- per-conversation sessions ----------
async def create_conversation(sid, field, name, focus=""):
    for suffix in (":chat", ":analysis"):          # a retry with the same id starts clean
        try:
            await session_service.delete_session(app_name=APP, user_id=USER, session_id=sid + suffix)
        except Exception:
            pass
    await session_service.create_session(app_name=APP, user_id=USER, session_id=f"{sid}:chat",
                                         state={"field": field, "name": name, "focus": focus,
                                                "summary": "", "turn_no": 0})
    await session_service.create_session(app_name=APP, user_id=USER, session_id=f"{sid}:analysis",
                                         state={"mistakes": [], "good_phrases": []})
    _analysis_locks[sid] = asyncio.Lock()


async def companion_reply(sid, text, turn_no=1):
    reply = await _run("companion", f"{sid}:chat", text, state_delta={"turn_no": turn_no})
    return reply or "Sorry, could you say that again?"


async def analyze(sid, turn_no, assistant_line, user_text):
    prompt = (f'Turn number: {turn_no}\n'
              f'CONTEXT ONLY, do not analyze (what the assistant said): "{assistant_line}"\n'
              f'LEARNER TEXT TO ANALYZE: "{user_text}"')
    async with _analysis_locks[sid]:        # one analysis at a time, so state writes don't collide
        await _run("analyzer", f"{sid}:analysis", prompt,
                   state_delta={"learner_text": user_text, "assistant_line": assistant_line})


async def get_analysis(sid):
    s = await session_service.get_session(app_name=APP, user_id=USER, session_id=f"{sid}:analysis")
    return list(s.state.get("mistakes", [])), list(s.state.get("good_phrases", []))


async def summarize_into_state(sid, old_summary, old_turns):
    convo = "\n".join(("Learner: " if t["role"] == "user" else "Assistant: ") + t["text"] for t in old_turns)
    prompt = f"Previous summary: {old_summary or '(none)'}\n\nNew conversation part:\n{convo}"
    new_summary = await _run("summarizer", await _fresh_session(), prompt)
    chat = await session_service.get_session(app_name=APP, user_id=USER, session_id=f"{sid}:chat")
    await session_service.append_event(chat, Event(
        author="system", actions=EventActions(state_delta={"summary": new_summary})))
    return new_summary


# ---------- session report ----------
def compute_stats(started, last, turns, mistakes):
    user_turns = [t["text"] for t in turns if t["role"] == "user"]
    words = [w for t in user_turns for w in re.findall(r"[A-Za-z']+", t)]
    n = len(words)
    return {
        "minutes": max(1, round((last - started) / 60)),
        "turns": len(user_turns),
        "words": n,
        "avg_words_per_turn": round(n / len(user_turns), 1) if user_turns else 0,
        "longest_turn_words": max((len(re.findall(r"[A-Za-z']+", t)) for t in user_turns), default=0),
        "unique_words": len({w.lower() for w in words}),
        "mistakes_total": len(mistakes),
        "mistakes_per_100_words": round(100 * len(mistakes) / n, 1) if n else 0,
    }


def group_mistakes(mistakes):
    by_cat = Counter(m["category"] for m in mistakes)
    grouped = defaultdict(list)
    for m in mistakes:
        grouped[m["category"]].append(m)
    top = []
    for cat, count in by_cat.most_common(5):
        seen, examples = set(), []
        for m in grouped[cat]:
            if m["original"].lower() not in seen:
                seen.add(m["original"].lower())
                examples.append({k: m[k] for k in ("original", "correction", "explanation")})
        top.append({"category": cat, "count": count, "examples": examples[:2]})
    return [{"category": c, "count": n} for c, n in by_cat.most_common()], top


async def build_report(field_key, field_label, started, last, turns, mistakes, good_phrases, focus=""):
    stats = compute_stats(started, last, turns, mistakes)
    score = progress.compute_score(stats["words"], stats["mistakes_per_100_words"])
    by_category, top = group_mistakes(mistakes)
    context = {
        "field": field_label, "role_or_scenario": focus, "stats": stats, "score_out_of_100": score,
        "mistake_counts": {c["category"]: c["count"] for c in by_category},
        "sample_mistakes": mistakes[:20], "good_phrases": good_phrases[:8],
        "learner_sample_sentences": [t["text"] for t in turns if t["role"] == "user"][:12],
    }
    try:
        text = await _run("report_writer", await _fresh_session(), json.dumps(context))
        ai = ReportText.model_validate_json(text).model_dump()
    except Exception as e:
        print(f"[report] coaching text failed: {e}")
        ai = {"summary": "The coaching text could not be generated this time, but your stats and mistakes are below.",
              "strengths": [], "practice_plan": [], "focus": ""}
    return {"field": field_key, "field_label": field_label, "score": score, "stats": stats,
            "by_category": by_category, "top_mistakes": top, "good_phrases": good_phrases[:5], "ai": ai}


# ---------- overall report (only when the user asks for it) ----------
async def overall_text(data):
    try:
        text = await _run("progress_coach", await _fresh_session(), json.dumps(data))
        return OverallText.model_validate_json(text).model_dump()
    except Exception as e:
        print(f"[overall] coaching text failed: {e}")
        return {"headline": "Your numbers are below. The written coaching could not be generated this time.",
                "improvement_summary": "", "strengths": [], "weaknesses": [], "next_steps": []}