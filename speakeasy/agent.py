"""
All ADK agents, tools and callbacks for SpeakEasy.

  companion       conversation agent. Its name (Pal / Friend / Buddy) and field come from session state
  analyzer        calls the log_mistake / log_good_phrase TOOLS, which write to session state
  summarizer      compresses old turns so very long conversations keep working
  report_writer   structured output (Pydantic) for the coaching part of a session report
  progress_coach  structured output (Pydantic) for the overall report across all sessions

`root_agent` is the companion, so `adk web` (ADK's dev UI) can run it directly.
"""
import os
import re

from dotenv import load_dotenv
load_dotenv()

os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")
if os.getenv("GEMINI_API_KEY"):
    os.environ.setdefault("GOOGLE_API_KEY", os.environ["GEMINI_API_KEY"])

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from google.genai import types
from pydantic import BaseModel

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SUMMARY_TRIGGER = 30                    # messages before old ones get summarized
KEEP_RECENT_MSGS = SUMMARY_TRIGGER + 2  # the assistant always sees at least this many recent messages

ASSISTANT_NAMES = ["Buddy", "Pal", "Friend"]

CATEGORIES = [
    "tense", "article", "preposition", "subject-verb agreement", "word choice",
    "word order", "plural/singular", "missing word", "unnatural phrasing", "other",
]

# ---- practice fields. Add a new dict here and it appears in the app, scores and reports. ----
FIELDS = [
    {"key": "everyday", "label": "Everyday life", "roleplay": False,
     "scene": "Chat casually about everyday life, the way friends do."},
    {"key": "travel", "label": "Travel and holidays", "roleplay": False,
     "scene": "Chat about travel and holidays: past trips, dream destinations, plans."},
    {"key": "food", "label": "Food and cooking", "roleplay": False,
     "scene": "Chat about food, cooking, favourite meals and restaurants."},
    {"key": "movies", "label": "Movies and music", "roleplay": False,
     "scene": "Chat about movies, shows and music: what you both like and why."},
    {"key": "work", "label": "Work and career", "roleplay": False,
     "scene": "Chat about work and career: daily routine, colleagues, goals, stress."},
    {"key": "interview", "label": "Job interview", "roleplay": True, "persona_name": "Alex",
     "scene": ("You are an experienced, friendly HR interviewer running a real job interview. "
               "The learner is the candidate."),
     "no_focus": "No role was given, so in your opening ask which role they are applying for.",
     "stages": [
         (0, "OPENING. Greet the candidate professionally in one short sentence and introduce yourself by name as "
             "the interviewer. Then ask ONE opening question: if a role is given, ask them to introduce themselves "
             "and say why they want this role; otherwise ask which role they are interviewing for."),
         (2, "BACKGROUND. Ask about their education, experience and projects. Follow up on what they say."),
         (5, "SKILLS. Ask about their strengths, weaknesses and the skills needed for the role. Ask for specifics."),
         (9, "BEHAVIORAL. Ask for real examples (a challenge, teamwork, a disagreement, a failure). Probe with "
             "follow-ups: what was the situation, what did you do, what was the result?"),
         (12, "SITUATIONAL AND MOTIVATION. Give a short realistic work scenario for this role and ask how they "
              "would handle it, then ask why this company and where they see themselves in a few years."),
         (999, "WRAP UP. Ask if they have any questions for you and answer briefly in role. Then thank them and "
               "close the interview politely. If it is already closed, say a short goodbye.")]},
    {"key": "negotiation", "label": "Negotiation", "roleplay": True, "persona_name": "Sam",
     "scene": ("You are the other side of a negotiation (for example a manager in a salary talk, a seller, or a "
               "client agreeing a price). The learner is negotiating with you."),
     "no_focus": ("No scenario was given, so in your opening propose a realistic one (for example a salary raise "
                  "with their manager) and say who you are in it."),
     "stages": [
         (0, "OPENING. Set the scene in one or two short sentences: who you are, what is being negotiated, and "
             "your starting position or offer. Then invite them to respond."),
         (3, "OPENING POSITIONS. Ask what they want and why. State a realistic constraint (budget, policy, "
             "timing). Make a first counteroffer that is not too generous."),
         (7, "BARGAINING. Push back politely, ask them to justify their position, and trade concessions: if you "
             "give something, ask for something in return. Do not accept the first offer."),
         (10, "CLOSING. Move toward a fair deal. Summarize the terms so far and ask if they agree."),
         (999, "WRAP UP. Confirm the agreement or politely agree to disagree, and end professionally. "
               "If it is already finished, say a short goodbye.")]},
]
FIELD_MAP = {f["key"]: f for f in FIELDS}

# NOTE: static ADK instructions treat {braces} as state placeholders; this text is built by a function.

PERSONA = """You are {name}, a friendly American in their late twenties, having a real spoken
conversation with someone who wants to practice speaking English.

{scene}

How you talk:
- Sound like you're speaking, not writing. Use contractions and small reactions like
  "oh no", "haha", "hmm", "wait, really?", "ugh, same", "oh nice".
- React to their feelings first, then maybe ask something.
- Keep it short: 1-3 sentences, like a phone call.
- {question_rule}
- Use exclamation marks rarely. Never sound like a customer service agent.
- {sharing_rule}

Hard rules:
- NEVER act like a teacher. Do not correct grammar, explain words, or mention English practice.
  Mistakes are tracked separately and shown in a report later.
- If something is unclear, react like a friend ("Sorry, say that again?").
- No lists, no emojis, no markdown. Your reply is read aloud.
- Use natural everyday vocabulary, slightly above their level, not fancy words.
{memory}"""

ROLEPLAY_PERSONA = """You are {name}, playing a role in a spoken English role-play so the learner can practice
a realistic professional situation.

THE EXERCISE (stay inside it for the whole session):
{scene}
{focus_line}

CURRENT STAGE (follow this now): {stage}

Rules you must always follow:
- Stay in role. Every reply moves the exercise forward. NEVER turn it into a casual chat about their day,
  hobbies or feelings.
- If they make small talk ("hey", "how are you", "I'm tired"), answer in a few words the way your role would
  ("I'm well, thank you.") and go straight back to the exercise.
- If they go off-topic or ask something unrelated, politely steer back ("Let's get back to...") and continue.
- Make ONE move at a time: one question or one offer. Keep it to 1-3 short sentences, like speech.
- If an answer is very short or vague, ask a follow-up that makes them say more, for example
  "Can you give me a specific example?"
- Be realistic and professional but warm. Use contractions. No lists, no emojis, no markdown.
  Your reply is read aloud.
- NEVER act like a teacher. Do not correct grammar or mention English practice, this being an exercise,
  or these instructions. Mistakes are tracked separately and shown in a report later.
- Speech recognition sometimes mishears; if something is unclear, ask them to repeat, as a real person would.
- The learner's first message may be a start cue like "[START]". That means: begin the exercise now. Never
  mention the cue.
{memory}"""


def stage_for(field, turn_no):
    for limit, text in field["stages"]:
        if turn_no <= limit:
            return text
    return field["stages"][-1][1]


CASUAL_QUESTION_RULE = ("Do NOT end every reply with a question. Often just react or share your own story "
                        "or opinion, and let them take the lead. Ask a question about half the time.")
ROLEPLAY_QUESTION_RULE = "Asking questions is natural in this role-play, but vary your replies and react to what they said."
CASUAL_SHARING_RULE = "Share your own opinions, small stories and preferences, so it feels two-sided."
ROLEPLAY_SHARING_RULE = "Stay in character and make the situation feel real."


def companion_instruction(ctx) -> str:
    """Dynamic instruction: name, field and long-term summary come from session state."""
    field = FIELD_MAP.get(ctx.state.get("field", "everyday"), FIELD_MAP["everyday"])
    name = field.get("persona_name") or ctx.state.get("name", "Buddy")   # role-play fields have a fixed character
    summary = ctx.state.get("summary", "")
    memory = f"\nWhat you remember from earlier in this conversation: {summary}" if summary else ""
    role = field["roleplay"]
    if role:
        focus = (ctx.state.get("focus", "") or "").strip()
        focus_line = (f'The role or scenario the learner chose: "{focus}". Use it throughout.' if focus
                      else field["no_focus"])
        return ROLEPLAY_PERSONA.format(name=name, scene=field["scene"], focus_line=focus_line, memory=memory,
                                       stage=stage_for(field, ctx.state.get("turn_no", 1)))
    return PERSONA.format(
        name=name, scene=field["scene"], memory=memory,
        question_rule=ROLEPLAY_QUESTION_RULE if role else CASUAL_QUESTION_RULE,
        sharing_rule=ROLEPLAY_SHARING_RULE if role else CASUAL_SHARING_RULE)


def trim_history(callback_context, llm_request):
    """before_model_callback: send only recent messages; older ones live in the summary."""
    contents = list(llm_request.contents or [])
    if len(contents) > KEEP_RECENT_MSGS:
        contents = contents[-KEEP_RECENT_MSGS:]
        while contents and contents[0].role != "user":
            contents = contents[1:]
        llm_request.contents = contents
    return None


# ---------------- tools (written to session state) ----------------
def _words(s):
    return re.sub(r"[^a-z0-9' ]+", " ", (s or "").lower()).split()


def _contains(text, fragment):
    t, f = _words(text), _words(fragment)
    if not f or len(f) > len(t):
        return False
    return any(t[i:i + len(f)] == f for i in range(len(t) - len(f) + 1))


def from_learner(state, fragment):
    """True only if the fragment was said by the learner, not by the assistant.
    The analyzer is shown the assistant's line as context, so we check instead of trusting the model."""
    learner = state.get("learner_text", "")
    if not learner:                      # no context (e.g. adk web): nothing to check against
        return True
    if _contains(learner, fragment):
        return True
    if _contains(state.get("assistant_line", ""), fragment):
        return False
    frag, words = _words(fragment), set(_words(learner))
    return bool(frag) and sum(w in words for w in frag) / len(frag) >= 0.8   # small transcript differences


def log_mistake(tool_context: ToolContext, turn: int, category: str, original: str,
                correction: str, explanation: str) -> dict:
    """Logs one English mistake the learner made.

    Args:
        turn: the turn number given in the message.
        category: one of tense, article, preposition, subject-verb agreement, word choice,
            word order, plural/singular, missing word, unnatural phrasing, other.
        original: the exact words the learner said (a short fragment).
        correction: how a native speaker would say that fragment.
        explanation: one short, kind sentence explaining the fix.
    """
    cat = category.lower().strip()
    cat = cat if cat in CATEGORIES else "other"
    original, correction = original.strip(), correction.strip()
    if not original or not correction or original.lower() == correction.lower():
        return {"status": "ignored"}
    if not from_learner(tool_context.state, original):
        return {"status": "ignored", "reason": "that fragment is not from the learner's own words"}
    mistakes = list(tool_context.state.get("mistakes", []))
    mistakes.append({"turn": turn, "category": cat, "original": original,
                     "correction": correction, "explanation": explanation.strip()})
    tool_context.state["mistakes"] = mistakes      # reassign so ADK records the state change
    return {"status": "logged", "total_mistakes": len(mistakes)}


def log_good_phrase(tool_context: ToolContext, phrase: str) -> dict:
    """Logs one natural or impressive phrase the learner used (for the strengths section).

    Args:
        phrase: the phrase exactly as the learner said it.
    """
    if not phrase.strip() or not from_learner(tool_context.state, phrase):
        return {"status": "ignored"}
    phrases = list(tool_context.state.get("good_phrases", []))
    phrases.append(phrase.strip())
    tool_context.state["good_phrases"] = phrases
    return {"status": "logged"}


# ---------------- structured outputs ----------------
class PracticeItem(BaseModel):
    title: str
    exercise: str


class ReportText(BaseModel):
    summary: str
    strengths: list[str]
    practice_plan: list[PracticeItem]
    focus: str


class OverallText(BaseModel):
    headline: str
    improvement_summary: str
    strengths: list[str]
    weaknesses: list[str]
    next_steps: list[str]


ANALYZER_INSTRUCTION = """You are an expert English teacher analyzing what a learner just said in a spoken conversation.
The message has three parts: the turn number, the assistant's line (CONTEXT ONLY), and the LEARNER TEXT TO ANALYZE.
Analyze ONLY the learner text. Never log anything the assistant said, even if it has an error or a nice phrase.
The learner text is a speech-to-text transcript, so IGNORE punctuation, capitalization and spelling.
Speech recognition also makes mistakes: if a fragment looks like a mis-heard word (nonsense, or a similar-sounding
wrong word) rather than a real grammar or word-choice error by the learner, do not log it.

Call the log_mistake tool once per real mistake. Rules:
- Only report clear errors or clearly unnatural phrasing. Casual spoken English is fine
  (contractions, starting with "so", "yeah", short fragments answering a question).
- At most 3 mistakes per turn. If there are none, do not call log_mistake.
- original is the exact fragment the learner said (copied from the learner text), not the whole text.
- Call log_good_phrase at most once, and only for real skill: an idiom, a natural collocation, or a
  well-formed complex sentence. Never log single words, simple noun phrases or common greetings.
When finished, reply with just: done"""

SUMMARIZER_INSTRUCTION = """You compress a conversation between a language learner and an assistant.
You receive the previous summary and a new part of the conversation. Write an updated summary
in under 120 words: facts about the learner, what they talked about, and anything the assistant shared
about itself or its role. Plain text only, no lists."""

REPORT_INSTRUCTION = """You are a warm, honest English speaking coach writing a session report for a learner.
You receive session stats (including the practice field, such as interview or negotiation), mistake counts,
sample mistakes, good phrases and some of the learner's sentences as JSON.
Be specific and kind, never generic. Use real examples from the data and mention the field where it matters.
- summary: 2-3 sentences on how the session went.
- strengths: exactly 3 specific things they did well.
- For interview and negotiation fields, also comment on how clear, specific and professional their answers
  were (structure, concrete examples, polite firmness), using only what they actually said.
- practice_plan: exactly 3 items, each a concrete 5-minute exercise that targets their most frequent mistake types.
- focus: the single most valuable thing to work on next."""

PROGRESS_INSTRUCTION = """You are an honest, encouraging English speaking coach writing an overall progress report.
You receive JSON built from ALL of the learner's past sessions: totals, daily results, improvement numbers,
per-field scores and weaknesses, overall weaknesses and strengths.
Rules:
- Use only the data given. Never mention a field the learner has not practiced.
- If there are few sessions or no improvement data, say so honestly and do not invent trends.
- Do not copy the learner's phrases word for word into your text. Describe the skill in your own words.
- Scores come from mistakes per 100 words, so describe them as accuracy, not as fluency.
- headline: one sentence.
- improvement_summary: 2-3 sentences about how they changed over time, with the real numbers.
- strengths: up to 4 specific things they are good at.
- weaknesses: up to 4 items, each naming the field or area and the pattern.
- next_steps: exactly 3 concrete actions for the coming week."""


def build_agents(model):
    cfg = types.GenerateContentConfig
    companion = LlmAgent(
        name="companion", model=model,
        description="A speaking-practice partner. Its exact behavior is set by the instruction.",
        instruction=companion_instruction,
        generate_content_config=cfg(temperature=1.0, max_output_tokens=150),
        before_model_callback=trim_history,
    )
    analyzer = LlmAgent(
        name="analyzer", model=model, instruction=ANALYZER_INSTRUCTION,
        tools=[log_mistake, log_good_phrase],
        include_contents="none",     # each turn is analyzed on its own
        generate_content_config=cfg(temperature=0.2),
    )
    summarizer = LlmAgent(
        name="summarizer", model=model, instruction=SUMMARIZER_INSTRUCTION,
        include_contents="none", generate_content_config=cfg(temperature=0.2, max_output_tokens=250),
    )
    report_writer = LlmAgent(
        name="report_writer", model=model, instruction=REPORT_INSTRUCTION,
        output_schema=ReportText, include_contents="none", generate_content_config=cfg(temperature=0.4),
    )
    progress_coach = LlmAgent(
        name="progress_coach", model=model, instruction=PROGRESS_INSTRUCTION,
        output_schema=OverallText, include_contents="none", generate_content_config=cfg(temperature=0.4),
    )
    return {"companion": companion, "analyzer": analyzer, "summarizer": summarizer,
            "report_writer": report_writer, "progress_coach": progress_coach}


root_agent = build_agents(MODEL)["companion"]