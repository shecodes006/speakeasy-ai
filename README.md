# SpeakEasy AI

**A voice-first AI English speaking coach.** You talk out loud to an AI conversation partner. It acts like a real
person (a friend, an interviewer, or the other side of a negotiation), quietly tracks your mistakes while you
speak, and gives you a report when you finish. Your sessions are saved day by day, so you can see how much you improve.

Built with **Google ADK** (Agent Development Kit), Gemini, FastAPI and plain JavaScript.

<!-- Add your own screenshots to docs/screenshots/ with these names, or edit the paths. -->


## What it does

- **Talk, don't type.** Speak into your microphone; the assistant answers out loud.
- **Seven practice fields:** everyday life, travel, food, movies and music, work and career, plus two role-plays:
  - **Job interview:** the interviewer speaks first, asks realistic questions in stages (background, skills,
    behavioral, situational, wrap-up) and stays in role.
  - **Negotiation:** the other party opens with an offer, pushes back, trades concessions and closes a deal.
- **Mistake tracking while you talk.** A second agent analyzes each of your turns in the background, so
  the conversation never slows down.
- **Session report** when you press stop: accuracy score, mistakes by category, your most common mistakes with
  corrections and explanations, strengths, a focus area and a 3-exercise practice plan.
- **Progress tracking:** daily score chart, every saved session, and an on-demand **overall report** with
  improvement over time, scores and weaknesses per field (only fields you practiced), and what you are good at.
- **Accounts:** username and password, each user sees only their own data.
- **Your choices:** assistant name (Pal, Friend or Buddy), male or female voice, and a pause buffer so it doesn't
  cut you off when you stop to think.

## Demo


https://github.com/user-attachments/assets/36984630-4b15-4ea9-8a8f-ef3d2473746c

[Download / View Demo Video](docs/demo.mov)

### Overall Report
![](docs/screenshots/Overall%20report.png)

### Weak Areas and Improvements
![](docs/screenshots/Weakareas%2C%20in%20word.png)

## How it works

```
Browser (mic + speaker)
  speech-to-text (Chrome)        text-to-speech (edge-tts, played sentence by sentence)
        │                                        ▲
        ▼                                        │
   FastAPI server ──► companion agent ───────────┘     (replies, in character)
        │
        ├──► analyzer agent (background) ──► log_mistake / log_good_phrase tools ──► session state
        ├──► summarizer agent ──► keeps very long conversations going
        ├──► report_writer agent ──► structured session report
        └──► progress_coach agent ──► structured overall report (only when you ask)
                      │
                  SQLite: users, saved sessions
```

| ADK feature | Where it is used |
|---|---|
| `LlmAgent` | Five agents in `speakeasy/agent.py` |
| Tools | The analyzer calls `log_mistake` and `log_good_phrase`, which write to session state |
| Session state | Field, assistant name, role, turn number, summary and the mistake log |
| Dynamic instruction | The companion's prompt is rebuilt every turn from state (name, field, stage, memory) |
| `before_model_callback` | Trims old history so long conversations keep working |
| Structured output | Pydantic schemas for the session report and the overall report |
| `Runner` + `InMemorySessionService` | Wired in `speakeasy/service.py` |

Notes on design choices:

- **The analyzer's output is verified.** It is shown the assistant's line only as context, and the tools check that
  every flagged fragment really appears in the learner's own words, so the assistant's sentences can't become
  your mistakes.
- **Role-play is enforced every turn.** The role and the current stage are part of the instruction on every call,
  not just the first one, which keeps the interviewer on topic.
- **Speech starts early.** Replies are split into sentences, all audio is requested at once, and the first sentence
  plays as soon as it is ready.

## Quick start

Requires **Python 3.11 or newer** (ADK requirement) and **Chrome or Edge** (for speech recognition).

```bash
git clone https://github.com/shecodes006/speakeasy-ai.git
cd speakeasy-ai
python3.12 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then put your Gemini API key in .env
uvicorn server:app --reload
```

Get a key at [Google AI Studio](https://aistudio.google.com/apikey). The Gemini API has a free tier with rate limits
that change over time, so check Google's current limits. If the default model name stops working, set `GEMINI_MODEL`
in `.env` to a current one.

Open http://127.0.0.1:8000, create an account, allow the microphone and press **Start**. **Use headphones**,
otherwise the microphone can hear the assistant and treat it as your speech.

Start the server from inside the project folder. Starting it from somewhere else makes `--reload` watch the wrong
directory.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `GEMINI_API_KEY` | `.env` | required |
| `GEMINI_MODEL` | `.env` | `gemini-3.5-flash-lite` |
| Practice fields and role-play characters | `FIELDS` in `speakeasy/agent.py` | see file |
| Voices | `VOICES` in `server.py` (run `edge-tts --list-voices` for more) | 4 female, 4 male |
| Pause buffer | dropdown on the practice screen | 3 seconds |

To add a field, add one entry to `FIELDS`. It then appears in the app, the scores and the reports.

## How the score works

`score = 100 − 5 × (mistakes per 100 spoken words)`, limited to 0-100, and only calculated for sessions with at least
40 spoken words. It measures **accuracy only**, not fluency, pronunciation or vocabulary range.

## Tests

The tests run offline: a fake model replaces Gemini, so no API key or internet is needed.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

They cover sign-up and login rules, lockout, session isolation between users, the learner-vs-assistant check, role
and stage enforcement, the assistant opening role-play sessions, conversation summarizing, session reports, daily
tracks, per-field weaknesses, improvement, and the on-demand overall report. The browser code is not covered by automated tests.

## Privacy and limitations

- **Your data leaves your machine.** Transcripts of what you say go to Google (Gemini), and the assistant's text goes to
  Microsoft's online voice service through [`edge-tts`](https://github.com/rany2/edge-tts), an unofficial route that
  could stop working. Don't say anything you wouldn't want processed by those services.
- **Speech recognition hides and invents mistakes.** Chrome's recognizer tidies grammar before the app sees it and
  sometimes mishears words, so some real mistakes are missed and some reported ones are the recognizer's errors.
- **Accounts are for local use.** Passwords are hashed (PBKDF2-SHA256) and login attempts are limited, but there is no
  HTTPS, email, or password reset. Don't expose the server to the internet as it is.
- **Unfinished conversations live in memory.** Restarting the server loses a conversation that isn't finished; saved
  reports stay in `speakeasy.db`.
- The assistant is a language model, so it can occasionally drift off its role or make mistakes itself.

## Roadmap

- Local speech recognition (faster-whisper) for filler words, pauses and speaking speed.
- Fluency metrics next to the accuracy score.
- Pronunciation feedback.
- Persistent agent sessions and a production-ready deployment.

## Project structure

```
server.py               FastAPI routes: login, chat, start, report, progress, overall report, tts
speakeasy/
  agent.py              ADK agents, tools, callbacks, practice fields
  service.py            ADK runners and sessions, session-report data
  progress.py           daily tracks, per-field scores, weaknesses, strengths, improvement
  db.py                 SQLite: users, login tokens, saved sessions
static/index.html       the whole UI (vanilla JavaScript)
tests/                  pytest suite (offline)
docs/screenshots/       screenshots for this README
```

## License

MIT. See [LICENSE](LICENSE).
