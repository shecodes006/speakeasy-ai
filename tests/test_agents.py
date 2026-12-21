"""Agent behavior: roles, names, stages, and the check that stops the assistant's words becoming 'your mistakes'."""
from conftest import ASSISTANT_LINE, FAKE, talk
from speakeasy.agent import FIELD_MAP, companion_instruction, from_learner, stage_for


class Ctx:                                   # stands in for ADK's read-only context
    def __init__(self, **state):
        self.state = state


# ---- the learner-vs-assistant check (no model involved) ----
def test_fragment_from_the_learner_is_accepted():
    state = {"learner_text": "yesterday I go to a market", "assistant_line": "Where did you go?"}
    assert from_learner(state, "I go to a market")


def test_fragment_only_the_assistant_said_is_rejected():
    state = {"learner_text": "I like pizza", "assistant_line": "Oh nice, that sounds fun."}
    assert not from_learner(state, "that sounds fun")


def test_small_transcript_differences_are_tolerated_but_unrelated_text_is_not():
    state = {"learner_text": "i go to the market yesterday", "assistant_line": ""}
    assert from_learner(state, "I go to a market yesterday")
    assert not from_learner(state, "completely different words here")


def test_no_context_means_no_check():
    assert from_learner({}, "anything at all")


# ---- through the full agent pipeline ----
def test_assistant_words_never_end_up_in_the_report(client, auth):
    talk(client, auth, "s1", turns=5)
    rep = client.post("/report", headers=auth, json={"session_id": "s1"}).json()
    originals = [ex["original"] for t in rep["top_mistakes"] for ex in t["examples"]]
    assert originals == ["a apple"]                       # only what the learner said
    assert rep["stats"]["mistakes_total"] == 5            # 1 real mistake per turn, the leaked one never counted
    assert rep["good_phrases"] and set(rep["good_phrases"]) == {"discuss the price"}
    assert ASSISTANT_LINE.lower().strip(".") not in " ".join(rep["good_phrases"]).lower()


def test_analyzer_is_told_the_assistant_line_is_context_only(client, auth):
    talk(client, auth, "s2", turns=2)
    prompts = [c[2] for c in FAKE.calls if c[0] == "analyzer"]
    assert prompts and all("CONTEXT ONLY" in p and "LEARNER TEXT TO ANALYZE" in p for p in prompts)


# ---- role-play fields ----
def test_role_play_characters_have_fixed_names_and_casual_fields_use_your_choice():
    interviewer = FIELD_MAP["interview"]["persona_name"]          # read from agent.py, so renaming never breaks this
    negotiator = FIELD_MAP["negotiation"]["persona_name"]
    assert f"You are {interviewer}" in companion_instruction(Ctx(name="Pal", field="interview", turn_no=1))
    assert f"You are {negotiator}" in companion_instruction(Ctx(name="Pal", field="negotiation", turn_no=1))
    assert "You are Pal" in companion_instruction(Ctx(name="Pal", field="everyday"))


def test_role_play_prompt_is_locked_to_the_exercise():
    p = companion_instruction(Ctx(name="Pal", field="interview", turn_no=3, focus="data analyst at a bank"))
    assert "data analyst at a bank" in p
    assert "NEVER turn it into a casual chat" in p
    assert "friendly American in their late twenties" not in p       # the casual persona must not leak in


def test_interview_and_negotiation_stages_advance_with_the_conversation():
    for key, expected in {"interview": ["OPENING", "BACKGROUND", "SKILLS", "BEHAVIORAL", "SITUATIONAL AND MOTIVATION", "WRAP UP"],
                          "negotiation": ["OPENING", "OPENING POSITIONS", "BARGAINING", "CLOSING", "WRAP UP"]}.items():
        field = FIELD_MAP[key]
        names = [stage_for(field, n).split(".")[0] for n in range(0, 20)]
        seen = list(dict.fromkeys(names))
        assert seen == expected, (key, seen)


def test_casual_fields_have_no_stage_block():
    assert "CURRENT STAGE" not in companion_instruction(Ctx(name="Pal", field="travel"))


def test_assistant_opens_role_play_sessions(client, auth):
    r = client.post("/start", headers=auth, json={"session_id": "i1", "field": "interview", "focus": "  nurse   at a hospital "})
    assert r.status_code == 200 and r.json()["reply"] == ASSISTANT_LINE
    kind, prompt, cue = FAKE.calls[-1]
    assert cue == "[START]" and "OPENING" in prompt and "nurse at a hospital" in prompt
    conv = server_conv("i1")
    assert [t["role"] for t in conv.turns] == ["model"]               # the cue is not one of the learner's turns


def test_start_is_idempotent_and_rejects_casual_fields(client, auth):
    first = client.post("/start", headers=auth, json={"session_id": "i2", "field": "negotiation"}).json()
    again = client.post("/start", headers=auth, json={"session_id": "i2", "field": "negotiation"}).json()
    assert first == again
    assert client.post("/start", headers=auth, json={"session_id": "e1", "field": "everyday"}).status_code == 400


def test_failed_start_can_be_retried_with_the_same_session_id(client, auth):
    FAKE.fail_next = True
    assert client.post("/start", headers=auth, json={"session_id": "r1", "field": "interview"}).status_code == 502
    assert client.post("/start", headers=auth, json={"session_id": "r1", "field": "interview"}).status_code == 200


def test_later_turns_move_the_interview_stage_forward(client, auth):
    client.post("/start", headers=auth, json={"session_id": "i3", "field": "interview"})
    talk(client, auth, "i3", field="interview", turns=7)
    prompts = [c[1] for c in FAKE.calls if c[0] == "companion"]
    assert "CURRENT STAGE (follow this now): OPENING" in prompts[0]
    assert "CURRENT STAGE (follow this now): BACKGROUND" in prompts[1]
    assert "CURRENT STAGE (follow this now): BEHAVIORAL" in prompts[-1]


def server_conv(sid):
    import server
    return server.CONVOS[sid]