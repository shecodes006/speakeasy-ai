"""Pure-function tests for scores, daily tracks, improvement and per-field weaknesses (no model, no server)."""
from speakeasy import progress
from speakeasy.agent import CATEGORIES

LABELS = {"interview": "Job interview", "everyday": "Everyday life", "negotiation": "Negotiation"}


def row(day, field, words, rate, cats, minutes=8):
    score = progress.compute_score(words, rate)
    return {"id": f"{day}-{field}-{words}", "day": day, "field": field, "score": score, "minutes": minutes,
            "report": {
                "stats": {"words": words, "mistakes_total": round(words * rate / 100), "mistakes_per_100_words": rate},
                "by_category": [{"category": k, "count": v} for k, v in cats.items()],
                "top_mistakes": [{"category": k, "count": v, "examples": [
                    {"original": f"bad {k}", "correction": f"good {k}", "explanation": "e"}]} for k, v in cats.items()],
                "good_phrases": ["on the other hand"]}}


def test_score_needs_enough_speech_and_is_bounded():
    assert progress.compute_score(39, 0) is None
    assert progress.compute_score(40, 0) == 100
    assert progress.compute_score(100, 4) == 80
    assert progress.compute_score(100, 50) == 0


def test_improvement_needs_two_scored_sessions():
    assert progress.improvement([]) is None
    assert progress.improvement([row("2026-12-01", "everyday", 300, 5, {"article": 15})]) is None
    short = row("2026-12-02", "everyday", 20, 0, {})          # too short to score
    assert short["score"] is None
    assert progress.improvement([row("2026-12-01", "everyday", 300, 5, {"article": 15}), short]) is None


def test_improvement_reports_score_change_and_categories():
    rows = [row("2026-12-01", "interview", 300, 10, {"article": 30}),
            row("2026-12-05", "interview", 300, 2, {"article": 3, "tense": 3})]
    im = progress.improvement(rows)
    assert (im["first_avg"], im["recent_avg"], im["delta"]) == (50, 90, 40)
    assert [c["category"] for c in im["improved"]] == ["article"]
    # a new error type that now appears at 1+ per 100 words is flagged for attention
    assert [c["category"] for c in im["needs_attention"]] == ["tense"]


def test_fields_never_practiced_do_not_appear():
    rows = [row("2026-12-01", "interview", 300, 6, {"article": 18}), row("2026-12-02", "everyday", 300, 3, {"tense": 9})]
    labels = [f["label"] for f in progress.by_field(rows, LABELS)]
    assert sorted(labels) == ["Everyday life", "Job interview"]       # no Negotiation: never practiced


def test_field_weaknesses_are_per_field():
    rows = [row("2026-12-01", "interview", 300, 6, {"article": 18}), row("2026-12-02", "everyday", 300, 3, {"tense": 9})]
    fields = {f["field"]: f for f in progress.by_field(rows, LABELS)}
    assert [w["category"] for w in fields["interview"]["weaknesses"]] == ["article"]
    assert [w["category"] for w in fields["everyday"]["weaknesses"]] == ["tense"]


def test_daily_groups_by_day_and_ignores_unscored_sessions_in_the_average():
    rows = [row("2026-12-01", "everyday", 300, 4, {"article": 12}),
            row("2026-12-01", "interview", 20, 0, {}),            # unscored
            row("2026-12-02", "everyday", 300, 2, {"article": 6})]
    days = progress.daily(rows, LABELS)
    assert [d["day"] for d in days] == ["2026-12-01", "2026-12-02"]
    assert days[0]["avg_score"] == 80 and len(days[0]["sessions"]) == 2
    assert days[1]["avg_score"] == 90


def test_strengths_only_claim_clean_categories_with_enough_words():
    few = [row("2026-12-01", "everyday", 100, 4, {"article": 4})]
    assert progress.strengths(few, LABELS, CATEGORIES)["clean_categories"] == []
    many = [row("2026-12-01", "everyday", 400, 1, {"article": 4})]
    clean = progress.strengths(many, LABELS, CATEGORIES)["clean_categories"]
    assert "article" not in clean and "tense" in clean