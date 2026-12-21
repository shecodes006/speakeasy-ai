"""
Turns saved sessions into daily tracks, per-field scores, weaknesses, strengths and improvement.
Pure functions: no database, no AI, easy to test.
A field only appears here if the learner has practiced it, so there are no "weaknesses" for fields never tried.
"""
from collections import Counter, defaultdict

MIN_WORDS_FOR_SCORE = 40


def compute_score(words, mistakes_per_100_words):
    """Accuracy score 0-100 from mistakes per 100 spoken words. None if too little speech to judge."""
    if words < MIN_WORDS_FOR_SCORE:
        return None
    return max(0, round(100 - 5 * mistakes_per_100_words))


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values)) if values else None


def _rates(rows):
    """mistakes per 100 words for each category, over a set of sessions"""
    words = sum(r["report"]["stats"]["words"] for r in rows)
    counts = Counter()
    for r in rows:
        for c in r["report"]["by_category"]:
            counts[c["category"]] += c["count"]
    rates = {cat: 100 * n / words for cat, n in counts.items()} if words else {}
    return rates, counts, words


def _examples(rows, category, limit=2):
    seen, out = set(), []
    for r in reversed(rows):                      # newest first
        for t in r["report"]["top_mistakes"]:
            if t["category"] != category:
                continue
            for ex in t["examples"]:
                if ex["original"].lower() not in seen:
                    seen.add(ex["original"].lower())
                    out.append(ex)
    return out[:limit]


def _weaknesses(rows, top=3):
    rates, counts, _ = _rates(rows)
    ranked = sorted(counts, key=lambda c: (-rates[c], c))[:top]
    return [{"category": c, "count": counts[c], "per_100_words": round(rates[c], 1),
             "examples": _examples(rows, c)} for c in ranked]


def improvement(rows):
    scored = [r for r in rows if r["score"] is not None]
    if len(scored) < 2:
        return None
    k = max(1, min(3, len(scored) // 2))
    first, recent = scored[:k], scored[-k:]
    out = {"sessions_compared": k, "first_avg": _avg([r["score"] for r in first]),
           "recent_avg": _avg([r["score"] for r in recent])}
    out["delta"] = out["recent_avg"] - out["first_avg"]
    r1, _, _ = _rates(first)
    r2, _, _ = _rates(recent)
    better, worse = [], []
    for cat in set(r1) | set(r2):
        before, after = r1.get(cat, 0.0), r2.get(cat, 0.0)
        if before >= 1.0 and after <= before * 0.7:
            better.append({"category": cat, "before": round(before, 1), "after": round(after, 1)})
        elif after >= 1.0 and after >= before * 1.3:
            worse.append({"category": cat, "before": round(before, 1), "after": round(after, 1)})
    out["improved"] = sorted(better, key=lambda x: x["after"] - x["before"])
    out["needs_attention"] = sorted(worse, key=lambda x: x["before"] - x["after"])
    return out


def daily(rows, labels):
    days = defaultdict(list)
    for r in rows:
        days[r["day"]].append(r)
    out = []
    for day in sorted(days):
        rs = days[day]
        out.append({
            "day": day,
            "avg_score": _avg([r["score"] for r in rs]),
            "minutes": sum(r["minutes"] or 0 for r in rs),
            "words": sum(r["report"]["stats"]["words"] for r in rs),
            "mistakes": sum(r["report"]["stats"]["mistakes_total"] for r in rs),
            "sessions": [{"id": r["id"], "field": r["field"], "field_label": labels.get(r["field"], r["field"]),
                          "score": r["score"], "minutes": r["minutes"],
                          "mistakes": r["report"]["stats"]["mistakes_total"]} for r in rs],
        })
    return out


def by_field(rows, labels):
    groups = defaultdict(list)
    for r in rows:
        groups[r["field"]].append(r)
    out = []
    for field, rs in groups.items():                 # only fields that have sessions
        scored = [r["score"] for r in rs if r["score"] is not None]
        out.append({
            "field": field, "label": labels.get(field, field), "sessions": len(rs),
            "minutes": sum(r["minutes"] or 0 for r in rs),
            "avg_score": _avg(scored), "latest_score": scored[-1] if scored else None,
            "change": scored[-1] - scored[0] if len(scored) >= 2 else None,
            "weaknesses": _weaknesses(rs),
        })
    return sorted(out, key=lambda f: -f["sessions"])


def strengths(rows, labels, categories):
    rates, counts, words = _rates(rows)
    fields = [f for f in by_field(rows, labels) if f["avg_score"] is not None]
    best = max(fields, key=lambda f: f["avg_score"]) if len(fields) >= 2 else None
    clean = [c for c in categories if c != "other" and counts.get(c, 0) == 0] if words >= 300 else []
    phrases, seen = [], set()
    for r in reversed(rows):
        for p in r["report"].get("good_phrases", []):
            if p.lower() not in seen:
                seen.add(p.lower())
                phrases.append(p)
    return {"best_field": {"label": best["label"], "avg_score": best["avg_score"]} if best else None,
            "clean_categories": clean, "good_phrases": phrases[:5]}


def build_progress(rows, labels, categories):
    return {
        "totals": {"sessions": len(rows), "days": len({r["day"] for r in rows}),
                   "minutes": sum(r["minutes"] or 0 for r in rows),
                   "words": sum(r["report"]["stats"]["words"] for r in rows)},
        "daily": daily(rows, labels),
        "improvement": improvement(rows),
        "fields": by_field(rows, labels),
        "overall_weaknesses": _weaknesses(rows),
        "strengths": strengths(rows, labels, categories),
    }