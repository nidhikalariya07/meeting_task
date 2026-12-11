import difflib
from datetime import datetime

from dateparser.search import search_dates
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text):
    for mark in ["?", "!"]:
        text = text.replace(mark, ".")
    return [p.strip() for p in text.split(".") if p.strip()]


def similarity_pick(query, candidates):
    if not candidates:
        return -1, 0.0
    vec = TfidfVectorizer().fit(candidates + [query])
    scores = cosine_similarity(vec.transform([query]), vec.transform(candidates))[0]
    return int(scores.argmax()), float(scores.max())


def find_named_member(text, team):
    if not team:
        return None
    names = [m["name"].lower() for m in team]
    for word in text.split():
        clean = word.strip(",.-'\"").lower()
        if clean in names:
            return team[names.index(clean)]
        match = difflib.get_close_matches(clean, names, n=1, cutoff=0.8)
        if match:
            return team[names.index(match[0])]
    return None


def pick_assignee(text, team, models):
    member = find_named_member(text, team)
    if member:
        return member, "named in the meeting"

    if not team:
        return {"name": "Unassigned", "role": "Team member"}, "no team provided"

    probs = models["assignee"].predict_proba([text])[0]
    best = models["assignee"].classes_[probs.argmax()]
    by_name = {m["name"]: m for m in team}
    if probs.max() >= 0.5 and best in by_name:
        return by_name[best], "learned from similar tasks"

    profiles = [m["role"] + " " + m["skills"] for m in team]
    i, _ = similarity_pick(text, profiles)
    if i >= 0:
        return team[i], "best skill match"

    return team[0], "default fallback"


def extract_deadline(text, meeting_time=None):
    reference_time = meeting_time or datetime.now()

    matches = search_dates(
        text,
        languages=["en"],
        settings={
            "RELATIVE_BASE": reference_time,
            "PREFER_DATES_FROM": "future",
        },
    )

    if not matches:
        return "Unspecified"

    return max(m[1] for m in matches).date().isoformat()


def extract_tasks(transcript, team, models, meeting_time=None):
    sentences = split_sentences(transcript)
    if not sentences:
        return []

    types = models["sentence_type"].predict(sentences)

    blocks = []
    early_notes = []

    for s, t in zip(sentences, types):
        if t == "task":
            start_lines = early_notes + [s]
            early_notes = []
            blocks.append({"sentences": start_lines, "dep_sentences": []})
        elif t == "detail":
            if blocks:
                blocks[-1]["sentences"].append(s)
            else:
                early_notes.append(s)
        elif t == "dependency":
            if blocks:
                blocks[-1]["dep_sentences"].append(s)
            else:
                early_notes.append(s)

    texts = [" ".join(b["sentences"]) for b in blocks]
    tasks = []
    for i, b in enumerate(blocks):
        text = texts[i]
        member, how = pick_assignee(text, team, models)
        deadline = extract_deadline(text, meeting_time)
        priority = models["priority"].predict([text])[0]

        depends = []
        for dep in b["dep_sentences"]:
            others = [j for j in range(len(texts)) if j != i]
            if others:
                k, score = similarity_pick(dep, [texts[j] for j in others])
                if k >= 0 and score >= 0.15:
                    depends.append(others[k] + 1)

        tasks.append({
            "id": i + 1,
            "task": b["sentences"][0],
            "assigned_to": member["name"],
            "deadline": deadline,
            "priority": "Medium" if priority == "Unspecified" else priority,
            "dependencies": [f"Task #{d}" for d in depends],
            "reason": f"{member['role']} ({how})",
            "notes": b["sentences"][1:] + b["dep_sentences"],
        })

    return tasks