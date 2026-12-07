
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text):
    for mark in ["?", "!"]:
        text = text.replace(mark, ".")
    return [p.strip() for p in text.split(".") if p.strip()]


def similarity_pick(query, candidates):
    vec = TfidfVectorizer().fit(candidates + [query])
    scores = cosine_similarity(vec.transform([query]), vec.transform(candidates))[0]
    return int(scores.argmax()), float(scores.max())
    

def find_named_member(text, team):
    names = [m["name"].lower() for m in team]
    for word in text.split():
        match = difflib.get_close_matches(word.strip(",.-'\"").lower(), names, n=1, cutoff=0.75)
        if match:
            return team[names.index(match[0])]
    return None


def pick_assignee(text, team, models):
    member = find_named_member(text, team)
    if member:
        return member, "named in the meeting"
    probs = models["assignee"].predict_proba([text])[0]
    best = models["assignee"].classes_[probs.argmax()]
    by_name = {m["name"]: m for m in team}
    if probs.max() >= 0.5 and best in by_name:
        return by_name[best], "learned from similar tasks"
    profiles = [m["role"] + " " + m["skills"] for m in team]
    i, _ = similarity_pick(text, profiles)
    return team[i], "best skill match"


def extract_tasks(transcript, team, models):
    sentences = split_sentences(transcript)
    types = models["sentence_type"].predict(sentences)

    blocks = []
    for s, t in zip(sentences, types):
        if t == "task":
            blocks.append({"sentences": [s], "dep_sentences": []})
        elif t == "detail" and blocks:
            blocks[-1]["sentences"].append(s)
        elif t == "dependency" and blocks:
            blocks[-1]["dep_sentences"].append(s)

    texts = [" ".join(b["sentences"]) for b in blocks]
    tasks = []
    for i, b in enumerate(blocks):
        text = texts[i]
        member, how = pick_assignee(text, team, models)
        deadline = models["deadline"].predict([text])[0]
        priority = models["priority"].predict([text])[0]
        depends = []
        for dep in b["dep_sentences"]:
            others = [j for j in range(len(texts)) if j != i]
            if others:
                k, score = similarity_pick(dep, [texts[j] for j in others])
                if score > 0:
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
