import hashlib
import json
from datetime import date
from .config import DATA


def daily_id(ids, day: date):
    if not ids:
        return None
    return ids[int(hashlib.sha256(day.isoformat().encode()).hexdigest(), 16) % len(ids)]


class Learn:
    def __init__(self, corpus):
        self.corpus = corpus
        self.daily = json.loads((DATA / "learn/daily.json").read_text(encoding="utf-8"))
        self.challenges = {c["challenge_id"]: c for c in json.loads((DATA / "learn/challenges.json").read_text(encoding="utf-8"))}
        if not set(self.daily).issubset(corpus.by_id):
            raise ValueError("Invalid daily passage reference")
        for c in self.challenges.values():
            passage = corpus.by_id[c["passage_id"]]
            options = {o["id"]: o["label"] for o in c["options"]}
            if len(options) != len(c["options"]) or any(not k or not v.strip() for k, v in options.items()):
                raise ValueError("Malformed challenge options")
            if options.get(c["correct_option_id"]) != passage.verse_ref:
                raise ValueError("Challenge answer does not match canonical source reference")

    def public(self, cid):
        c = self.challenges[cid]
        p = self.corpus.by_id[c["passage_id"]]
        return {"challenge_id": cid, "prompt": c["prompt"], "options": c["options"],
                "sanskrit_text": p.sanskrit_text, "devanagari": p.devanagari}
