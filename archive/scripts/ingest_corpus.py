"""Fetch a bounded, revision-pinned DCS selection. Never scrape recursively."""
import hashlib
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from app.nlp import devanagari
from app.schemas import Passage
from app.config import ROOT

REVISION = "8aeed5a1343d0e48b64eb32af8c00e8c6eb29359"
BASE = f"https://raw.githubusercontent.com/OliverHellwig/sanskrit/{REVISION}/"
FILES = [f"dcs/data/conllu/files/Yogasūtra/Yogasūtra-{i:04d}-YS, {i+1}-{263+i}.conllu" for i in range(4)]


def fetch(path):
    url = BASE + urllib.parse.quote(path, safe="/")
    request = urllib.request.Request(url, headers={"User-Agent": "Crosslingual/0.1 research ingestion"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(), url


def parse(raw: str, url: str, digest: str, date: str):
    title = re.search(r"^## text: (.+)$", raw, re.M).group(1)
    chapter = re.search(r"^## chapter: (.+)$", raw, re.M).group(1)
    text_id = re.search(r"^## text_id: (.+)$", raw, re.M).group(1)
    for block in re.split(r"\n\s*\n", raw.strip()):
        meta = dict(re.findall(r"^# (\w+) = (.*)$", block, re.M))
        if not meta:
            continue
        for field in ("text", "sent_id", "sent_counter", "sent_subcounter"):
            if not meta.get(field):
                raise ValueError(f"Missing source field {field}")
        lemmas = [line.split("\t")[2] for line in block.splitlines()
                  if re.match(r"^\d+\t", line) and line.split("\t")[2] != "_"]
        yield Passage(
            passage_id=f"dcs-{meta['sent_id']}", text_id=f"dcs-{text_id}", text_title=title,
            verse_ref=f"{chapter}.{meta['sent_counter']}.{meta['sent_subcounter']}",
            sanskrit_text=meta["text"], transliteration=meta["text"], devanagari=devanagari(meta["text"]),
            script="IAST", source_id="dcs", licence_id="CC-BY-4.0", lemmas=lemmas,
            provenance={"source_url": url, "source_record_id": meta["sent_id"], "retrieved_at": date,
                        "source_sha256": digest, "processing": ["Verbatim CoNLL-U # text field",
                        "Reference retains chapter, sent_counter, sent_subcounter; no verse renumbering",
                        "Devanagari generated with indic-transliteration; source IAST preserved",
                        "Lemma column copied as separate source annotation; no new morphological parsing"]})


def main():
    target = ROOT / "data"
    if (target / "corpus.jsonl").exists():
        raise SystemExit("Canonical corpus already exists. Create a new version explicitly; ingestion will not overwrite it.")
    (target / "raw").mkdir(parents=True, exist_ok=True)
    (target / "manifests").mkdir(parents=True, exist_ok=True)
    date = datetime.now(timezone.utc).isoformat()
    licence, licence_url = fetch("dcs/data/readme.md")
    if "CC BY 4.0" not in licence.decode("utf-8"):
        raise ValueError("Expected upstream licence declaration is missing")
    (target / "manifests/dcs-licence-evidence.md").write_bytes(licence)
    records, files = [], []
    for index, path in enumerate(FILES):
        raw, url = fetch(path)
        sha = hashlib.sha256(raw).hexdigest()
        (target / f"raw/yoga-{index+1}.conllu").write_bytes(raw)
        passages = list(parse(raw.decode("utf-8"), url, sha, date))
        records.extend(passages)
        files.append({"url": url, "sha256": sha, "record_count": len(passages)})
    if len({p.passage_id for p in records}) != len(records):
        raise ValueError("Duplicate source identifiers")
    content = "".join(p.model_dump_json() + "\n" for p in records).encode("utf-8")
    (target / "corpus.jsonl").write_bytes(content)
    manifest = {"version": "dcs-yoga-1.0", "record_count": len(records), "sha256": hashlib.sha256(content).hexdigest(),
                "upstream_revision": REVISION, "files": files, "completeness": "Only four selected DCS Yogasutra chapter files; no claim of critical edition completeness"}
    (target / "manifests/corpus.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sources = {"dcs": {"name": "Digital Corpus of Sanskrit", "source_url": "https://github.com/OliverHellwig/sanskrit/tree/" + REVISION + "/dcs/data",
              "licence_id": "CC-BY-4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
              "licence_evidence_url": licence_url, "attribution": "Oliver Hellwig: Digital Corpus of Sanskrit (DCS), 2010–2024.",
              "redistribution": "Allowed under CC BY 4.0 with attribution, licence link, and indication of changes.",
              "retrieved_at": date, "edition": "DCS CoNLL-U export; underlying print edition not asserted",
              "translation_licences": [], "limitations": "No English translations in this selection. Generated Devanagari is a display derivative, not a separate verified edition."}}
    (target / "manifests/sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")
    (target / "manifests/ingestion-report.json").write_text(json.dumps({"date": date, "accepted": len(records), "rejected": 0, "files": files}, indent=2), encoding="utf-8")
    print(f"Ingested {len(records)} source records; {manifest['sha256']}")


if __name__ == "__main__":
    main()
