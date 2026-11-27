import hashlib
import json
from pathlib import Path
from .config import DATA
from .schemas import Passage


class Corpus:
    def __init__(self, data: Path = DATA):
        self.manifest = json.loads((data / "manifests/corpus.json").read_text(encoding="utf-8"))
        self.sources = json.loads((data / "manifests/sources.json").read_text(encoding="utf-8"))
        raw = (data / "corpus.jsonl").read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != self.manifest["sha256"]:
            raise ValueError("Corpus hash differs from versioned manifest")
        self.passages = [Passage.model_validate_json(line) for line in raw.splitlines() if line.strip()]
        self.by_id = {p.passage_id: p for p in self.passages}
        if len(self.by_id) != len(self.passages):
            raise ValueError("Duplicate passage identifiers")
        if len(self.passages) != self.manifest["record_count"]:
            raise ValueError("Manifest record count mismatch")
        for p in self.passages:
            source = self.sources.get(p.source_id)
            if not source or p.licence_id != source["licence_id"]:
                raise ValueError("Missing source or inconsistent licence")
            for key in ("licence_url", "attribution", "source_url", "redistribution"):
                if not source.get(key):
                    raise ValueError(f"Missing source field: {key}")
            if p.provenance.source_record_id not in p.passage_id:
                raise ValueError("Identifier does not preserve source record identifier")
            for translation in p.translations:
                if translation.licence_id not in source.get("translation_licences", []):
                    raise ValueError("Translation licence not declared")
        self.version = self.manifest["version"]

    def searchable(self, p: Passage) -> str:
        return " ".join([p.sanskrit_text, p.transliteration or "", p.text_title, p.verse_ref,
                         *p.lemmas, *(t.text for t in p.translations)])
