"""Portable exports without changing measured values or local run originals."""
import json
from .config import ROOT


def export_json(source, destination):
    prefix = str(ROOT)

    def portable(value):
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, str) and value.startswith(prefix + "/"):
            return value[len(prefix) + 1:]
        if isinstance(value, str) and value.startswith(prefix + chr(92)):
            return value[len(prefix) + 1:].replace(chr(92), "/")
        return value

    data = portable(json.loads(source.read_text(encoding="utf-8")))
    data["export_note"] = "Local workspace paths are project-relative; measured values are unchanged."
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
