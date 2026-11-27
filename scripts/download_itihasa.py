"""Download original, pinned aligned files; keep bytes and licensing evidence."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
REVISION = "37df077a80c83dbba1598afbdb079674b9bf6daa"
BASE = f"https://raw.githubusercontent.com/rahular/itihasa/{REVISION}"
BLOBS = {"train.en": "4479aeac72b58afd22e67772ce7ee62831efbf36", "train.sn": "37eb31afb14ab377b0fca37805612b31f3de1f72",
         "dev.en": "732a5b38807816e82001af53df3a3400a668366b", "dev.sn": "ab0b364f1669bf5b6a0cb8d2c6157ba46db02da8",
         "test.en": "c077c4463f811fd7ff1af82c33da0d429c8efd17", "test.sn": "352ac10707b56bb758e7a40475cb62eefe10cb69",
         "README.md": "349f75cb45c0ce45e7f74b975b31d30ca6acd671"}


def main():
    directory = ROOT / "data/raw/itihasa"
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    sources = {f"{split}.{lang}": f"{BASE}/data/{split}.{lang}"
               for split in ("train", "dev", "test") for lang in ("en", "sn")}
    sources["README.md"] = f"{BASE}/README.md"
    sources["licence-card.md"] = "https://huggingface.co/datasets/rahular/itihasa/raw/4808dffb73a50aa9a659351c03497b33acb27ead/README.md"
    sources["LICENSE-2.0.txt"] = "https://www.apache.org/licenses/LICENSE-2.0.txt"
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for name, url in sources.items():
            path = directory / name
            if not path.exists():
                response = client.get(url)
                response.raise_for_status()
                path.write_bytes(response.content)
            raw = path.read_bytes()
            if name in BLOBS and hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != BLOBS[name]:
                raise ValueError(f"Pinned Git blob mismatch: {name}")
            files[name] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": path.stat().st_size}
            print(name, files[name]["bytes"], flush=True)
    if "apache-2.0" not in (directory / "licence-card.md").read_text(encoding="utf-8").lower():
        raise ValueError("Expected original author Apache-2.0 declaration missing")
    manifest = {"source": "Itihasa", "repository": "https://github.com/rahular/itihasa", "revision": REVISION,
                "retrieved_at": datetime.now(timezone.utc).isoformat(), "licence": "Apache-2.0",
                "licence_basis": "Original author's pinned Hugging Face dataset card; GitHub has no separate LICENSE file",
                "attribution": "Rahul Aralikatte, Miryam de Lhoneux, Anoop Kunchukuttan, Anders Soegaard (WAT 2021). English translations attributed by dataset authors to M. N. Dutt.",
                "limitations": "OCR/alignment errors possible. Source lines are dataset identifiers, not canonical verse references.", "files": files}
    (ROOT / "data/manifests/itihasa.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
