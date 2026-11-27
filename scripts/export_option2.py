"""Export measured run and source notices for the submission, without weights."""
import shutil
from app.config import ROOT
from app.artifacts import export_json

if __name__ == "__main__":
    output = ROOT / "research/option2"
    output.mkdir(parents=True, exist_ok=True)
    export_json(ROOT / "storage/option2-run/results.json", output / "results.json")
    shutil.copyfile(ROOT / "storage/option2-run/report.md", output / "report.md")
    for name in ("licence-card.md", "LICENSE-2.0.txt"):
        shutil.copyfile(ROOT / "data/raw/itihasa" / name, output / name)
    print(f"Exported measured run and licence evidence to {output}")
