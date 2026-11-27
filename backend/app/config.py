import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"

def setting(name, default=None):
    """Read the assignment's backend-only configuration."""
    return os.getenv('CROSSLINGUAL_'+name, default)

def required_setting(name):
    value=setting(name)
    if not value:raise ValueError('Missing configuration: CROSSLINGUAL_'+name)
    return value

STORAGE = ROOT / setting("STORAGE", "storage")
ASSIGNMENT_RUN = ROOT / setting("ASSIGNMENT_RUN", str(STORAGE / "option2-encoder-v2"))
MODEL = setting("MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
REVISION = setting("MODEL_REVISION", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42")
VERSION = "0.1.0"
