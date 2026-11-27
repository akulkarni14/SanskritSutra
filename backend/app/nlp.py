"""Conservative search normalization; canonical text is never overwritten."""
import unicodedata
import re
from indic_transliteration import sanscript

VERSION = "nfc-iast-whitespace-v1"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if any("\u0900" <= c <= "\u097f" for c in text):
        text = sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", normalize(text), flags=re.UNICODE)


def devanagari(text: str) -> str:
    return sanscript.transliterate(unicodedata.normalize("NFC", text), sanscript.IAST, sanscript.DEVANAGARI)
