import base64

import pyphen
import textstat
from wordfreq import zipf_frequency

dic = pyphen.Pyphen(lang="en")


def is_difficult(word: str) -> bool:
    """Detects words that might need simplification."""
    freq = zipf_frequency(word, "en")

    if freq == 0:
        return True
    if freq < 3.5:
        return True
    if freq < 4.5 and len(word) > 8:
        return True
    if freq < 4.0 and textstat.syllable_count(word) >= 3:
        return True

    return False


def get_syllable_breakdown(word: str) -> str:
    """Return syllable-separated word."""
    return dic.inserted(word)


def get_base64_font(font_file: str) -> str:
    """Read a font file and return its base64-encoded contents."""
    with open(font_file, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()
