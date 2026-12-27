"""Urdu text normalization.

Decisions (documented in the report / data card):
  * Unicode NFC (not NFKC: NFKC would rewrite Arabic presentation forms and ligatures
    in ways that change spelling).
  * Arabic code points that look like Urdu letters are mapped to the Urdu ones
    (yeh, kaf, heh). Do-chashmi heh (U+06BE) is kept separate - it is a different letter.
  * Arabic-Indic and Extended Arabic-Indic digits -> ASCII 0-9 (one digit convention).
  * Tatweel, zero-width space/joiner, bidi control marks, BOM and soft hyphen are removed.
  * ZWNJ (U+200C) is KEPT because Urdu uses it on purpose to stop letters joining;
    runs of ZWNJ are collapsed to one.
  * HTML tags and URLs are removed; all exotic spaces become a normal space.
"""
import re
import unicodedata

CHAR_MAP = {
    "\u064A": "\u06CC",  # Arabic yeh  ي -> Urdu yeh  ی
    "\u0649": "\u06CC",  # alef maksura ى -> Urdu yeh ی
    "\u0643": "\u06A9",  # Arabic kaf  ك -> Urdu kaf  ک
    "\u0647": "\u06C1",  # Arabic heh  ه -> gol heh   ہ
    "\u06D5": "\u06C1",  # ae          ە -> gol heh   ہ
}
for i in range(10):  # digit convention: ASCII 0-9
    CHAR_MAP[chr(0x0660 + i)] = str(i)
    CHAR_MAP[chr(0x06F0 + i)] = str(i)
TRANS = str.maketrans(CHAR_MAP)

REMOVE_RE = re.compile("[\u0640\u200B\u200D\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF\u00AD]")
ZWNJ_RUN = re.compile("\u200C{2,}")
HTML_TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"https?://\S+|www\.\S+")
NBSP = re.compile("[\u00A0\u2000-\u200A\u202F\u205F\u3000]")
SPACES = re.compile(r"[ \t]+")
NEWLINES = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(TRANS)
    text = REMOVE_RE.sub("", text)
    text = ZWNJ_RUN.sub("\u200C", text)
    text = NBSP.sub(" ", text)
    # drop remaining control/format/unassigned chars, but keep newline and ZWNJ
    text = "".join(ch for ch in text if ch in "\n\u200C" or unicodedata.category(ch)[0] != "C")
    text = SPACES.sub(" ", text)
    text = "\n".join(l.strip() for l in text.split("\n"))
    return NEWLINES.sub("\n\n", text).strip()


if __name__ == "__main__":
    s = "<p>یہ ايک كتاب ہے\u0640\u0640 ۱۲۳ https://x.com</p>\u200C\u200Cاور"
    print(repr(normalize(s)))
