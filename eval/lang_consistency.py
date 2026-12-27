"""Language-consistency: Urdu prompt -> Urdu reply, English -> English, translation -> target language."""
import json, sys

import regex

AR, L = regex.compile(r"\p{Script=Arabic}"), regex.compile(r"\p{L}")


def is_ur(t):
    n = len(L.findall(t))
    return n > 0 and len(AR.findall(t)) / n > 0.5


def expected_urdu(ex):
    return ex["id"].startswith("tr_en2ur") if ex["task"] == "translation" else ex["lang"] == "ur"


def rate(rows):
    ok = sum(is_ur(r["response"]) == expected_urdu(r) for r in rows)
    return ok / len(rows)


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    print(f"{rate(rows):.1%}")
