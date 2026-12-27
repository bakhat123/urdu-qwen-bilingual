"""Polite, resumable Urdu news scraper (runs on a PC, CPU only).

Source: Voice of America Urdu (https://www.urduvoa.com). VOA content is produced by
the US Government and is in the public domain. robots.txt allows generic crawlers on
article pages (/a/...). We read article URLs from the site's own sitemaps, check every
URL against robots.txt, wait DELAY seconds between requests and log every request
(timestamp, HTTP status, URL) to a TSV file as evidence of collection.

Usage:
    python scrape_urdu.py --out data/scraped_voa_urdu.jsonl --target_mb 70
Re-running continues where it stopped (already-saved URLs are skipped).
"""
import argparse, gzip, json, os, re, time, urllib.robotparser
from urllib.parse import urlparse

import requests, trafilatura

UA = "UrduCorpusStudentProject/1.0 (academic, non-commercial research crawler)"
SITE = "https://www.urduvoa.com"
DELAY = 1.5
LOC = re.compile(r"<loc>([^<]+)</loc>")

sess = requests.Session()
sess.headers["User-Agent"] = UA
rp = urllib.robotparser.RobotFileParser(SITE + "/robots.txt")
rp.read()


def get(url, tries=6):
    """GET with polite delay; on network errors back off (30 s, 60 s, ...) instead of skipping ahead."""
    for i in range(tries):
        try:
            r = sess.get(url, timeout=30)
            time.sleep(DELAY)
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(30 * (i + 1))


def sitemap_urls():
    """Yield article URLs from the sitemap index (newest sitemaps first)."""
    index = get(SITE + "/sitemap.xml").text
    for sm in LOC.findall(index):
        if "videos" in sm or "sections" in sm or "Hreflang" in sm:
            continue
        raw = get(sm).content
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        for u in LOC.findall(raw.decode("utf-8", "ignore")):
            if "/a/" in u:
                yield u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/scraped_voa_urdu.jsonl")
    ap.add_argument("--target_mb", type=float, default=70)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    done, size = set(), 0
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            ex = json.loads(line); done.add(ex["url"]); size += len(ex["text"].encode())
    log_path = a.out.replace(".jsonl", "_log.tsv")
    print(f"resuming with {len(done)} docs, {size/1e6:.1f} MB")

    with open(a.out, "a", encoding="utf-8") as out, open(log_path, "a", encoding="utf-8") as log:
        for url in sitemap_urls():
            if size >= a.target_mb * 1e6:
                break
            if url in done:
                continue
            if not rp.can_fetch(UA, url):
                log.write(f"{time.strftime('%F %T')}\tROBOTS_DISALLOW\t{url}\n"); continue
            done.add(url)
            try:
                r = get(url)
                log.write(f"{time.strftime('%F %T')}\t{r.status_code}\t{url}\n")
                if r.status_code != 200:
                    continue
                text = trafilatura.extract(r.text, include_comments=False, include_tables=False)
                if text and len(text) > 300:
                    out.write(json.dumps({"source": "urduvoa.com", "url": url, "text": text},
                                         ensure_ascii=False) + "\n")
                    size += len(text.encode())
                    if len(done) % 200 == 0:
                        out.flush(); log.flush()
                        print(f"{len(done)} urls  {size/1e6:.1f} MB", flush=True)
            except Exception as e:  # network errors: log and continue
                log.write(f"{time.strftime('%F %T')}\tERR\t{url}\t{e}\n")
    print(f"finished: {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
