"""Fetch the complete CGST circulars archive from gstcouncil.gov.in into data/raw.

Why circulars: they are the clarification layer between the bare Act/Rules and practice
(e.g. Circular 170/02/2022 = how to disclose ineligible ITC in GSTR-3B — asked by testers,
unanswerable from statute text alone). CBIC's own sites are JS-rendered SPAs; the GST
Council mirror serves the same PDFs as plain hrefs, paginated ?page=0..N.

Usage:  python scripts/fetch_gst_circulars.py [dest_dir]
Idempotent: already-downloaded files are skipped, so re-running only picks up new ones.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests

BASE = "https://gstcouncil.gov.in"
LIST_URL = BASE + "/cgst-circulars"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/GSTCouncil/cgst_circulars")

# circular PDFs are named circular-no-*, cir-*, circular_* — nav strays (constitution
# amendment, discussion papers) never match this
_CIRC_HREF = re.compile(r'href="(/sites/default/files/[^"]*(?:circular|cir[-_])[^"]*\.pdf)"', re.I)
# each circular ships an English + a Hindi copy ("...-hindi.pdf", sometimes "...-h.pdf");
# the corpus is English-only — the embedder/chunker would just index Devanagari mojibake
_HINDI = re.compile(r"hindi|[-_]h\.pdf$", re.I)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "gst-rag-corpus-fetch/1.0"
    seen: set[str] = set()
    new = skipped = failed = 0
    page = 0
    while True:
        r = session.get(LIST_URL, params={"page": page}, timeout=30)
        if r.status_code != 200:
            break
        links = [h for h in _CIRC_HREF.findall(r.text)
                 if h not in seen and not _HINDI.search(h)]
        if not links and page > 0:          # ran past the last page
            break
        seen.update(links)
        for href in links:
            name = unquote(Path(href).name).replace(" ", "_")
            out = DEST / name
            if out.exists() and out.stat().st_size > 0:
                skipped += 1
                continue
            try:
                pdf = session.get(urljoin(BASE, href), timeout=60)
                pdf.raise_for_status()
                out.write_bytes(pdf.content)
                new += 1
                print(f"  + {name} ({len(pdf.content) // 1024} KB)")
            except Exception as e:          # keep going; report at the end
                failed += 1
                print(f"  ! {name}: {e}")
            time.sleep(0.3)                 # be polite to a government server
        print(f"page {page}: {len(links)} circular links")
        page += 1
    print(f"\ndone: {new} new, {skipped} already present, {failed} failed -> {DEST}")


if __name__ == "__main__":
    main()
