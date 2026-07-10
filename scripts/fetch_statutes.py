"""Fetch the current consolidated GST statutes and split them per-Act into data/raw.

Source: ICAI's "GST Act(s) and Rule(s) — Bare Law" compilation, amended up to the
Finance Act 2025 (11-04-2025 snapshot — includes section 74A, which every CBIC
"updated" compilation still lacks; CBIC stopped refreshing theirs in 2020).

Why split: the compilation is ONE 439-page PDF holding four Acts + two Rule sets.
The chunker's breadcrumbs (Title > Chapter > Section) and the graph's provision keys
are NOT namespaced by Act, so ingesting it whole would collapse CGST §12 (time of
supply) and IGST §12 (place of supply) into the same "Section 12" — the exact
collision behind the IGST 12/13 hallucinations. One file per Act keeps them apart.

Page ranges are pinned to the 11-04-2025 snapshot URL (verified 2026-07-10); if ICAI
publishes a newer snapshot, re-derive them (grep pages for 'No. NN of 2017' titles).

Usage:  python scripts/fetch_statutes.py [dest_dir]     (needs: pip install pypdf)
NOTE: Rule 14A (Nov 2025) postdates this snapshot — it arrives via Notification
18/2025-Central Tax in the notifications corpus, not here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests
from pypdf import PdfReader, PdfWriter

URL = "https://d23z1tp9il9etb.cloudfront.net/download/pdf25/GST-Acts-and-Rules-Bare-Law-11-04-2025.pdf"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/statutes")

# (filename, first_page, last_page) — 1-based, inclusive; verified boundaries
PARTS = [
    ("CGST_Act_2017_amended_2025-04.pdf", 20, 181),
    ("CGST_Rules_2017_amended_2025-04.pdf", 182, 356),
    ("IGST_Act_2017_amended_2025-04.pdf", 358, 385),
    ("IGST_Rules_2017.pdf", 386, 396),
    ("UTGST_Act_2017_amended_2025-04.pdf", 398, 416),
    ("GST_Compensation_Cess_Act_2017_amended_2025-04.pdf", 418, 438),
]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    src = DEST / "_icai_bare_law_2025-04.pdf"
    if not (src.exists() and src.stat().st_size > 1_000_000):
        print(f"downloading {URL} ...")
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        src.write_bytes(r.content)
    reader = PdfReader(src)
    for name, first, last in PARTS:
        writer = PdfWriter()
        for p in range(first - 1, last):
            writer.add_page(reader.pages[p])
        with open(DEST / name, "wb") as f:
            writer.write(f)
        print(f"  {name}: pages {first}-{last} ({last - first + 1}p)")
    src.unlink()  # the combined file must NOT be ingested (Section-N collisions)
    print(f"done -> {DEST}")


if __name__ == "__main__":
    main()
