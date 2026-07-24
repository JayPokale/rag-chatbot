#!/usr/bin/env python3
"""Convert the Taxmann circular HTML dump to Markdown, in place.

data/raw/circulars holds ~1.8k circular/press-release .html files (Taxmann export:
inline CSS, copy-citation UI anchors, CDN icon <img>s, everything wrapped in styled
<div>/<span>). The ingest pipeline reads .md far more cleanly than this chrome-laden
HTML, so we convert each <id>.html -> <id>.md in the SAME folder and remove the .html.

Design:
  * bs4 (html.parser — no lxml needed) strips the non-content chrome first.
  * a small recursive renderer emits Markdown: bold/italic, headings (the bold+centered
    title divs), lists, and — the part that matters for GST rate/drawback content —
    HTML tables become GitHub pipe tables (colspan expanded to blank cells).
  * SAFETY: an .html is deleted ONLY after its .md is written and verified non-empty.
    A file that converts to nothing is left alone and reported, never silently dropped.

PDFs in the folder are left untouched (the pipeline reads those directly).

Usage:
  python scripts/circulars_html_to_md.py                 # convert + delete html (default)
  python scripts/circulars_html_to_md.py --keep-html      # convert, keep the html
  python scripts/circulars_html_to_md.py --dry-run        # convert nothing, just report
  python scripts/circulars_html_to_md.py path/to/dir      # a different folder
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "circulars"

# UI chrome to drop wholesale before rendering.
_DROP_TAGS = {"style", "script", "noscript", "img", "head", "meta", "link"}
_INLINE = {"b", "strong", "i", "em", "u", "span", "font", "a", "sub", "sup", "small"}


def _strip_full_bold(s: str) -> str:
    """Drop redundant '**...**' when it wraps an ENTIRE heading (single bold run).
    Leaves multi-run headings ('**LETTER**, **DATED**') untouched."""
    s = s.strip()
    if s.startswith("**") and s.endswith("**") and s.count("**") == 2:
        return s[2:-2].strip()
    return s


def _clean_text(s: str) -> str:
    """Unescape entities, kill nbsp, collapse internal whitespace to single spaces."""
    s = html.unescape(s)
    s = s.replace("\xa0", " ").replace("​", "")
    return re.sub(r"[ \t\r\f\v]+", " ", s)


def _is_heading_div(node: Tag) -> bool:
    """A Taxmann title/section banner: a bold, centre-aligned block div."""
    if node.name not in ("div", "p"):
        return False
    style = (node.get("style") or "").lower()
    return ("bold" in style or "font-weight:bold" in style) and "center" in style


def _render_cell(node: Tag) -> str:
    """Cell content as a single line — pipes escaped, newlines flattened."""
    txt = _render(node).strip()
    txt = txt.replace("\n", " ").replace("|", "\\|")
    return re.sub(r"\s+", " ", txt).strip()


def _render_table(table: Tag) -> str:
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"], recursive=False) or tr.find_all(["td", "th"])
        row: list[str] = []
        for c in cells:
            text = _render_cell(c)
            span = c.get("colspan")
            try:
                span = max(1, int(span))
            except (TypeError, ValueError):
                span = 1
            row.append(text)
            row.extend([""] * (span - 1))  # colspan -> blank filler cells
        if row:
            rows.append(row)
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * width) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _render_children(node: Tag) -> str:
    return "".join(_render(c) for c in node.children)


def _render(node) -> str:
    if isinstance(node, NavigableString):
        return _clean_text(str(node))
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name in _DROP_TAGS:
        return ""
    if name == "br":
        return "\n"
    if name in ("hr",):
        return "\n\n---\n\n"
    if name == "table":
        t = _render_table(node)
        return f"\n\n{t}\n\n" if t else ""
    if name in ("b", "strong"):
        inner = _render_children(node).strip()
        return f"**{inner}**" if inner else ""
    if name in ("i", "em"):
        inner = _render_children(node).strip()
        return f"*{inner}*" if inner else ""
    if re.fullmatch(r"h[1-6]", name):
        inner = _clean_text(node.get_text(" ", strip=True))
        return f"\n\n{'#' * int(name[1])} {inner}\n\n" if inner else ""
    if name in ("ul", "ol"):
        items = []
        ordered = name == "ol"
        for i, li in enumerate(node.find_all("li", recursive=False), 1):
            text = re.sub(r"\s+", " ", _render(li).strip())
            if text:
                items.append(f"{i}. {text}" if ordered else f"- {text}")
        return "\n\n" + "\n".join(items) + "\n\n" if items else ""
    if name == "li":
        return _render_children(node)
    if name in _INLINE:
        return _render_children(node)  # unwrap; links/spans keep only their text
    if name in ("div", "p", "section", "article", "center", "blockquote"):
        inner = _render_children(node)
        if _is_heading_div(node):
            h = _strip_full_bold(re.sub(r"\s+", " ", inner.strip()))
            return f"\n\n## {h}\n\n" if h else ""
        return f"\n\n{inner}\n\n"
    return _render_children(node)


def html_to_md(raw: bytes) -> str:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup.find_all(list(_DROP_TAGS)):
        tag.decompose()
    # Taxmann copy-citation controls + print-only footprint blocks
    for sel in soup.select('[class*="copy-citation"], #copyCitationAction, .footprint'):
        sel.decompose()

    root = soup.body or soup
    md = _render(root)

    md = html.unescape(md)
    md = re.sub(r"[ \t]+\n", "\n", md)          # trailing spaces
    md = re.sub(r"\n{3,}", "\n\n", md)          # collapse blank runs
    md = re.sub(r"[ \t]{2,}", " ", md)          # runaway spaces (tables use single)
    md = "\n".join(line.rstrip() for line in md.splitlines())
    return md.strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert circular HTML -> Markdown in place.")
    ap.add_argument("directory", nargs="?", default=str(DEFAULT_DIR),
                    help=f"folder of .html files (default: {DEFAULT_DIR})")
    ap.add_argument("--keep-html", action="store_true", help="do not delete the .html files")
    ap.add_argument("--dry-run", action="store_true", help="convert nothing; just report counts")
    args = ap.parse_args()

    d = Path(args.directory)
    if not d.is_dir():
        print(f"ERROR: {d} is not a directory", file=sys.stderr)
        return 2

    htmls = sorted(p for p in d.iterdir()
                   if p.is_file() and p.suffix.lower() in (".html", ".htm"))
    print(f"found {len(htmls)} html files in {d}")
    if args.dry_run:
        print("(dry-run — nothing written or deleted)")
        return 0

    converted, deleted, failed, empty = 0, 0, [], []
    for i, p in enumerate(htmls, 1):
        try:
            md = html_to_md(p.read_bytes())
        except Exception as e:  # noqa: BLE001
            failed.append((p.name, repr(e)))
            continue
        if len(md.strip()) < 5:                 # nothing meaningful came out
            empty.append(p.name)
            continue
        out = p.with_suffix(".md")
        out.write_text(md, encoding="utf-8")
        converted += 1
        # delete ONLY after the .md is on disk and non-empty
        if not args.keep_html and out.exists() and out.stat().st_size > 0:
            p.unlink()
            deleted += 1
        if i % 300 == 0:
            print(f"  ... {i}/{len(htmls)}")

    print("\n=== summary ===")
    print(f"converted -> .md : {converted}")
    print(f"html deleted     : {deleted}" + (" (kept, --keep-html)" if args.keep_html else ""))
    print(f"empty (skipped, html kept)  : {len(empty)}")
    print(f"errors (skipped, html kept) : {len(failed)}")
    for name, err in failed[:20]:
        print(f"    ERROR {name}: {err}")
    for name in empty[:20]:
        print(f"    EMPTY {name}")
    return 0 if not failed and not empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
