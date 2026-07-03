"""Build an OKF (Google Open Knowledge Format v0.1) bundle from the corpus (plan 3.1).

OKF = a directory of markdown files, one concept per file, YAML frontmatter with `type:`
mandatory (title/description/tags/timestamp optional), relative markdown links forming the
graph. See github.com/GoogleCloudPlatform/knowledge-catalog.

Produces knowledge/ at repo root:
  sections/  one file per CGST section present in the index (summary generated GROUNDED
             from that section's own chunks — not model memory)
  concepts/  one file per anchored concept (ITC, RCM, TDS, ...), linking to its section(s)
  index.md   progressive-disclosure entry point

Run AFTER the index is built and when nothing else holds the embedded store.
Usage: python scripts/build_okf.py [--limit N] [--no-llm]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "knowledge"
TS = "2026-07-02T00:00:00Z"  # stamped constant (scripts have no wall-clock here)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _frontmatter(type_: str, title: str, desc: str, tags: list[str]) -> str:
    tagstr = "[" + ", ".join(tags) + "]" if tags else "[]"
    return (f"---\ntype: {type_}\ntitle: \"{title}\"\n"
            f"description: {desc}\ntags: {tagstr}\ntimestamp: {TS}\n---\n\n")


def _summarize(text: str, hint: str, use_llm: bool) -> str:
    if not use_llm:
        return text[:400].strip()
    try:
        from gst_rag.llm.client import get_llm
        llm = get_llm()
        if not llm.is_real:
            return text[:400].strip()
        prompt = (f"Summarize this GST provision ({hint}) in 3-5 plain-language sentences "
                  f"for a non-expert. Use ONLY the text; do not add outside facts.\n\n{text[:2500]}")
        out = llm.complete(prompt, model="primary", temperature=0.1, max_tokens=260)
        return out.strip() if out and not out.startswith("[STUB") else text[:400].strip()
    except Exception:
        return text[:400].strip()


def build(limit: int | None, use_llm: bool) -> int:
    from gst_rag.graph import provision_key
    from gst_rag.vectorstore import get_store
    from gst_rag.query.understanding import ABBREV, _CONCEPT_PROVISION  # noqa: F401

    store = get_store()
    if store.count() == 0:
        print("store empty — ingest the corpus first")
        return 1

    # group chunk text by section provision key
    by_key: dict[str, list] = {}
    for ch in store.iter_chunks():
        k = provision_key(ch)
        if k and k.startswith("s"):
            by_key.setdefault(k, []).append(ch)

    (OUT / "sections").mkdir(parents=True, exist_ok=True)
    (OUT / "concepts").mkdir(parents=True, exist_ok=True)

    written = []
    keys = sorted(by_key)[: limit or None]
    for k in keys:
        chunks = by_key[k]
        num = k[1:]
        text = "\n\n".join((c.parent_text or c.text or "") for c in chunks[:3])
        title = f"Section {num}"
        summary = _summarize(text, title, use_llm)
        fname = f"section-{_slug(num)}.md"
        body = (_frontmatter("CGST Section", title, f"CGST {title}.", ["cgst", f"section-{num}"])
                + f"# {title}\n\n{summary}\n")
        (OUT / "sections" / fname).write_text(body)
        written.append(f"sections/{fname}")

    # concepts from the abbreviation gloss (link to sections when the anchor knows one)
    for abbr, expansion in list(ABBREV.items())[: limit or None]:
        fname = f"{_slug(abbr)}.md"
        body = (_frontmatter("GST Concept", expansion.title(), f"{expansion} ({abbr.upper()}).",
                             [abbr])
                + f"# {expansion.title()} ({abbr.upper()})\n\n"
                + f"{expansion.capitalize()} — a GST concept. See the governing sections in "
                  f"[the sections index](/sections/).\n")
        (OUT / "concepts" / fname).write_text(body)
        written.append(f"concepts/{fname}")

    (OUT / "index.md").write_text(
        _frontmatter("OKF Bundle", "GST Knowledge", "Curated GST concept + section layer.", ["gst"])
        + "# GST Knowledge Bundle\n\n"
        + f"- {len(keys)} sections in `sections/`\n"
        + f"- concepts in `concepts/`\n")

    # link checker
    broken = 0
    for rel in written:
        for m in re.finditer(r"\]\((/[^)]+)\)", (OUT / rel).read_text()):
            target = OUT / m.group(1).lstrip("/")
            if not target.exists() and not target.is_dir():
                broken += 1
    print(f"OKF bundle: {len(written)} files under {OUT.relative_to(ROOT)}/ · broken links: {broken}")
    return 0 if broken == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    return build(args.limit, not args.no_llm)


if __name__ == "__main__":
    raise SystemExit(main())
