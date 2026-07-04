"""Distribution-integrity check for the required legal files (LICENSE, NOTICE).

WHAT THIS IS
------------
A small, TRANSPARENT startup check that verifies the copyright/attribution files ship with
the distribution. If they're missing, it says so clearly. That's the whole mechanism — it
is fully documented (docs/legal-verification.md), configurable, and covered by tests.

WHAT THIS IS NOT
----------------
It is NOT a kill switch, licence enforcer, phone-home, or tamper trap. It never disables
the application, never contacts the network, never hides its reasoning, and contains no
obfuscated logic. A missing legal file is reported; by default the app still runs (WARN),
because refusing to answer a taxpayer's GST question because a text file is absent would be
a worse outcome than a loud log line. An operator who needs a hard guarantee can opt into
strict mode (see below) — that choice is theirs and is documented.

CONFIGURATION  (precedence: env > config > default)
---------------------------------------------------
  env  GST_LEGAL_CHECK = warn | error | off        (default: warn)
  yaml integrity.legal_check: warn|error|off
    - warn  : log a clear warning if a file is missing; keep running (default)
    - error : raise RuntimeError at startup if a file is missing (fail fast, fail loud)
    - off   : skip the check entirely

  CLI:  python -m gst_rag.integrity --check        # exit 1 if any file missing (for CI)
"""
from __future__ import annotations

import os
import sys

from .config import ROOT, get_settings
from .logging_utils import get_logger

log = get_logger("integrity")

# The files a complete distribution must contain. Kept here (one obvious place) on purpose.
REQUIRED_LEGAL_FILES = ("LICENSE", "NOTICE")


def missing_legal_files(root=None) -> list[str]:
    """Return the names of required legal files that are absent (empty list = all present)."""
    base = root or ROOT
    return [name for name in REQUIRED_LEGAL_FILES if not (base / name).is_file()]


def _mode() -> str:
    env = os.getenv("GST_LEGAL_CHECK")
    if env:
        return env.strip().lower()
    try:
        return str(get_settings().p("integrity", "legal_check", default="warn")).lower()
    except Exception:
        return "warn"


def _message(missing: list[str]) -> str:
    return (
        "Distribution integrity: required legal file(s) missing: "
        + ", ".join(missing)
        + ". This copy of the software appears incomplete — the LICENSE / NOTICE that "
        "state authorship and copyright are not present. Restore them from the official "
        "distribution (see docs/legal-verification.md). This is a transparency check, "
        "not a lock: set GST_LEGAL_CHECK=off to skip it, or =error to fail startup."
    )


def verify_legal_files(root=None, mode: str | None = None) -> tuple[bool, list[str]]:
    """Check the legal files. Returns (ok, missing).

    Side effect: logs a clear warning in 'warn' mode; raises RuntimeError in 'error' mode.
    'off' skips the check (returns ok=True). Never contacts the network, never mutates
    state, never disables anything.
    """
    m = (mode or _mode())
    if m == "off":
        return True, []
    missing = missing_legal_files(root)
    if not missing:
        return True, []
    if m == "error":
        raise RuntimeError(_message(missing))
    log.warning(_message(missing))          # default: warn, keep running
    return False, missing


def _main(argv: list[str]) -> int:
    """`python -m gst_rag.integrity --check` — exit 0 if all present, 1 if any missing.
    Used by CI as a distribution-completeness gate. Prints a clear, non-cryptic message."""
    from .version import banner
    print(banner())
    missing = missing_legal_files()
    if missing:
        print("FAIL: " + _message(missing), file=sys.stderr)
        return 1
    print(f"OK: legal files present ({', '.join(REQUIRED_LEGAL_FILES)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
