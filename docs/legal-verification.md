# Legal-file verification & authorship

This document explains the **distribution-integrity check** (`gst_rag/integrity.py`), why
it exists, how it is configured, and — importantly — how an **authorized owner** updates
the copyright/authorship information if ownership is ever formally transferred.

## What it is

At startup the application verifies that the required legal files ship with the
distribution:

| File | Purpose |
|------|---------|
| `LICENSE` | The licence under which the software is distributed (copyright © Jay Pokale). |
| `NOTICE`  | Authorship notice + third-party open-source attributions. |

If either is missing, the app reports it clearly. Authorship/version/build metadata is also
surfaced transparently in several places (single source of truth: `gst_rag/version.py`):

- the **About page** in the web UI,
- the API **`/health`** response (`build` block + `legal_files_ok`),
- the **startup log** banner,
- **Docker image labels** (OCI `org.opencontainers.image.*`),
- the browser **console** (a one-line attribution credit).

## Why it exists

The purpose is **transparency and completeness**, not control:

1. It makes authorship and copyright visible and hard to drop by accident — a distribution
   that has silently lost its `LICENSE`/`NOTICE` is flagged.
2. It gives operators a fast, honest signal that a build is complete before it is deployed
   (the CI pipeline runs `python -m gst_rag.integrity --check` as a gate).

### What it is **not**

It is explicitly **not** a kill switch, licence enforcer, or tamper trap. By design it:

- **never disables the application** (default mode is *warn*: it logs and keeps serving —
  refusing a taxpayer's GST question because a text file is absent would be worse),
- **never contacts the network**,
- **contains no hidden or obfuscated logic** — the whole mechanism is ~100 readable lines,
- **never mutates state**.

Any future maintainer can read `gst_rag/integrity.py` top to bottom and understand exactly
what it does. That is the point: a security-relevant mechanism that a maintainer cannot
understand is a liability, not a feature.

## Configuration

Precedence: **environment variable > config file > default**.

| Setting | Values | Effect |
|---------|--------|--------|
| env `GST_LEGAL_CHECK` | `warn` \| `error` \| `off` | overrides the config file |
| yaml `integrity.legal_check` | `warn` \| `error` \| `off` | default `warn` |

- `warn` (default): log a clear warning if a file is missing; keep running.
- `error`: raise a `RuntimeError` at startup if a file is missing (fail fast / fail loud —
  suitable for a strict production gate).
- `off`: skip the check entirely.

CLI gate (used by CI, exit 1 if any file missing):

```bash
python -m gst_rag.integrity --check
```

## Updating copyright / authorship after a formal ownership transfer

If ownership of this software is formally transferred (in writing, per section 5 of the
`LICENSE`), an authorized owner updates the copyright and authorship information as follows.
There is **no lock** preventing this — it is ordinary, documented source editing:

1. **`gst_rag/version.py`** — update `AUTHOR`, `WEBSITE`, `COPYRIGHT`, `LICENSE_NAME`
   (this is the single source of truth; the About page, `/health`, logs, and Docker labels
   all read from here).
2. **`LICENSE`** — update the copyright holder and licence terms.
3. **`NOTICE`** — update the authorship notice (keep third-party attributions intact).
4. **`frontend/src/lib/appMeta.ts`** — update `author`, `website`, `copyright` for the
   frontend console credit / About fallback.
5. **`docker/Dockerfile`** — update the `org.opencontainers.image.authors` / `vendor`
   labels.
6. Run the tests: `pytest tests/test_integrity.py` (they assert the metadata and the check
   behave correctly — update the expected author string there too if it changed).
7. Rebuild the frontend (`npm run build`) and the Docker image so the new stamp propagates.

Because everything reads from one place and nothing is obfuscated, an ownership transfer is
a small, reviewable diff — exactly as it should be.
