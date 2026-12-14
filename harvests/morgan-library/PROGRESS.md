# PROGRESS — `morgan-library` (The Morgan Library & Museum)

- **2026-12-14 (Probe 1 — HTTP / IIIF Discovery):**
  - `https://www.themorgan.org/music/manuscripts` returned **HTTP 403** with Cloudflare anti-bot challenge (`<title>Just a moment… — The Morgan Library & Museum</title>`).
  - Stopped immediately per strict no-bypass policy; added `themorgan.org` to `BLOCKED_DOMAINS`.
- **Next Action:** Do not re-probe unless Morgan Library publishes an unauthenticated bulk IIIF/open-data dump.
