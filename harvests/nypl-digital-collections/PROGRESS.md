# PROGRESS — `nypl-digital-collections` (NYPL Digital Collections)

- **2026-12-14 (Probe 1 — Public Web Search Endpoint):**
  - `https://digitalcollections.nypl.org/search/index?keywords=music+manuscript&filters[rights]=pd` returned an **Imperva/Incapsula anti-bot JS challenge** (`/_Incapsula_Resource?SWJIYLWA=...`, `NOINDEX, NOFOLLOW`, 951 bytes).
  - Stopped immediately per strict no-bypass policy; added `nypl.org` to `BLOCKED_DOMAINS`.
- **Next Action:** Do not scrape `digitalcollections.nypl.org`. Only revisit if a sanctioned NYPL Repo API token (`api.repo.nypl.org`) is provisioned.
