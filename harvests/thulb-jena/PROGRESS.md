# PROGRESS — `thulb-jena` (ThULB Jena)

- **2026-12-14 (Probe 1 — MyCoRe Solr & License Facet Audit):**
  - `https://collections.thulb.uni-jena.de/servlets/solr/select?q=objectType:cbu+AND+derivates:*+AND+(genre:musiknoten+OR+ArchFile_class_001:music.supplies)` returned HTTP 200 with `926` digitized music items (`671` prints, `250` handwritings, `5` estates).
  - Audited `license` Solr facet across all `926` music items: `cc_by-nc-sa_4.0: 650`, `cc_mark_1.0: 1`, `cc_by_4.0: 0`, `cc_zero_1.0: 0` (remaining ~275 unlicensed/unspecified).
  - IIIF Presentation v2 manifests (`HisBest_derivate_00000893`) omit top-level `license`/`attribution`.
- **Action Taken:** Quarantined immediately BEFORE downloading any images; added `thulb.uni-jena.de` to `BLOCKED_DOMAINS`.
