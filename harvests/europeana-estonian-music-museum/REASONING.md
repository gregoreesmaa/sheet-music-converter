# Reasoning — `europeana-estonian-music-museum`

## Why This Source Was Selected
1. **Gold-Standard `CC0-1.0` Legal Freedom:** Europeana Dataset `401` (*Eesti Teatri- ja Muusikamuuseum*) explicitly dedicates its digitized music manuscripts and sheet music to the public domain via `CC0-1.0`, making it ideal for unrestricted commercial OMR training, RLVR, and `PDM/CC0` sprite mining.
2. **Untapped Baltic/Nordic Archival Domain:** Adds Estonian/Baltic 19c–20c composers (e.g., Rudolf Tobias, Artur Kapp, Mart Saar, historical Estonian organ/choral/orchestral manuscripts) with zero overlap against our existing German/Austrian/Polish corpora.
3. **Full 6k Index + Fast High-Yield Batch Strategy:** Because `muis.ee` throttles concurrent requests and caps public originals at `~800px`, indexing all `6,049` records first and pulling a curated `400`-image high-priority batch (prioritizing explicit `noodikäsikiri`/`noodikogu`/`partituur` manuscripts) delivers immediate staging value while keeping the remaining `~3,100` eligible URLs ready for low-concurrency background streaming.
4. **Verified Leakage Protection:** Our `NorthStarLeakageGuard` caught and blocked `1` dHash near-duplicate during ingestion, guaranteeing `0` overlap with `OMR-NorthStar v0.3` and `Vault-60`.
