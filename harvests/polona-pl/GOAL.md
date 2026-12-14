# GOAL — `polona-pl` (Polona / Biblioteka Narodowa, `PL-Wn`)

- **Archive / Institution:** National Library of Poland — Polona (`polona.pl` / `polona2.pl`, RISM siglum `PL-Wn`).
- **Strategic Objective:** Harvest commercial-clean Polish Public Domain (`Domena Publiczna` / `PDM-1.0`) handwritten music manuscripts and historic engraved prints (prioritizing `19c` and `20c` `death_year <= 1950` per `VARIANCE.md v5`) to:
  1. Supply diverse real handwritten pages for unsupervised/SSL pretraining (`unlabeled_hw` / `hw-corpus-50k` / `hw-corpus-20c21c` / `mega_corpus_200gb`).
  2. Cross-join on-disk Polona works against commercial-clean digital symbolic corpora (`digital_97k_meta_index.sqlite`, `nifc_chopin`, Mutopia PD/CC-BY) to produce single-page aligned `real_hw_gold` and `pre_engraved` training pairs.
  3. Supply high-confidence noisy-student `real_hw_pseudo` pages where exact symbolic ground truth is unavailable.
- **Guardrails:** Strictly `PDM-1.0` / `Domena Publiczna` with commercial-use permission, `composer_death_year <= 1950` & `lyricist_death_year <= 1950`, polite rate-limiting & TDM opt-out compliance on `polona2.pl`, zero `gallica.bnf.fr` / `CC-BY-NC`, and zero overlap with `OMR-NorthStar v0.3`, `Vault-60`, `suite31_hw`, or `gate20`.
