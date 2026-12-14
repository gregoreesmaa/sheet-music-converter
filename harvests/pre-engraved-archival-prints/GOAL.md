# Goal — `pre-engraved-archival-prints`

## Objective
Harvest, deduplicate, house-balance, and label (via strict multi-staff teacher decoding, dual-teacher consensus, `hw-gold-harvest` forced alignment, and unlabeled RLVR) historical and vintage **pre-engraved archival sheet music prints** (`domain="pre_engraved"`) to close the `delta_engraver` domain gap (`32.02` pts on `OMR-NorthStar v0.3`) between modern digital engravers (`MuseScore 4`, `Verovio`, `LilyPond`) and real-world 18c–21c publisher plates.

## Target Characteristics
- **Engraving-House Diversity:** Breitkopf & Härtel, Edition Peters, Durand & Cie, G. Ricordi, B. Schott's Söhne, Boosey & Hawkes, Polona (Gebethner & Wolff / PWM-PD), G. Schirmer, Novello, Belaieff/Jurgenson, plus curated LilyPond/Mutopia/NIFC vintage-plate pools.
- **Anti-Monopoly Caps (`VARIANCE.md v5`):** Per-source/house cap `<= 6,000` pages (`<= 10–25.6%` share), per-composer cap `<= 15%`, per-work cap `<= 5%`, `0` overlap with `OMR-NorthStar v0.3` (`261p`), `suite31_hw` (`45p`), `Vault-60`, `gate20`, and `mozart-k458`.
- **Target Scale & Downstream Uses:**
  1. **SFT Certified Pool (`v5`):** Pair verified `pre_engraved` GOLD (`Wave 12` XML-twin aligned + `EXP-D21` forced-aligned) and high-agreement dual-teacher consensus (`note_f1 >= 0.95`, `tok_lcs >= 0.93`, `r_meter >= 0.95`, `layer_mask=14`) with `65/35` phone-photo parity (`do_archival=0`).
  2. **Unlabeled RLVR Scale-Up (`EXP-L8`):** Scale the `44,496`-page pruned seed (`23,436` house-balanced) up to `<= 100,000` commercial-clean custom-engraved plates for `RLVR-Next` (`EXP-L8-Engraving-RLVR-100k`).
