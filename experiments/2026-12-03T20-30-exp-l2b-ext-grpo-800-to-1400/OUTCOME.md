# OUTCOME — EXP-L2b_ext (`800 -> 1400`, `lr=2e-6`)

**Final Status:** `STOPPED EARLY (DISCARDED at step ~35/600)`  
**Verdict:** **`DISCARD`** — Stopped immediately upon receiving Agent 2's `EXP-L2b step_000800.pt` eval showing clean saturation after `step 600` (`NS 54.23 -> 53.40`, `HWM 34.63 -> 32.98`). Freed Colab Slot 2 A100 immediately to launch **`iter22_s2`** (`17,855` pure `bekern-full` rows, `745` real-HW, `3,272` `hw_sim`, `200` hard chord-over-lyric NCs, warm-started from `EXP-L2b step_000600.pt`).
