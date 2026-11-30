# OUTCOME — `2026-11-26T22-18-i14-08-verifier-gated-rism-selftrain-flywheel`

- **Status:** `FAILED` rc=1 on Colab at 2026-11-28T06:35Z, `TypeError: 'PosixPath' object is not subscriptable` in the bootstrap-run script (no HF eval/run JSON landed). Session stopped cleanly.
- **Verdict:** **DISCARD (run failed; hypothesis untested)** — nothing measured, no claim.
- **Scrutiny:** pure script bug (Path indexed like a str), no GPU result. Its core idea (verifier-gated pseudo-labels, 30% GT anchor, token weighting) was effectively absorbed in the shipped pseudo-label pipeline (`real_hw_pseudo`, 792 rows in the Iter 15 manifest).
- **Follow-Up:** Not requeued. Pseudo-label growth to 2–3k pages with the verifier gate is an explicit Iter 16 data item (see `experiments/2026-11-28T06-45-iter15-pro200m-64k/OUTCOME.md`, `docs/UNIOMR.md` §6); fix the `PosixPath` indexing there if the script is reused.
