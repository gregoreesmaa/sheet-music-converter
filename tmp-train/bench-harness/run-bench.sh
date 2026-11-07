#!/usr/bin/env bash
# bench-harness: reproducible wall-clock comparison of the release
# photo-degrade binary on small inputs, CPU backend vs `--gpu`.
#
# Methodology (deliberately boring so numbers compare across runs):
#   * release binary only (pixel loops are 10-50x slower in debug);
#   * fixed inputs (inputs/*.png), fixed --seed, fixed flags; per-file
#     seeds keep outputs bit-identical regardless of thread count;
#   * PHOTO_DEGRADE_TIMING=1 captures per-stage ms on stderr (tick! lines);
#   * one untimed warmup per backend (GPU pipeline compile + FS cache),
#     then one timed measured run; wall time from the monotonic clock
#     around the binary invocation, per-stage sums parsed from stderr.
#
# Usage: bash tmp-train/bench-harness/run-bench.sh
# Env overrides: SEED (default 7), BENCH_FORMAT (default jpeg).
set -euo pipefail

HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HARNESS/../.." && pwd)"
BIN="$ROOT/data-gen/photo-degrade/target/release/photo-degrade"
SEED="${SEED:-7}"
BENCH_FORMAT="${BENCH_FORMAT:-jpeg}"

cargo build --release --manifest-path "$ROOT/data-gen/photo-degrade/Cargo.toml"

run_pass() {
    # $1 = label (cpu|gpu), $2 = out subdir; extra flags follow.
    local label="$1" outdir="$2"; shift 2
    local rundir="$HARNESS/runs/$outdir" warmdir="$HARNESS/runs/.warmup-$label"
    rm -rf "$warmdir" "$rundir"
    # Warmup (untimed, discarded): GPU pipeline compile + page cache.
    PHOTO_DEGRADE_TIMING=1 "$BIN" --input "$HARNESS/inputs" \
        --out-dir "$warmdir" --seed "$SEED" --format "$BENCH_FORMAT" "$@" >/dev/null 2>&1
    rm -rf "$warmdir"
    # Measured run.
    local start end wall_ms
    start=$(date +%s%N)
    PHOTO_DEGRADE_TIMING=1 "$BIN" --input "$HARNESS/inputs" \
        --out-dir "$rundir" --seed "$SEED" --format "$BENCH_FORMAT" \
        --suffix "_$label" "$@" 2>"$HARNESS/runs/$label-timing.log"
    end=$(date +%s%N)
    wall_ms=$(awk "BEGIN { printf \"%.1f\", ($end - $start) / 1000000 }")
    echo "$label wall_ms=$wall_ms (log runs/$label-timing.log, out runs/$outdir/)"
}

echo "== bench-harness =="
echo "binary: $BIN"
echo "inputs: $HARNESS/inputs (seed=$SEED format=$BENCH_FORMAT)"
"$BIN" --version 2>/dev/null || true
nproc 2>/dev/null || true
run_pass cpu cpu-local
run_pass gpu gpu-local --gpu

echo "== per-stage sums (ms across the 3 pages) =="
for label in cpu gpu; do
    echo "--- $label ---"
    awk '{ gsub(/:/, "", $2); ms[ $2 ] += $(NF-1); n[ $2 ]++ }
         END { for (s in ms) printf "  %-14s total=%8.1f  n=%d\n", s, ms[s], n[s] }' \
        "$HARNESS/runs/$label-timing.log" | sort
done
