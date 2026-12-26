#!/usr/bin/env bash
# Tests the per-GPU baseline handling of scripts/benchmark.sh (lene/menger#218) without a GPU:
# a fake xvfb-run, nvidia-smi and app binary stand in for the real ones. The fake app reports
# 10 ms for the calibration scene and $FAKE_SCENE_MS (default 30) for every other scene, so every
# scene's ratio is exactly FAKE_SCENE_MS / 10.
# Run: scripts/test-benchmark-baseline.sh
set -uo pipefail
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/benchmark.sh"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
FAILURES=0
REAL_BASELINE="$(dirname "$SCRIPT")/perf-baseline.json"
REAL_BASELINE_BEFORE=$(sha256sum "$REAL_BASELINE")

mkdir "$WORK/bin"
cat > "$WORK/bin/xvfb-run" << 'EOF'
#!/usr/bin/env bash
[ "$1" = "-a" ] && shift
exec "$@"
EOF
cat > "$WORK/bin/nvidia-smi" << 'EOF'
#!/usr/bin/env bash
[ -n "${FAKE_NVIDIA_SMI_NAME:-}" ] || exit 9
echo "$FAKE_NVIDIA_SMI_NAME"
EOF
cat > "$WORK/menger-app" << 'EOF'
#!/usr/bin/env bash
args=("$@")
for i in "${!args[@]}"; do [ "${args[$i]}" = "--stats-json" ] && stats="${args[$((i + 1))]}"; done
ms=${FAKE_SCENE_MS:-30}
case "$*" in *"type=sphere:pos=0,0,0:size=0.3"*) ms=10 ;; esac
# FAKE_GLASS_MS: glass-sphere's frame times, one per render, the last one repeated.
if [ -n "${FAKE_GLASS_MS:-}" ]; then
  case "$*" in *"type=sphere:pos=0,0,0:size=0.5:material=glass"*)
    echo x >> "$FAKE_GLASS_COUNT"
    read -ra seq <<< "$FAKE_GLASS_MS"
    n=$(($(wc -l < "$FAKE_GLASS_COUNT") - 1))
    ms=${seq[$((n < ${#seq[@]} ? n : ${#seq[@]} - 1))]} ;;
  esac
fi
echo "{\"frameMs\": $ms}" > "$stats"
EOF
chmod +x "$WORK/bin/xvfb-run" "$WORK/bin/nvidia-smi" "$WORK/menger-app"

export PATH="$WORK/bin:$PATH"
export BENCHMARK_ROUNDS=3
export MENGER_BENCH_BASELINE="$WORK/baseline.json"
SCENE_COUNT=$(grep -cE '^  "[A-Za-z0-9.-]+:--' "$SCRIPT")

# Baselines: GPU A matches the fake app's ratio 3.0, GPU B would fail it (1.0), legacy is a
# stand-in for the recorded-on-unknown-hardware values, which no GPU may use.
write_baseline() {
  cat > "$MENGER_BENCH_BASELINE" << 'EOF'
{
  "GPU A": { "glass-sphere": 3.0 },
  "GPU B": { "glass-sphere": 1.0 },
  "GPU E": {},
  "legacy": { "glass-sphere": 9.0 }
}
EOF
}
baseline_value() { python3 -c "
import json, sys
d = json.load(open('$MENGER_BENCH_BASELINE'))
print(json.dumps(d$1, sort_keys=True))"; }

OUT=""
run() { OUT=$("$SCRIPT" "$WORK/menger-app" "$@" 2>&1); return $?; }
check() {   # check <description> <condition-exit-status>
  if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; FAILURES=$((FAILURES + 1)); fi
}
expect_exit() {   # expect_exit <description> <expected> <actual>
  [ "$3" -eq "$2" ]; check "$1 (exit $3, expected $2)" $?
  [ "$3" -eq "$2" ] || echo "$OUT" | tail -15
}

write_baseline
MENGER_BENCH_GPU_NAME="GPU A" run; status=$?
expect_exit "the running GPU's entry is read and judged" 0 $status
grep -q "glass-sphere: 1.00x baseline" <<< "$OUT"; check "ratio 3.0 against A's baseline 3.0 reads 1.00x" $?

MENGER_BENCH_GPU_NAME="GPU B" run; status=$?
expect_exit "another GPU's entry is ignored: B's own entry fails the same render" 1 $status

write_baseline
cp "$MENGER_BENCH_BASELINE" "$WORK/baseline.before"
MENGER_BENCH_GPU_NAME="GPU C" run; status=$?
expect_exit "a GPU without an entry is an unjudged SKIP (exit 2), not a fallback to legacy" 2 $status
grep -q "GPU C" <<< "$OUT" && grep -q "glass-sphere.*3\.0" <<< "$OUT"
check "the SKIP names the GPU and prints the measured ratios" $?
grep -q -- "--update-baseline" <<< "$OUT"; check "the SKIP prints the command to record them" $?
cmp -s "$MENGER_BENCH_BASELINE" "$WORK/baseline.before"; check "the SKIP leaves the baseline file untouched" $?

write_baseline
before=$(baseline_value '')
MENGER_BENCH_GPU_NAME="GPU C" run --ratchet; status=$?
expect_exit "--ratchet on a GPU without an entry is still SKIP" 2 $status
[ "$(baseline_value '')" = "$before" ]; check "--ratchet on a GPU without an entry writes nothing" $?

MENGER_BENCH_GPU_NAME="GPU C" FAKE_SCENE_MS=6000 run; status=$?
expect_exit "a GPU without an entry still fails a scene over the absolute budget" 1 $status

write_baseline
MENGER_BENCH_GPU_NAME="GPU C" run --update-baseline; status=$?
expect_exit "--update-baseline records the running GPU" 0 $status
[ "$(baseline_value '["GPU A"]')" = '{"glass-sphere": 3.0}' ] &&
  [ "$(baseline_value '["GPU B"]')" = '{"glass-sphere": 1.0}' ] &&
  [ "$(baseline_value '["legacy"]')" = '{"glass-sphere": 9.0}' ]
check "--update-baseline keeps the other GPUs' entries and legacy" $?
[ "$(baseline_value '["GPU C"]["glass-sphere"]')" = "3.0" ] &&
  [ "$(baseline_value '["GPU C"]' | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')" -eq "$SCENE_COUNT" ]
check "--update-baseline writes the ratios of all $SCENE_COUNT scenes under the running GPU" $?

MENGER_BENCH_GPU_NAME="GPU A" run --update-baseline; status=$?
[ "$(baseline_value '["GPU C"]["glass-sphere"]')" = "3.0" ] &&
  [ "$(baseline_value '["GPU B"]')" = '{"glass-sphere": 1.0}' ]
check "--update-baseline of A keeps the entry recorded for C and B" $?

write_baseline
MENGER_BENCH_GPU_NAME="GPU A" FAKE_SCENE_MS=15 run --ratchet; status=$?   # ratio 1.5 vs baseline 3.0
expect_exit "--ratchet on a conclusive improvement passes" 0 $status
[ "$(baseline_value '["GPU A"]')" = '{"glass-sphere": 1.5}' ] &&
  [ "$(baseline_value '["GPU B"]')" = '{"glass-sphere": 1.0}' ] &&
  [ "$(baseline_value '["legacy"]')" = '{"glass-sphere": 9.0}' ]
check "--ratchet lowers only the running GPU's entry and keeps the others" $?

write_baseline
FAKE_NVIDIA_SMI_NAME="GPU A" run; status=$?
expect_exit "without the override, the name comes from nvidia-smi" 0 $status
grep -q "glass-sphere: 1.00x baseline" <<< "$OUT"; check "nvidia-smi's name selects A's entry" $?

FAKE_NVIDIA_SMI_NAME=$'  GPU A  \nGPU B' run; status=$?
expect_exit "a multi-line nvidia-smi output selects the first GPU, whitespace trimmed" 0 $status
grep -q "glass-sphere: 1.00x baseline" <<< "$OUT"; check "the first GPU's entry (A) was used, not B's" $?

MENGER_BENCH_GPU_NAME="GPU E" run; status=$?
expect_exit "an empty GPU entry is a missing baseline (exit 2), not a pass" 2 $status
grep -q "No baseline for GPU 'GPU E'" <<< "$OUT"; check "the empty entry gets the missing-baseline message" $?

rm -f "$MENGER_BENCH_BASELINE"
MENGER_BENCH_GPU_NAME="GPU A" run; status=$?
expect_exit "a missing baseline file is a missing baseline (exit 2)" 2 $status
[ ! -e "$MENGER_BENCH_BASELINE" ]; check "the missing-baseline run does not create the file" $?
MENGER_BENCH_GPU_NAME="GPU A" run --update-baseline; status=$?
expect_exit "--update-baseline creates the missing baseline file" 0 $status
[ "$(baseline_value '' | python3 -c 'import json,sys; print(list(json.load(sys.stdin)))')" = "['GPU A']" ]
check "the new file holds only the running GPU" $?
[ "$(find "$WORK" -mindepth 1 -maxdepth 1 -name 'tmp*' | wc -l)" -eq 0 ]; check "no temp file is left next to the baseline" $?

unset FAKE_NVIDIA_SMI_NAME
run; status=$?
expect_exit "a GPU name that cannot be determined is an error, not a skip" 1 $status

# Scenes that are unclear after the first rounds are measured again, once. With 6 rounds one outlier
# makes a scene unclear; with 12 the interval drops the two outermost values of each side.
unclear_run() {   # unclear_run <name> <curve baseline> <glass-sphere times> [benchmark.sh option]
  local dir="$WORK/$1"
  mkdir "$dir"
  echo "{ \"GPU A\": { \"glass-sphere\": 3.0, \"curve\": $2 } }" > "$dir/baseline.json"
  MENGER_BENCH_GPU_NAME="GPU A" MENGER_BENCH_BASELINE="$dir/baseline.json" BENCHMARK_ROUNDS=6 \
    FAKE_GLASS_MS="$3" FAKE_GLASS_COUNT="$dir/count" \
    "$SCRIPT" "$WORK/menger-app" "${@:4}" > "$dir/out" 2>&1
  echo $? > "$dir/status"
}
unclear_result() { OUT=$(cat "$WORK/$1/out"); status=$(cat "$WORK/$1/status"); }
renders() { grep -c "^  $1: .* ms (calibration" <<< "$OUT"; }

unclear_run settles 3.0 "45 30" &
unclear_run slower 3.0 "30 45" &
unclear_run noisy 3.0 "45 30 45 30 45 30 45 30 45 30 45 30" &
unclear_run regressed 1.0 "45 30" &
unclear_run ratchet 6.0 "45 30" --ratchet &
wait

unclear_result settles
expect_exit "an unclear scene that settles in the extra rounds passes" 0 "$status"
[ "$(renders glass-sphere)" -eq 12 ] && [ "$(renders curve)" -eq 6 ]
check "only the unclear scene is measured again" $?
unclear_result slower
expect_exit "an unclear scene that proves slower in the extra rounds fails" 1 "$status"
unclear_result noisy
expect_exit "a scene still unclear after the extra rounds stays inconclusive" 2 "$status"
[ "$(renders glass-sphere)" -eq 12 ]; check "the extra rounds are added only once" $?
unclear_result regressed
expect_exit "a conclusive regression fails" 1 "$status"
[ "$(renders glass-sphere)" -eq 6 ]; check "a conclusive regression is not measured again" $?
unclear_result ratchet
expect_exit "--ratchet with an unclear scene that settles passes" 0 "$status"
[ "$(grep -c "curve: 0.50x baseline" <<< "$OUT")" -eq 2 ] &&
  [ "$(MENGER_BENCH_BASELINE="$WORK/ratchet/baseline.json" baseline_value '["GPU A"]["curve"]')" = "3.0" ]
check "--ratchet lowers a baseline only after the extra rounds" $?

[ "$(sha256sum "$REAL_BASELINE")" = "$REAL_BASELINE_BEFORE" ]
check "the tests never touched the real perf-baseline.json" $?

if (( FAILURES > 0 )); then echo "$FAILURES failure(s)"; exit 1; fi
echo "all passed"
