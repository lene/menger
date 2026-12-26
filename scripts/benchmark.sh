#!/usr/bin/env bash
# Performance trend benchmark: renders representative scenes with the packaged binary and
# compares each scene's cost, normalised by a calibration render, against perf-baseline.json.
#
# Same concept as the in-process perf gates (io.github.lene.qa.RelativeBenchmark): every scene
# run is bracketed by calibration runs (cal, s1, cal, s2, ..., cal), and each round's ratio
# scene / mean(adjacent calibrations) cancels drift from throttling and background load. Over
# ROUNDS rounds, the median of those ratios (relative to the baseline) and a sign-test
# confidence interval decide: PASS if the whole interval is within THRESHOLD, FAIL if the whole
# interval is beyond it, INCONCLUSIVE otherwise or if the interval is too wide to trust.
# If scenes are inconclusive and none failed, those scenes alone get another ROUNDS rounds, once,
# and are judged on all of them: on a machine in use, two or three of the 14 scenes were unclear
# after 9 rounds in every CI run, and different ones from run to run.
#
# The scene / calibration ratio depends on the GPU (menger4d-L2 read 3.34x on an RTX A1000 laptop
# and 1.90x on an RTX 4060 for the same build), so perf-baseline.json keeps one entry per GPU
# model, keyed by the name `nvidia-smi --query-gpu=name --format=csv,noheader` prints (first GPU):
#   { "<gpu name>": { "<scene>": <median ratio>, ... }, ..., "legacy": { ... } }
# "legacy" holds ratios recorded before baselines were per GPU; no GPU is judged against it, and
# it is not a fallback. A GPU without an entry is not judged: the run prints the measured ratios
# and the command that records them, and exits 2 (a visible SKIP in the perf-trend suite).
#
# Usage:
#   ./scripts/benchmark.sh <menger-app-binary> [--update-baseline | --ratchet]
#
#   --update-baseline  store this run's median ratios as this GPU's baseline (other GPUs' entries
#                      stay as they are)
#   --ratchet          also lower a scene's baseline for this GPU when it conclusively improved
#
# Exit 0: every scene passed (or the baseline was updated).
# Exit 1: a scene conclusively regressed, or is conclusively over its absolute budget.
# Exit 2: nothing failed, but at least one scene was inconclusive, or this GPU has no baseline.
#
# Environment, for tests only: MENGER_BENCH_GPU_NAME replaces nvidia-smi's GPU name,
# MENGER_BENCH_BASELINE replaces the baseline file (scripts/test-benchmark-baseline.sh).
#
# Absolute budgets (arc42 §10 P1/P2) are kept as budget guards, not regression gates:
#   P1 — single-frame interactive scenes render in < 5000 ms.
#   P2 — the fast primitive/curve scenes render in < 500 ms.
# A scene fails its budget only if even its fastest round is over the ceiling.
set -euo pipefail

BINARY=${1:?"Usage: $0 <menger-app-binary> [--update-baseline | --ratchet]"}
MODE=${2:-}
SCRIPT_DIR="$(cd "$(dirname "$0")" ; pwd)"
BASELINE_FILE=${MENGER_BENCH_BASELINE:-"$SCRIPT_DIR/perf-baseline.json"}
ROUNDS=${BENCHMARK_ROUNDS:-9}   # 9 rounds: the sign-test interval is (2nd smallest, 2nd largest) at 96.1%, so one outlier round per side no longer makes a scene inconclusive (with 7 it was (min, max) and one did)
THRESHOLD=1.30                  # max slowdown vs baseline
RATCHET_THRESHOLD=0.90          # conclusive improvement needed to lower the baseline
MAX_SPREAD=2.0                  # interval wider than this: environment unstable, inconclusive

if [ ! -x "$BINARY" ]; then
  echo "ERROR: binary not found or not executable: $BINARY" >&2
  exit 1
fi

# One name per GPU; a multi-GPU machine is judged by its first GPU (single-GPU assumption).
first_gpu_name() {
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null |
    awk 'NR == 1 { gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' || true
}
GPU_NAME=${MENGER_BENCH_GPU_NAME:-$(first_gpu_name)}
if [ -z "$GPU_NAME" ]; then
  echo "ERROR: cannot determine the GPU model (nvidia-smi gave no name); baselines are per GPU" >&2
  exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

# The calibration render: the cheapest possible scene, measured exactly like the others.
CALIBRATION="--objects type=sphere:pos=0,0,0:size=0.3"
# label:args pairs (args exclude the common --headless/--save-name/--stats-json flags)
SCENES=(
  "glass-sphere:--objects type=sphere:pos=0,0,0:size=0.5:material=glass --plane y:-2"
  "diamond-sphere:--objects type=sphere:pos=0,0.5,0:size=0.3:material=diamond-dispersive:ior=2.42 --plane y:-2"
  "menger4d-L2:--objects type=menger4d:level=2:pos=0,0,0:size=0.8 --plane y:-2"
  "sierpinski4d-L2:--objects type=sierpinski4d:level=2:pos=0,0,0:size=0.8 --plane y:-2"
  "tesseract:--objects type=tesseract:pos=0,0,0:size=0.8 --plane y:-2"
  "curve:--objects type=curve:control-points=0,0,0,1,0,0,1,1,0,0,1,0:radius=0.05"
  "lsystem-tree-L3:--objects type=lsystem:preset=tree:level=3:size=0.8 --plane y:-2"
  "sphere-IBL-accum:--objects type=sphere --accumulation-frames 8"
  "caustics-glass:--objects type=sphere:ior=1.5 --caustics --caustics-photons 1000 --caustics-iterations 1 --plane y:-2"
  # Sprint 37 hot paths (menger#87). Each is well above the ~59 ms floor every render has (the
  # calibration sphere, a plain recursive-IAS sponge or a parametric surface all sit on it), so a
  # slowdown of the path itself shows. They measure the frame's render cost only: the
  # build/update cost of an animation or preview frame is not in --stats-json's frameMs
  # (arc42 §10.4 says so), and the realistic-caustics parametric scenes take over a minute.
  "level-mix-1:--objects type=tesseract-sponge:level=1.5:material=glass:size=1.6 --plane y:-2"
  "level-mix-2:--objects type=tesseract-sponge:level=1.5:material=glass:pos=-1.2,0,0:size=0.8 --objects type=tesseract-sponge:level=2.5:material=glass:pos=1.2,0,0:size=0.8 --plane y:-2"
  "sponge-glass-L1.5:--objects type=sponge:level=1.5:material=glass:size=0.8 --plane y:-2"
  "recursive-ias-L3-glass:--objects type=sponge-recursive-ias:level=3:size=0.5:material=glass --plane y:-2"
  "edge-tubes-600cell:--objects type=600-cell:size=0.8:material=film:edge-material=gold:edge-radius=0.01"
)

# Renders one scene headless and prints its frame time in ms. $1 = label, $2 = args.
# Callers capture stdout, which must be the number alone; xvfb-run merges the app's stderr
# into stdout, so all app output goes to a log file.
render_ms() {
  local stats_file="$TMPDIR/$1.json" log_file="$TMPDIR/$1.log"
  rm -f "$stats_file"
  # shellcheck disable=SC2086
  __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a "$BINARY" $2 \
    --headless --allow-uniform-render \
    --save-name "$TMPDIR/$1.png" --stats-json "$stats_file" \
    >"$log_file" 2>&1 || { echo "ERROR: scene $1 failed:" >&2; cat "$log_file" >&2; exit 1; }
  if [ ! -f "$stats_file" ]; then
    echo "ERROR: stats file not written for $1 (app exited before first render)" >&2
    cat "$log_file" >&2
    exit 1
  fi
  python3 -c "import json; print(json.load(open('$stats_file'))['frameMs'])"
}

echo "=== Menger Performance Benchmark ==="
echo "Binary: $BINARY"
echo "GPU: $GPU_NAME"
echo "Rounds: $ROUNDS (each scene bracketed by calibration renders)"
echo ""

RAW="$TMPDIR/raw.tsv"   # label, scene ms, calibration ms before, calibration ms after
: > "$RAW"
# Adds ROUNDS rounds of the given SCENES entries to $RAW.
measure() {
  local round entry label ms cal_before cal_after
  for round in $(seq 1 "$ROUNDS"); do
    echo "--- Round $round/$ROUNDS ---"
    cal_before=$(render_ms _calibration "$CALIBRATION")
    for entry in "$@"; do
      label="${entry%%:*}"
      ms=$(render_ms "$label" "${entry#*:}")
      cal_after=$(render_ms _calibration "$CALIBRATION")
      printf '%s\t%s\t%s\t%s\n' "$label" "$ms" "$cal_before" "$cal_after" >> "$RAW"
      echo "  $label: $ms ms (calibration $cal_before / $cal_after ms)"
      cal_before=$cal_after
    done
  done
  echo ""
}

# Judges every scene from all its rounds in $RAW; the exit status is the script's. With a file
# name in $1, scenes that are inconclusive while none failed are listed there, and the baseline
# is left alone: the ratchet waits for the final verdict.
judge() {
python3 - "$RAW" "$BASELINE_FILE" "$MODE" "$GPU_NAME" "$BINARY" "$THRESHOLD" "$RATCHET_THRESHOLD" "$MAX_SPREAD" "$1" << 'PYEOF'
import json, os, sys, tempfile
from collections import defaultdict
from math import comb

raw_file, baseline_file, mode, gpu, binary = sys.argv[1:6]
threshold, ratchet_threshold, max_spread = map(float, sys.argv[6:9])
unclear_file = sys.argv[9]
CONFIDENCE = 0.95
CEILING_P1 = 5000.0   # ms, every scene
CEILING_P2 = 500.0    # ms, the fast scenes below
P2_SCENES = {"glass-sphere", "curve", "tesseract"}

ratios, frame_ms = defaultdict(list), defaultdict(list)
for line in open(raw_file):
    label, ms, cal_before, cal_after = line.split("\t")
    ratios[label].append(float(ms) / ((float(cal_before) + float(cal_after)) / 2))
    frame_ms[label].append(float(ms))

def median(values):
    s, n = sorted(values), len(values)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

def interval(values):
    """Sign-test confidence interval for the median (same rule as RelativeBenchmark)."""
    s, n = sorted(values), len(values)
    ks = [k for k in range(1, n // 2 + 1)
          if 2 * sum(comb(n, i) for i in range(k)) / 2 ** n <= 1 - CONFIDENCE]
    k = ks[-1] if ks else 1
    return s[k - 1], s[n - k]

def load_baselines():
    """All GPUs' entries ({} if the file does not exist yet); strings (comments) are kept."""
    try:
        with open(baseline_file) as f:
            baselines = json.load(f)
    except FileNotFoundError:
        return {}
    if any(isinstance(v, (int, float)) for v in baselines.values()):
        sys.exit("ERROR: perf-baseline.json is in the old format (one baseline for every GPU); "
                 "wrap its scenes in an entry named after the GPU they were recorded on, or "
                 '"legacy" if unknown, or regenerate it with --update-baseline')
    return baselines

def save_gpu_baseline(baselines, scene_ratios):
    """Replaces only this GPU's entry; every other key stays as it is."""
    baselines[gpu] = scene_ratios
    directory = os.path.dirname(os.path.abspath(baseline_file))
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
        json.dump(baselines, f, indent=2)
        f.write("\n")
    os.replace(f.name, baseline_file)

def budget_ceiling(label):
    return CEILING_P2 if label in P2_SCENES else CEILING_P1

def over_budget(label):
    return min(frame_ms[label]) > budget_ceiling(label)

measured = {label: round(median(r), 4) for label, r in ratios.items()}
baselines = load_baselines()

if mode == "--update-baseline":
    save_gpu_baseline(baselines, measured)
    print(f"Baseline for '{gpu}' updated at {baseline_file} (scene / calibration render time):")
    print(json.dumps(measured, indent=2))
    sys.exit(0)

gpu_baseline = baselines.get(gpu)
if not isinstance(gpu_baseline, dict) or not gpu_baseline:
    print(f"=== No baseline for GPU '{gpu}' in {baseline_file}: scenes not judged ===")
    print("Measured scene / calibration ratios (median over the rounds):")
    print(json.dumps(measured, indent=2))
    print("To record them as this GPU's baseline:")
    print(f"  ./scripts/benchmark.sh {binary} --update-baseline")
    print()
    over = [f"{label} (over {budget_ceiling(label):.0f} ms budget)"
            for label in ratios if over_budget(label)]
    if over:
        print(f"OVER BUDGET: {', '.join(over)}")
        sys.exit(1)
    sys.exit(2)

print(f"=== Regression check against '{gpu}' (limit {threshold}x baseline) ===")
failed, inconclusive, improved = [], [], {}
for label, scene_ratios in ratios.items():
    if label not in gpu_baseline:
        print(f"  {label}: no baseline entry, skipping")
        continue
    relative = [r / gpu_baseline[label] for r in scene_ratios]
    med, low, high = median(relative), *interval(relative)
    if high / low > max_spread:
        verdict = f"INCONCLUSIVE (too noisy: interval spans {high / low:.2f}x)"
        inconclusive.append(label)
    elif high <= threshold:
        verdict = "PASS"
    elif low > threshold:
        verdict = "FAIL"
        failed.append(f"{label} ({med:.2f}x baseline)")
    else:
        verdict = "INCONCLUSIVE (interval straddles the limit)"
        inconclusive.append(label)
    if over_budget(label):
        ceiling = budget_ceiling(label)
        verdict += f", OVER BUDGET ({min(frame_ms[label]):.0f} ms > {ceiling:.0f} ms)"
        failed.append(f"{label} (over {ceiling:.0f} ms budget)")
    if mode == "--ratchet" and high < ratchet_threshold:
        improved[label] = measured[label]
    print(f"  {label}: {med:.2f}x baseline, CI [{low:.2f}, {high:.2f}] -> {verdict}")

if unclear_file and inconclusive and not failed:
    with open(unclear_file, "w") as f:
        f.writelines(f"{label}\n" for label in inconclusive)
    print()
    print(f"Unclear, measuring again: {', '.join(inconclusive)}")
    sys.exit(2)

if improved:
    for label, value in improved.items():
        print(f"perf ratchet: {label} improved conclusively, baseline "
              f"{gpu_baseline[label]} -> {value}")
    save_gpu_baseline(baselines, {**gpu_baseline, **improved})

print()
if failed:
    print(f"REGRESSION DETECTED in: {', '.join(failed)}")
    sys.exit(1)
if inconclusive:
    print(f"Inconclusive (too noisy to judge): {', '.join(inconclusive)}")
    sys.exit(2)
print("All scenes within limits.")
PYEOF
}

measure "${SCENES[@]}"
UNCLEAR="$TMPDIR/unclear"
: > "$UNCLEAR"
status=0
judge "$UNCLEAR" || status=$?
[ -s "$UNCLEAR" ] || exit "$status"

unclear_scenes=()
for entry in "${SCENES[@]}"; do
  if grep -qxF -- "${entry%%:*}" "$UNCLEAR"; then unclear_scenes+=("$entry"); fi
done
measure "${unclear_scenes[@]}"
judge ""
