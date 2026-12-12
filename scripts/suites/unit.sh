#!/bin/sh
# Suite: unit (Sprint 36 B1). Compile (fast-fail before the slower test run) + full test
# suite, extracted verbatim from the pre-push hook's former Phase 2 (compile) + Phase 3
# (sbt test). Adds failed-test-name extraction for qa-runner.sh's SUITE-line contract.
set -u
. ./standards/hooks/lib.sh

# Offline and fast, so it runs before (and independent of) the Scala/native skip below.
echo "=== Script tests ==="
if ! scripts/test-fetch-kiara-hdri.sh; then
  suite_fail unit 1 "test-fetch-kiara-hdri.sh"
  exit 1
fi
if ! scripts/test-frame-budget.sh; then
  suite_fail unit 1 "test-frame-budget.sh"
  exit 1
fi
if ! scripts/test-experiment-sheet.sh; then
  suite_fail unit 1 "test-experiment-sheet.sh"
  exit 1
fi
if ! scripts/test-render-cycle.sh; then
  suite_fail unit 1 "test-render-cycle.sh"
  exit 1
fi
if ! scripts/test-render-cycle-spot.sh; then
  suite_fail unit 1 "test-render-cycle-spot.sh"
  exit 1
fi
if ! scripts/test-sponge-caustics.sh; then
  suite_fail unit 1 "test-sponge-caustics.sh"
  exit 1
fi
if ! scripts/test-check-shadow-tint.sh; then
  suite_fail unit 1 "test-check-shadow-tint.sh"
  exit 1
fi

if ! scripts/test-benchmark-baseline.sh; then
  suite_fail unit 1 "test-benchmark-baseline.sh"
  exit 1
fi

if ! scripts/test-qa-selection.sh; then
  suite_fail unit 1 "test-qa-selection.sh"
  exit 1
fi

if [ "${HAS_SCALA:-0}" -eq 0 ] && [ "${HAS_NATIVE:-0}" -eq 0 ]; then
  suite_skip unit "no Scala or native changes"
  exit 0
fi

# `sbt test` runs Project4DGpuSuite (real CUDA calls) alongside the plain unit tests, in
# one JVM run that can't be split without restructuring the suite (Sprint 36 D1) — same
# whole-suite gating memcheck.sh already applies even though only part of its work is
# GPU-bound.
gpu_preflight_or_skip unit || exit 1

echo "=== Compiling ==="
if ! sbt compile; then
  suite_fail unit 1 "compile"
  exit 1
fi

LOG=$(mktemp)
echo "=== Tests ==="
# --warn drops ScalaTest's failure lines (it reports them at info level), which the parser below
# reads. The stderr reporter prints just the failures and the summary, and sbt shows stderr at --warn.
SCALATEST_FAILURES_ONLY='set mengerApp / Test / testOptions += Tests.Argument(TestFrameworks.ScalaTest, "-eNCXEHLOPQRM")'
{ __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a sbt "$SCALATEST_FAILURES_ONLY" test --warn 2>&1; echo "SBT_TEST_RC=$?"; } | tee "$LOG"

# sbt's last write before exiting is often a bare ANSI erase-to-end-of-line sequence with no
# trailing newline (e.g. \x1b[0J), which then glues onto the front of the marker echo on the
# same captured line -- the anchored grep below sees "\x1b[0JSBT_TEST_RC=0", not
# "SBT_TEST_RC=0" at start-of-line, and misreports a passing run as failed. Strip ANSI CSI
# sequences (colors, cursor/erase codes) before matching.
if sed 's/\x1b\[[0-9;]*[A-Za-z]//g' "$LOG" | grep -q '^SBT_TEST_RC=0$'; then
  echo "sbt test: PASSED"
  suite_pass unit
  rm -f "$LOG"
  exit 0
fi

echo "sbt test: FAILED"
# Same ANSI-stripping as the SBT_TEST_RC check above: a failed test name landing right after
# a color/erase escape sequence would otherwise leak "[31msomeTest" into the reported name.
FAILED_LINES=$(sed 's/\x1b\[[0-9;]*[A-Za-z]//g' "$LOG" | grep '\*\*\* FAILED \*\*\*' | sed 's/^\[info\] *//; s/ \*\*\* FAILED \*\*\*.*//')
COUNT=$(printf '%s\n' "$FAILED_LINES" | grep -c . || true)
rm -f "$LOG"

if [ "$COUNT" -eq 0 ]; then
  suite_fail unit 1 "build-or-unknown"
else
  NAMES=$(printf '%s\n' "$FAILED_LINES" | paste -sd';' -)
  suite_fail unit "$COUNT" "$NAMES"
fi
exit 1
