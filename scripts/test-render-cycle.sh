#!/usr/bin/env bash
# Tests scripts/render-cycle.sh offline: argument checks, and whole runs with a fake launcher
# instead of the app (no GPU; the runs need xvfb-run, ImageMagick and a private lock).
# Run: scripts/test-render-cycle.sh
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPTS/render-cycle.sh"
# shellcheck source=/dev/null
source "$SCRIPT"   # for DEFAULT_HDRI; main does not run
set +e             # the sourced script's set -e would end this run at the first expected failure
FAILURES=0

TEST_DIR="$(mktemp -d)"
trap 'rm -rf "$TEST_DIR"' EXIT

report() { # report <description> <exit-status>
    if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; FAILURES=$((FAILURES + 1)); fi
}
holds() { "$@"; }   # a command to chain with &&, so that $? is the chain
expect_equal() { # expect_equal <description> <actual> <expected>
    local status=0
    [ "$2" = "$3" ] || { status=1; echo "  expected '$3', got '$2'"; }
    report "$1" "$status"
}

FAKE="$TEST_DIR/fake"
echo '#!/bin/sh' > "$FAKE"; chmod +x "$FAKE"
mkdir -p "$TEST_DIR/tex/assets/hdri"
touch "$TEST_DIR/tex/$DEFAULT_HDRI"
COMMON=(--texture-dir "$TEST_DIR/tex" --width 16 --height 9)

# ---- argument checks (exit 2, the message names the problem) ----

expect_usage_error() { # expect_usage_error <description> <message fragment> <args after BIN SCENE...>
    local description="$1" fragment="$2" out status=0
    shift 2
    out="$("$SCRIPT" "$FAKE" Scene "${COMMON[@]}" "$@" 2>&1)" || status=$?
    if [ "$status" -eq 2 ] && grep -qF -- "$fragment" <<< "$out"; then status=0; else status=1; fi
    report "$description" "$status"
}
expect_usage_error "no --seconds" "give --seconds" --out "$TEST_DIR/o"
expect_usage_error "no --out" "give --out" --seconds 1
expect_usage_error "--seconds 0" "--seconds must be a positive number" --out "$TEST_DIR/o" --seconds 0
expect_usage_error "--seconds abc" "--seconds must be a positive number" --out "$TEST_DIR/o" --seconds abc
expect_usage_error "--fps 0" "--fps must be a positive number" --out "$TEST_DIR/o" --seconds 1 --fps 0
expect_usage_error "--chunk 0" "--chunk must be a positive integer" --out "$TEST_DIR/o" --seconds 1 --chunk 0
expect_usage_error "--chunk 2.5" "--chunk must be a positive integer" --out "$TEST_DIR/o" --seconds 1 --chunk 2.5
expect_usage_error "--timeout-per-frame 0" "--timeout-per-frame must be a positive integer" \
    --out "$TEST_DIR/o" --seconds 1 --timeout-per-frame 0
expect_usage_error "less than one frame" "is less than one frame" --out "$TEST_DIR/o" --seconds 0.01 --fps 10
expect_usage_error "unknown option" "unknown option: --bogus" --bogus

# ---- missing prerequisites (exit 1, before any render) ----

run_script() { # run_script <args...>: sets RUN_OUT and RC
    RUN_OUT="$("$SCRIPT" "$@" 2>&1)"; RC=$?
}
run_script "$TEST_DIR/no-such-launcher" Scene --seconds 1 --out "$TEST_DIR/o" "${COMMON[@]}"
[ "$RC" -eq 1 ] && grep -qF "launcher not found or not executable" <<< "$RUN_OUT"
report "a missing launcher: exit 1" $?
run_script "$FAKE" Scene --seconds 1 --out "$TEST_DIR/o" --texture-dir "$TEST_DIR/tex" --hdri assets/hdri/other.hdr
[ "$RC" -eq 1 ] && grep -qF "assets/hdri/other.hdr is missing" <<< "$RUN_OUT"
report "a missing HDRI: exit 1, names it" $?
run_script "$FAKE" "$TEST_DIR/Missing.scala" --seconds 1 --out "$TEST_DIR/o" "${COMMON[@]}"
[ "$RC" -eq 1 ] && grep -qF "scene file not found" <<< "$RUN_OUT"
report "a .scala file that does not exist: exit 1" $?
if ! command -v ffmpeg > /dev/null; then
    run_script "$FAKE" Scene --seconds 1 --out "$TEST_DIR/o" "${COMMON[@]}" --video "$TEST_DIR/v.mp4"
    [ "$RC" -eq 1 ] && grep -qF "ffmpeg is not installed" <<< "$RUN_OUT"
    report "--video without ffmpeg: exit 1" $?
fi
touch "$TEST_DIR/file-not-dir"
run_script "$FAKE" Scene --seconds 1 --out "$TEST_DIR/file-not-dir/o" "${COMMON[@]}"
[ "$RC" -eq 1 ] && grep -qF "is not writable" <<< "$RUN_OUT"
report "an --out that cannot be created: exit 1, not writable" $?
[ ! -e "$TEST_DIR/o" ]; report "nothing was created before the checks passed" $?

# ---- whole runs with a fake launcher ----

# Writes --frames PNGs with the local numbering to --save-name and appends "start end frames" to
# a call log; each frame carries "start=<--start-t> i=<local index>" as its PNG comment. FAKE_MODE acts on the call whose --start-t is FAKE_BAD_START: error (an ERROR line,
# exit 0), short (all frames but the last, exit 0), hang.
cat > "$FAKE" <<'EOF'
#!/bin/sh
frames=""; start=""; end=""; pattern=""
while [ $# -gt 0 ]; do
  case "$1" in
    --frames) frames="$2" ;; --start-t) start="$2" ;; --end-t) end="$2" ;; --save-name) pattern="$2" ;;
  esac
  shift
done
echo "$start $end $frames" >> "$FAKE_DIR/calls"
write=$frames
if [ "$start" = "$FAKE_BAD_START" ]; then
  case "$FAKE_MODE" in
    error) echo "10:00:00.000 ERROR x.WithAnimation - frame failed" >&2 ;;
    short) write=$((frames - 1)) ;;
    hang) sleep 60 & echo $! > "$FAKE_DIR/sleep.pid"; wait ;;
  esac
fi
i=0
while [ "$i" -lt "$write" ]; do
  convert "$FAKE_DIR/base.png" -set comment "start=$start i=$i" "$(printf "$pattern" "$i")"
  i=$((i + 1))
done
EOF
chmod +x "$FAKE"

calls() { wc -l < "$TEST_DIR/calls" 2> /dev/null || echo 0; }
call_starts() { cut -d' ' -f1 "$TEST_DIR/calls" | paste -sd' '; }
frame_comment() { identify -format '%c' "$1"; }
frame_names() { (cd "$1/frames" && ls) | paste -sd' '; }
mtimes() { stat -c %y "$1"/frames/f_0000[0-3].png "$1"/frames/f_0000[89].png; }

run_cycle() { # run_cycle <out dir> <args...>: sets RUN_OUT and RC
    local out_dir="$1"; shift
    RUN_OUT="$("$SCRIPT" "$FAKE" Scene --out "$out_dir" "${COMMON[@]}" "$@" 2>&1)"
    RC=$?
}

missing_tools=""
for tool in xvfb-run convert; do
    command -v "$tool" > /dev/null || missing_tools+=" $tool"
done
if [ -n "$missing_tools" ]; then
    echo "SKIP: missing tools:$missing_tools: the whole-run tests with a fake launcher"
else
    export FAKE_DIR="$TEST_DIR" GPU_LOCK="$TEST_DIR/lock" KILL_GRACE_SECONDS=1
    export RUNNER_PROBE=false RUNNER_POLL_SECONDS=1
    convert -size 8x8 xc:red "$TEST_DIR/base.png"
    GOOD="$TEST_DIR/good"
    EXPECTED_NAMES="f_00000.png f_00001.png f_00002.png f_00003.png f_00004.png f_00005.png f_00006.png f_00007.png f_00008.png f_00009.png"

    run_cycle "$GOOD" --seconds 1 --fps 10 --chunk 4
    expect_equal "T=1 s, 10 fps, chunk 4: exit 0" "$RC" 0
    expect_equal "...three calls" "$(calls)" 3
    expect_equal "...f_00000.png to f_00009.png exist, nothing else" "$(frame_names "$GOOD")" "$EXPECTED_NAMES"
    expect_equal "...the calls start at t = 0, 0.4 and 0.8" "$(call_starts)" "0.000000 0.400000 0.800000"
    expect_equal "...the last call ends at t = 0.9, with 2 frames" "$(tail -n 1 "$TEST_DIR/calls")" "0.800000 0.900000 2"
    expect_equal "...f_00005.png is chunk 1's local frame 1" "$(frame_comment "$GOOD/frames/f_00005.png")" "start=0.400000 i=1"
    expect_equal "...f_00000.png is chunk 0's local frame 0" "$(frame_comment "$GOOD/frames/f_00000.png")" "start=0.000000 i=0"
    expect_equal "...f_00009.png is the last chunk's local frame 1" "$(frame_comment "$GOOD/frames/f_00009.png")" "start=0.800000 i=1"
    holds [ ! -d "$GOOD/work/chunk_0" ] && holds [ -f "$GOOD/logs/chunk_0.log" ] && holds [ -f "$GOOD/logs/chunk_2.log" ]
    report "...work directories are gone, the chunk logs are kept" $?
    grep -q "progress: 10 of 10 frames" <<< "$RUN_OUT"
    report "...a progress line after every chunk" $?
    grep -qF "ffmpeg -y -framerate 10 -i $GOOD/frames/f_%05d.png -c:v libx264 -pix_fmt yuv420p -frames:v 10" <<< "$RUN_OUT"
    report "...without --video the ffmpeg command is printed" $?

    run_cycle "$GOOD" --seconds 1 --fps 10 --chunk 4
    expect_equal "a rerun: exit 0" "$RC" 0
    expect_equal "...makes no call" "$(calls)" 3

    CALLS_BEFORE="$(calls)"
    run_cycle "$GOOD" --seconds 1 --fps 20 --chunk 4
    expect_equal "a rerun with another --fps: exit status 2" "$RC" 2
    grep -qF "fps was '10', now '20'" <<< "$RUN_OUT" && grep -qF "$GOOD" <<< "$RUN_OUT"
    report "...the message names the parameter and the directory" $?
    RUN_OUT="$("$SCRIPT" "$FAKE" OtherScene --out "$GOOD" "${COMMON[@]}" --seconds 1 --fps 10 --chunk 4 2>&1)"; RC=$?
    expect_equal "a rerun with another scene: exit status 2" "$RC" 2
    grep -qF "scene was 'Scene', now 'OtherScene'" <<< "$RUN_OUT"
    report "...the message names the scene" $?
    run_cycle "$GOOD" --seconds 1 --fps 10 --chunk 4 --width 32
    expect_equal "a rerun with another --width: exit status 2" "$RC" 2
    expect_equal "...nothing was rendered" "$(calls)" "$CALLS_BEFORE"

    BEFORE="$(mtimes "$GOOD")"
    rm -f "$GOOD/frames/f_00005.png"
    run_cycle "$GOOD" --seconds 1 --fps 10 --chunk 4
    expect_equal "f_00005.png deleted, rerun: exit 0" "$RC" 0
    expect_equal "...exactly one more call" "$(calls)" 4
    expect_equal "...for chunk 1 (t = 0.4 to 0.7)" "$(tail -n 1 "$TEST_DIR/calls")" "0.400000 0.700000 4"
    expect_equal "...f_00005.png is back" "$(frame_names "$GOOD")" "$EXPECTED_NAMES"
    expect_equal "...frames of chunks 0 and 2 keep their modification times" "$(mtimes "$GOOD")" "$BEFORE"

    : > "$TEST_DIR/calls"
    BAD="$TEST_DIR/bad_error"
    FAKE_MODE=error FAKE_BAD_START=0.400000 run_cycle "$BAD" --seconds 1 --fps 10 --chunk 4
    expect_equal "an ERROR line in chunk 1: exit status 1" "$RC" 1
    expect_equal "...frames of chunk 0 exist" "$(frame_names "$BAD")" "f_00000.png f_00001.png f_00002.png f_00003.png"
    holds [ -d "$BAD/work/chunk_1" ] && holds [ -f "$BAD/logs/chunk_1.log" ] && holds [ -f "$BAD/work/chunk_1/l_00000.png" ]
    report "...work/chunk_1, its frames and its log are still there" $?
    grep -qF "chunk 1" <<< "$RUN_OUT" && grep -qF "frames 4 to 7" <<< "$RUN_OUT" \
        && grep -qF "logs/chunk_1.log" <<< "$RUN_OUT"
    report "...the message names the chunk, its frame range and the log" $?
    expect_equal "...chunk 2 was not tried" "$(calls)" 2

    run_cycle "$BAD" --seconds 1 --fps 10 --chunk 4
    expect_equal "the rerun after fixing the cause: exit 0" "$RC" 0
    expect_equal "...renders chunks 1 and 2 only" "$(calls)" 4
    expect_equal "...all frames exist" "$(frame_names "$BAD")" "$EXPECTED_NAMES"
    grep -q "ERROR" "$BAD/logs/chunk_1.log" && holds [ -f "$BAD/logs/chunk_1.attempt2.log" ] \
        && ! grep -q "ERROR" "$BAD/logs/chunk_1.attempt2.log"
    report "...the failed attempt's log is kept, the retry has its own (chunk_1.attempt2.log)" $?
    holds [ ! -d "$BAD/work/chunk_1" ] && ls -d "$BAD"/work/chunk_1.old.* > /dev/null 2>&1
    report "...the failed work directory was set aside, not deleted" $?

    # Every chunk waits while the CI runner works (CI has the GPU's priority): here it is busy for
    # the first five probes. The wait (5 s) is not part of the chunk's timeout (4 frames x 1 s),
    # nor of the mean time per frame it reports.
    : > "$TEST_DIR/calls"
    echo 0 > "$TEST_DIR/probes"
    WAITED="$TEST_DIR/waited"
    export BUSY_PROBES=5
    # shellcheck disable=SC2016  # the probe is shell code that runs later
    BUSY_PROBE='n="$(cat "$FAKE_DIR/probes")"; echo $((n + 1)) > "$FAKE_DIR/probes"
        [ "$n" -lt "$BUSY_PROBES" ]'
    RUNNER_PROBE="$BUSY_PROBE" \
        run_cycle "$WAITED" --seconds 0.4 --fps 10 --chunk 4 --timeout-per-frame 1
    expect_equal "a busy CI runner that turns idle: exit 0" "$RC" 0
    expect_equal "...the chunk was rendered once, after the wait" "$(calls)" 1
    expect_equal "...the runner was probed until it was idle (6 probes)" \
        "$(cat "$TEST_DIR/probes")" $((BUSY_PROBES + 1))
    waited_seconds="$(sed -n 's/^going on: .* after \([0-9]*\) s$/\1/p' <<< "$RUN_OUT")"
    mean_seconds="$(sed -n 's/^progress: 4 of 4 frames, mean \([0-9.]*\) s.frame.*$/\1/p' \
        <<< "$RUN_OUT")"
    awk -v waited="${waited_seconds:-0}" -v mean="${mean_seconds:-999}" -v probes="$BUSY_PROBES" \
        'BEGIN { exit !(waited >= probes && mean * 4 < waited) }'
    status=$?
    report "...the chunk's ${mean_seconds} s/frame x 4 exclude the ${waited_seconds} s waited" \
        "$status"
    grep -qE '^waiting: the CI runner is working' <<< "$RUN_OUT" \
        && grep -qE '^going on: the CI runner is idle again after [0-9]+ s' <<< "$RUN_OUT"
    report "...one line when it starts to wait and one when it goes on" $?
    line_of() { grep -nE "$1" <<< "$RUN_OUT" | head -n 1 | cut -d: -f1; }
    status=0
    [ "$(line_of '^chunk 0:')" -lt "$(line_of '^waiting')" ] || status=1
    [ "$(line_of '^waiting')" -lt "$(line_of '^progress')" ] || status=1
    report "...the waiting lines sit between the chunk's announcement and its progress" "$status"

    : > "$TEST_DIR/calls"
    SHORT="$TEST_DIR/bad_short"
    FAKE_MODE=short FAKE_BAD_START=0.400000 run_cycle "$SHORT" --seconds 1 --fps 10 --chunk 4
    expect_equal "3 of 4 frames in chunk 1, exit 0: exit status 1" "$RC" 1
    grep -qF "first missing local frame 3 (global frame 7)" <<< "$RUN_OUT"
    report "...the message names the first missing frame" $?
    expect_equal "...no global frame of chunk 1" "$(frame_names "$SHORT")" "f_00000.png f_00001.png f_00002.png f_00003.png"

    HANG="$TEST_DIR/bad_hang"
    FAKE_MODE=hang FAKE_BAD_START=0.000000 run_cycle "$HANG" --seconds 0.1 --fps 10 --chunk 1 --timeout-per-frame 1
    expect_equal "a chunk that outlives its timeout: exit status 1" "$RC" 1
    grep -qF "timed out after 1 s" <<< "$RUN_OUT"
    report "...the message says so" $?
    ! kill -0 "$(cat "$TEST_DIR/sleep.pid")" 2> /dev/null; report "...the hung launcher's child is gone" $?

    # An interrupted run kills the render, keeps what exists and exits 130; the lock is free.
    INT="$TEST_DIR/interrupted"
    rm -f "$TEST_DIR/sleep.pid"
    FAKE_MODE=hang FAKE_BAD_START=0.400000 "$SCRIPT" "$FAKE" Scene --out "$INT" "${COMMON[@]}" \
        --seconds 1 --fps 10 --chunk 4 > /dev/null 2>&1 &
    SCRIPT_PID=$!
    for _ in $(seq 1 100); do [ -s "$TEST_DIR/sleep.pid" ] && break; sleep 0.1; done
    kill -TERM "$SCRIPT_PID"
    wait "$SCRIPT_PID"; STATUS=$?
    expect_equal "TERM during chunk 1: the script exits 130" "$STATUS" 130
    ! kill -0 "$(cat "$TEST_DIR/sleep.pid")" 2> /dev/null; report "...the render is gone with it" $?
    flock -n "$TEST_DIR/lock" true; report "...the GPU lock is free" $?
    expect_equal "...the frames of chunk 0 are kept" "$(frame_names "$INT")" "f_00000.png f_00001.png f_00002.png f_00003.png"
    holds [ -d "$INT/work/chunk_1" ]; report "...the work directory of chunk 1 is kept" $?

    : > "$TEST_DIR/calls"
    ONE="$TEST_DIR/one"
    run_cycle "$ONE" --seconds 0.5 --fps 10 --chunk 4
    expect_equal "T=0.5 s, 10 fps, chunk 4: exit 0" "$RC" 0
    expect_equal "...a chunk of 4 and a chunk of 1" "$(awk '{ print $3 }' "$TEST_DIR/calls" | paste -sd' ')" "4 1"
    expect_equal "...the single-frame chunk has --start-t equal to --end-t" \
        "$(tail -n 1 "$TEST_DIR/calls")" "0.400000 0.400000 1"

    # --frames FROM:TO: disjoint ranges of one cycle (render-cycle-spot.sh renders one per
    # instance); the chunk grid stays global and is cut at the range's ends.
    : > "$TEST_DIR/calls"
    PART="$TEST_DIR/part"
    run_cycle "$PART" --seconds 1 --fps 10 --chunk 4 --frames 3:9
    expect_equal "--frames 3:9, chunk 4: exit 0" "$RC" 0
    expect_equal "...chunks 0 (1 frame), 1 (4) and 2 (1) are cut at the range" \
        "$(awk '{ print $1 ":" $3 }' "$TEST_DIR/calls" | paste -sd' ')" "0.300000:1 0.400000:4 0.800000:1"
    expect_equal "...only frames 3 to 8 exist" "$(frame_names "$PART")" \
        "f_00003.png f_00004.png f_00005.png f_00006.png f_00007.png f_00008.png"
    expect_equal "...f_00005.png is chunk 1's local frame 1, as in a whole run" \
        "$(frame_comment "$PART/frames/f_00005.png")" "start=0.400000 i=1"
    grep -qF "progress: 6 of 6 frames" <<< "$RUN_OUT" && ! grep -qF "ffmpeg" <<< "$RUN_OUT"
    report "...progress counts the range, no video command" $?
    grep -qF "frames 3 to 8 of 10 exist" <<< "$RUN_OUT"
    report "...it says which frames exist" $?
    run_cycle "$PART" --seconds 1 --fps 10 --chunk 4 --frames 3:9
    expect_equal "...a rerun of the range: exit 0, makes no call" "$RC$(calls)" "03"
    run_cycle "$PART" --seconds 1 --fps 10 --chunk 4 --frames 0:3
    expect_equal "a second range into the same --out: exit 0" "$RC" 0
    expect_equal "...its chunk 0 call has 3 frames" "$(tail -n 1 "$TEST_DIR/calls")" "0.000000 0.200000 3"
    holds [ -f "$PART/logs/chunk_0.log" ] && holds [ -f "$PART/logs/chunk_0.attempt2.log" ]
    report "...the second chunk 0 keeps its own log" $?
    CALLS_BEFORE="$(calls)"
    "$SCRIPT" /no/such/launcher Scene --out "$PART" "${COMMON[@]}" --seconds 1 --fps 10 --chunk 4 \
        --assemble > "$TEST_DIR/assemble.out" 2>&1
    expect_equal "--assemble with frames 0 to 8 present: exit 1" "$?" 1
    grep -qF "1 of 10 frames are missing" "$TEST_DIR/assemble.out" && grep -qF "9:10" "$TEST_DIR/assemble.out"
    report "...it names the missing range (9:10)" $?
    run_cycle "$PART" --seconds 1 --fps 10 --chunk 4 --frames 9:10
    expect_equal "the last range: exit 0" "$RC" 0
    RUN_OUT="$("$SCRIPT" /no/such/launcher Scene --out "$PART" "${COMMON[@]}" --seconds 1 --fps 10 --chunk 4 \
        --assemble 2>&1)"; RC=$?
    expect_equal "--assemble with all frames present, without a launcher: exit 0" "$RC" 0
    grep -qF "all 10 frames exist; to make a video:" <<< "$RUN_OUT"
    report "...it prints the ffmpeg command" $?
    expect_equal "...it rendered nothing" "$(calls)" "$((CALLS_BEFORE + 1))"
    expect_usage_error "--frames 5" "--frames must be FROM:TO" --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 5
    expect_usage_error "--frames a:b" "--frames must be FROM:TO" --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames a:b
    expect_usage_error "--frames 5:5" "is an empty range" --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 5:5
    expect_usage_error "--frames 8:3" "is an empty range" --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 8:3
    expect_usage_error "--frames 0:11 of 10 frames" "reaches beyond the cycle's 10 frames" \
        --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 0:11
    expect_usage_error "--frames 0:5 with --video" "--video needs the whole cycle" \
        --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 0:5 --video "$TEST_DIR/v.mp4"
    expect_usage_error "--assemble with --frames" "--assemble checks the whole cycle" \
        --out "$TEST_DIR/o" --seconds 1 --fps 10 --frames 0:5 --assemble
    [ ! -e "$TEST_DIR/o" ]; report "...none of them created --out" $?

    if command -v ffmpeg > /dev/null; then
        run_cycle "$GOOD" --seconds 1 --fps 10 --chunk 4 --video "$TEST_DIR/out.mp4"
        holds [ "$RC" -eq 0 ] && holds [ -s "$TEST_DIR/out.mp4" ]
        report "--video out.mp4 with all frames present: the file exists" $?
        # frames/ holds more than F frames (an earlier, longer run into the same --out): the video
        # takes F of them
        LONG="$TEST_DIR/long"
        run_cycle "$LONG" --seconds 1 --fps 10 --chunk 4
        for extra in 10 11 12 13 14; do
            cp "$LONG/frames/f_00000.png" "$(printf '%s/frames/f_%05d.png' "$LONG" "$extra")"
        done
        run_cycle "$LONG" --seconds 1 --fps 10 --chunk 4 --video "$TEST_DIR/long.mp4"
        expect_equal "frames/ holds 15 frames, F = 10, --video: exit 0" "$RC" 0
        if command -v ffprobe > /dev/null; then
            expect_equal "...the video has 10 frames, not 15" \
                "$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$TEST_DIR/long.mp4")" 10
        else
            echo "SKIP: ffprobe is not installed: the frame count of the video"
        fi

        # paths with spaces: the printed command is copy-pasteable, with the real output path
        SPACED="$TEST_DIR/sp ace"
        run_cycle "$SPACED/o" --seconds 0.3 --fps 10 --chunk 4 --video "$SPACED/v.mp4"
        expect_equal "paths with spaces: exit 0" "$RC" 0
        holds [ -s "$SPACED/v.mp4" ]; report "...the video exists" $?
        grep -qF "$(printf '%q ' ffmpeg -y -framerate 10 -i "$SPACED/o/frames/f_%05d.png" -c:v libx264 -pix_fmt yuv420p -frames:v 3 "$SPACED/v.mp4")" <<< "$RUN_OUT"
        report "...the ffmpeg command is printed quoted, with the video path" $?
    else
        echo "SKIP: ffmpeg is not installed: the --video cases"
    fi
fi

echo
if [ "$FAILURES" -eq 0 ]; then echo "All render-cycle tests passed"; else echo "$FAILURES failed"; exit 1; fi
