#!/usr/bin/env bash
# Tests scripts/render-cycle-spot.sh offline, with no AWS and no GPU: the split of the frames, and
# whole runs against a fake launcher (instances are directories: SPOT_TRANSPORT=local) and a fake
# menger-app: the split, the frames brought home, resume after an interruption, the termination on
# every way out, the assembly. The runs need xvfb-run, ImageMagick and ffmpeg.
# Run: scripts/test-render-cycle-spot.sh
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPTS/render-cycle-spot.sh"
# shellcheck source=/dev/null
source "$SCRIPT"   # for split_ranges and DEFAULT_HDRI; main does not run
set +e             # the sourced script's set -e would end this run at the first expected failure
FAILURES=0

TEST_DIR="$(mktemp -d)"
cleanup_test() {
    pkill -TERM -f "$TEST_DIR" 2> /dev/null   # whatever a test left running
    rm -rf "$TEST_DIR"
}
trap cleanup_test EXIT

report() { # report <description> <exit-status>
    if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; FAILURES=$((FAILURES + 1)); fi
}
holds() { "$@"; }
expect_equal() { # expect_equal <description> <actual> <expected>
    local status=0
    [ "$2" = "$3" ] || { status=1; echo "  expected '$3', got '$2'"; }
    report "$1" "$status"
}

# ---- the split ----

expect_equal "5,400 frames, chunks of 60, 4 parts, equal frame counts, on chunk borders" \
    "$(split_ranges 5400 60 4 30 "" 14 | awk '{ printf "%s:%s ", $1, $2 }')" "0:1320 1320:2700 2700:4020 4020:5400 "
expect_equal "...estimated at 14 s/frame without a profile" \
    "$(split_ranges 5400 60 4 30 "" 14 | awk '{ print $3 }' | paste -sd' ')" "18480 19320 18480 19320"
expect_equal "a last chunk that is short: 10 frames, chunks of 4, 3 parts: 4+4+2 frames" \
    "$(split_ranges 10 4 3 10 "" 1 | awk '{ printf "%s:%s ", $1, $2 }')" "0:4 4:8 8:10 "

# 40 frames at 10 fps: t < 1 s costs 100 ms a frame, the rest 300 ms; the parts get equal cost
printf '0 100\n1 300\n' > "$TEST_DIR/profile.txt"
expect_equal "a cost profile moves the border so that both parts cost the same (cost 5,200 and 4,800)" \
    "$(split_ranges 40 2 2 10 "$TEST_DIR/profile.txt" 1 | awk '{ printf "%s:%s:%s ", $1, $2, $3 }')" "0:24:5 24:40:5 "
cat > "$TEST_DIR/table.md" <<'EOF'
Frame budget 2026-11-28 18:00

| scene | t | warm ms/frame |
|---|---|---|
| DimensionLadder | 0 | 100 |
| DimensionLadder | 1 | 300 |

Mean: 200.0 ms/frame.
EOF
expect_equal "the table of frame-budget.sh is a profile too" \
    "$(split_ranges 40 2 2 10 "$TEST_DIR/table.md" 1 | awk '{ printf "%s:%s ", $1, $2 }')" "0:24 24:40 "
! split_ranges 40 2 2 10 "$TEST_DIR/nothing.txt" 1 > /dev/null 2>&1; report "a profile that is not there fails" $?

# ---- argument checks (exit 2) ----

mkdir -p "$TEST_DIR/stage/bin" "$TEST_DIR/stage/lib" "$TEST_DIR/tex/assets/hdri"
touch "$TEST_DIR/stage/lib/app.jar" "$TEST_DIR/tex/$DEFAULT_HDRI"
FAKE_APP="$TEST_DIR/stage/bin/menger-app"
FAKE_SPOT="$TEST_DIR/fake-spot"
echo '#!/bin/sh' > "$FAKE_APP"; chmod +x "$FAKE_APP"
echo '#!/bin/sh' > "$FAKE_SPOT"; chmod +x "$FAKE_SPOT"
COMMON=(--texture-dir "$TEST_DIR/tex" --width 16 --height 9 --seconds 4 --fps 10 --chunk 2)

expect_usage_error() { # expect_usage_error <description> <message fragment> <arguments after BIN SCENE>
    local description="$1" fragment="$2" out status=0
    shift 2
    out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene "$@" 2>&1)" || status=$?
    if [ "$status" -eq 2 ] && grep -qF -- "$fragment" <<< "$out"; then status=0; else status=1; fi
    report "$description" "$status"
}
expect_usage_error "no --out" "give --out" --seconds 4
expect_usage_error "no --seconds" "give --seconds" --out "$TEST_DIR/o"
expect_usage_error "--instances 0" "--instances must be a positive integer" --out "$TEST_DIR/o" --seconds 4 --instances 0
expect_usage_error "--price-per-hour x" "--price-per-hour must be a positive number" \
    --out "$TEST_DIR/o" --seconds 4 --price-per-hour x
expect_usage_error "unknown option" "unknown option: --bogus" --bogus
expect_usage_error "more instances than chunks" "more than the 20 chunks" \
    --out "$TEST_DIR/o" "${COMMON[@]}" --instances 21
holds [ ! -e "$TEST_DIR/o" ]; report "...none of them created --out" $?
out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$TEST_DIR/no-such-app" Scene --out "$TEST_DIR/o" "${COMMON[@]}" 2>&1)"
[ "$?" -eq 1 ] && grep -qF "launcher not found" <<< "$out"; report "a missing launcher: exit 1" $?
out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene.scala --out "$TEST_DIR/o" "${COMMON[@]}" 2>&1)"
[ "$?" -eq 1 ] && grep -qF "a scene file is not shipped" <<< "$out"; report "a .scala scene: exit 1, not shipped" $?

# ---- whole runs: a fake launcher, a fake instance per directory, a fake menger-app ----

export FAKE_DIR="$TEST_DIR/fake" KILL_GRACE_SECONDS=1 SPOT_TRANSPORT=local TERMINATE_RETRY_SECONDS=1
mkdir -p "$FAKE_DIR"
# --launch-only: makes an instance (a directory, "the ip") and prints INSTANCE_READY; --terminate
# ends it (and its render). FAKE_DIR/fail_launch_<part> fails that part's first launch.
cat > "$FAKE_SPOT" <<'EOF'
#!/bin/bash
state_dir="$NVIDIA_SPOT_TERRAFORM_DIR"
part="$(basename "$state_dir")"
case " $* " in
  *" --terminate "*)
    echo "terminate $part" >> "$FAKE_DIR/events"
    if [ -e "$FAKE_DIR/fail_terminate" ]; then exit 1; fi
    for pid_file in "$state_dir"/home.*/split/pid; do
      [ -s "$pid_file" ] && kill -TERM -- "-$(cat "$pid_file")" 2> /dev/null
    done
    rm -f "$state_dir/state"
    exit 0 ;;
  *" --launch-only "*)
    echo "launch $part $state_dir" >> "$FAKE_DIR/events"
    mkdir -p "$state_dir"
    touch "$state_dir/state"
    if [ -e "$FAKE_DIR/fail_launch_$part" ]; then rm -f "$FAKE_DIR/fail_launch_$part"; echo "no capacity" >&2; exit 1; fi
    home="$state_dir/home.$(date +%s%N)"
    mkdir -p "$home"
    echo "INSTANCE_READY $home i-$part-$$"
    exit 0 ;;
esac
exit 2
EOF
# Writes --frames PNGs like the app; FAKE_DIR/error_at, die_at, hang_at name a --start-t at which it
# logs an ERROR (exit 0), takes the instance down for good (once), or hangs.
cat > "$FAKE_APP" <<'EOF'
#!/bin/bash
frames=""; start=""; end=""; pattern=""
while [ $# -gt 0 ]; do
  case "$1" in
    --frames) frames="$2" ;; --start-t) start="$2" ;; --end-t) end="$2" ;; --save-name) pattern="$2" ;;
  esac
  shift
done
echo "$start $end $frames" >> "$FAKE_DIR/calls"
write=$frames
if [ "$start" = "$(cat "$FAKE_DIR/error_at" 2> /dev/null)" ]; then
  echo "10:00:00.000 ERROR x.WithAnimation - frame failed" >&2
  write=0
fi
if [ "$start" = "$(cat "$FAKE_DIR/die_at" 2> /dev/null)" ] && [ ! -e "$FAKE_DIR/died" ]; then
  sleep 3
  touch "$FAKE_DIR/died" "$HOME/.gone"
  kill -TERM -- "-$(cat "$HOME/split/pid")"
  sleep 30
fi
if [ "$start" = "$(cat "$FAKE_DIR/hang_at" 2> /dev/null)" ]; then
  echo "$HOME" > "$FAKE_DIR/hanging"
  sleep 60 &
  wait
fi
i=0
while [ "$i" -lt "$write" ]; do
  convert "$FAKE_DIR/base.png" -set comment "start=$start i=$i" "$(printf "$pattern" "$i")"
  i=$((i + 1))
done
EOF
convert -size 8x8 xc:red "$FAKE_DIR/base.png"
missing_tools=""
for tool in xvfb-run convert ffmpeg rsync; do command -v "$tool" > /dev/null || missing_tools+=" $tool"; done
if [ -n "$missing_tools" ]; then
    echo "SKIP: missing tools:$missing_tools: the whole-run tests"
    [ "$FAILURES" -eq 0 ] || { echo "$FAILURES failed"; exit 1; }
    exit 0
fi

events() { local n; n="$(grep -c "^$1" "$FAKE_DIR/events" 2> /dev/null)"; echo "${n:-0}"; }
calls() { wc -l < "$FAKE_DIR/calls" 2> /dev/null || echo 0; }
frame_names() { (cd "$1/frames" && ls) | paste -sd' '; }
frame_comment() { identify -format '%c' "$1"; }
ALL_FRAMES="$(printf 'f_%05d.png ' $(seq 0 39))"
reset_fake() { rm -rf "$FAKE_DIR/events" "$FAKE_DIR/calls" "$FAKE_DIR"/{error_at,die_at,hang_at,died,hanging,fail_terminate,fail_launch_*}; }

run_spot() { # run_spot <out dir> <arguments...>: sets RUN_OUT and RC
    local out_dir="$1"
    shift
    RUN_OUT="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$out_dir" "${COMMON[@]}" \
        --instances 4 --sync-seconds 1 --retry-delay 0 --launch-timeout 60 "$@" 2>&1)"
    RC=$?
}

# --dry-run: the plan and the commands, nothing launched, nothing created
reset_fake
run_spot "$TEST_DIR/dry" --dry-run
expect_equal "--dry-run: exit 0" "$RC" 0
grep -qF "part 0: frames 0 to 9 (10 frames)" <<< "$RUN_OUT" && grep -qF "part 3: frames 30 to 39 (10 frames)" <<< "$RUN_OUT" \
    && grep -qF -- "--frames 0:10" <<< "$RUN_OUT" && grep -qF "Dry run: nothing was launched." <<< "$RUN_OUT"
report "...it prints the four parts, the instance's command and says nothing was launched" $?
holds [ ! -e "$FAKE_DIR/events" ] && holds [ ! -e "$TEST_DIR/dry" ]
report "...no instance was launched and no directory was made" $?

# a whole cycle on 4 instances, with the video
reset_fake
GOOD="$TEST_DIR/good"
run_spot "$GOOD" --video "$TEST_DIR/good.mp4"
expect_equal "4 instances: exit 0" "$RC" 0
expect_equal "...4 launches" "$(events launch)" 4
expect_equal "...4 terminations" "$(events terminate)" 4
expect_equal "...four terraform states of their own" "$(grep '^launch' "$FAKE_DIR/events" | awk '{ print $3 }' | sort -u | wc -l)" 4
expect_equal "...all 40 frames are home, nothing else" "$(frame_names "$GOOD")" "${ALL_FRAMES% }"
expect_equal "...every chunk was rendered once (20 calls)" "$(calls)" 20
expect_equal "...f_00025.png is chunk 12's local frame 1: the global time grid" \
    "$(frame_comment "$GOOD/frames/f_00025.png")" "start=2.400000 i=1"
holds [ -s "$TEST_DIR/good.mp4" ]; report "...the video exists" $?
grep -qF "scene=Scene" "$GOOD/run.params"; report "...run.params is stamped" $?
grep -qE "4 instance launches" <<< "$RUN_OUT" && grep -qE "wall time of this run" <<< "$RUN_OUT" \
    && grep -qE "instance hours, about \\$" <<< "$RUN_OUT"
report "...the summary has the launches, the instance hours and the estimated cost" $?
holds [ ! -e "$GOOD"/spot/part_0.live ] && holds [ ! -e "$GOOD"/spot/tf/0/state ]
report "...no instance is marked live" $?
holds [ -f "$GOOD/spot/part_0/attempt1/logs/chunk_0.log" ]; report "...the instance's chunk logs came home" $?

# a rerun with everything home launches nothing
: > "$FAKE_DIR/events"
run_spot "$GOOD" --video "$TEST_DIR/good2.mp4"
expect_equal "a rerun into the same --out: exit 0" "$RC" 0
expect_equal "...it launches nothing" "$(events launch)" 0
holds [ -s "$TEST_DIR/good2.mp4" ]; report "...the video is made again" $?
run_spot "$GOOD" --fps 20 --seconds 2
expect_equal "a rerun with other parameters: exit 2" "$RC" 2

# an instance is lost in the middle of its part: the part goes again, for the missing frames only
reset_fake
echo "2.400000" > "$FAKE_DIR/die_at"
LOST="$TEST_DIR/lost"
run_spot "$LOST"
expect_equal "the instance of part 2 dies during chunk 12: exit 0" "$RC" 0
expect_equal "...5 launches and 5 terminations" "$(events launch) $(events terminate)" "5 5"
expect_equal "...all 40 frames are home" "$(frame_names "$LOST")" "${ALL_FRAMES% }"
holds [ -f "$LOST/spot/part_2/attempt2/run.sh" ] && grep -qF -- "--frames 24:30" "$LOST/spot/part_2/attempt2/run.sh" \
    && ! grep -qF -- "--frames 20:" "$LOST/spot/part_2/attempt2/run.sh"
report "...the second instance is asked for frames 24:30 only" $?
expect_equal "...chunks 10 and 11 were rendered once (the frames came home before the instance died)" \
    "$(grep -c '^2.000000\|^2.200000' "$FAKE_DIR/calls")" 2
expect_equal "...21 calls: 20, chunk 12 twice, chunks 13 and 14 once, minus 13 and 14 of the first instance" "$(calls)" 21
grep -q "lost" "$LOST/spot/attempts.tsv" && grep -q "ok" "$LOST/spot/attempts.tsv"
report "...the summary records the lost attempt and the good one" $?

# a render that fails every time: the part gives up after its attempts, the others finish, nothing is left running
reset_fake
echo "1.400000" > "$FAKE_DIR/error_at"
BAD="$TEST_DIR/bad"
run_spot "$BAD" --max-attempts 2 --video "$TEST_DIR/bad.mp4"
expect_equal "chunk 7 (part 1) fails on every instance: exit 1" "$RC" 1
expect_equal "...part 1 launched twice, the others once, all terminated" "$(events launch) $(events terminate)" "5 5"
grep -qF "gave up after 2 attempts; missing: 14:20" <<< "$RUN_OUT"; report "...the message names the missing range" $?
holds [ ! -e "$TEST_DIR/bad.mp4" ]; report "...no video" $?
expect_equal "...frames 0 to 13 and 20 to 39 are home" "$(frame_names "$BAD" | wc -w)" 34
# the cause is fixed, the same command goes on: one instance, for the missing frames only
rm -f "$FAKE_DIR/error_at"
: > "$FAKE_DIR/events"
run_spot "$BAD" --video "$TEST_DIR/bad.mp4"
expect_equal "the same command after the fix: exit 0" "$RC" 0
expect_equal "...it launches one instance only" "$(events launch)" 1
expect_equal "...all 40 frames are home" "$(frame_names "$BAD")" "${ALL_FRAMES% }"
holds [ -s "$TEST_DIR/bad.mp4" ]; report "...the video exists" $?

# a launch that fails: its instance is terminated anyway (a failed apply leaves resources), then it goes again
reset_fake
touch "$FAKE_DIR/fail_launch_3"
LAUNCH="$TEST_DIR/launch"
run_spot "$LAUNCH"
expect_equal "the first launch of part 3 fails: exit 0" "$RC" 0
expect_equal "...5 launches, 5 terminations" "$(events launch) $(events terminate)" "5 5"
grep -qF "the launch failed: no capacity" <<< "$RUN_OUT"; report "...the message has the launcher's last lines" $?

# a termination that fails is reported with the command, and fails the run
reset_fake
touch "$FAKE_DIR/fail_terminate"
STUCK="$TEST_DIR/stuck"
run_spot "$STUCK" --instances 1
expect_equal "terminate fails: exit 1" "$RC" 1
grep -qF "could not terminate the instance of part 0" <<< "$RUN_OUT" && grep -qF -- "--terminate" <<< "$RUN_OUT"
report "...it names the command to do it by hand" $?
holds [ -e "$STUCK/spot/part_0.live" ]; report "...the instance stays marked live" $?
rm -f "$FAKE_DIR/fail_terminate"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$STUCK" > /dev/null 2>&1
expect_equal "--reap terminates it: exit 0" "$?" 0
holds [ ! -e "$STUCK/spot/part_0.live" ]; report "...it is not live any more" $?

# TERM while the instances render: the workers stop, every instance is terminated, exit 143
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
SIG="$TEST_DIR/signalled"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$SIG" "${COMMON[@]}" --instances 4 \
    --sync-seconds 1 --retry-delay 0 > "$TEST_DIR/signalled.out" 2>&1 &
SCRIPT_PID=$!
for _ in $(seq 1 300); do [ -s "$FAKE_DIR/hanging" ] && break; sleep 0.1; done
sleep 2
kill -TERM "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "TERM during the render: exit 143" "$?" 143
expect_equal "...4 launches, 4 terminations" "$(events launch) $(events terminate)" "4 4"
holds [ ! -e "$SIG/spot/part_1.live" ] && holds [ ! -e "$SIG/spot/part_2.live" ]; report "...no instance is marked live" $?
grep -qF "terminating all instances" "$TEST_DIR/signalled.out"; report "...it says it is terminating" $?
holds [ "$(find "$SIG/frames" -name 'f_*.png' | wc -l)" -ge 20 ]; report "...the frames of the other parts are home (at least 20)" $?
sleep 3
! pgrep -f "$SIG/spot/tf" > /dev/null 2>&1; report "...nothing of the run is left" $?

# --reap on states that a killed run left
reset_fake
REAP="$TEST_DIR/reap"
mkdir -p "$REAP/spot/tf/0" "$REAP/spot/tf/1"
touch "$REAP/spot/tf/0/state" "$REAP/spot/tf/1/state"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$REAP" > /dev/null 2>&1
expect_equal "--reap: exit 0" "$?" 0
expect_equal "...it terminates both states" "$(events terminate)" 2
holds [ ! -e "$REAP/spot/tf/0/state" ] && holds [ ! -e "$REAP/spot/tf/1/state" ]; report "...they are gone" $?

# Over ssh the command goes to `bash -s` on stdin (the instance's login shell is fish): a fake ssh
# that records its arguments and runs what it is given.
mkdir -p "$TEST_DIR/bin"
cat > "$TEST_DIR/bin/ssh" <<'EOF'
#!/bin/bash
echo "$@" > "$FAKE_DIR/ssh.args"
exec bash -s
EOF
chmod +x "$TEST_DIR/bin/ssh"
# shellcheck disable=SC2016  # the command is meant to expand on the "instance"
PATH="$TEST_DIR/bin:$PATH" SPOT_TRANSPORT=ssh remote_run 10.1.2.3 \
    'for i in 1 2; do echo "$((i * 21))" > "$FAKE_DIR/ssh.out"; done'
expect_equal "ssh transport: the command ran as bash on stdin" "$(cat "$FAKE_DIR/ssh.out")" 42
grep -qF "ubuntu@10.1.2.3 bash -s" "$FAKE_DIR/ssh.args" && grep -qF "BatchMode=yes" "$FAKE_DIR/ssh.args" \
    && grep -qF "UserKnownHostsFile=/dev/null" "$FAKE_DIR/ssh.args"
report "...as ubuntu@host, without prompts, with bash -s" $?

# ---- what the real launcher gets: syntax, and a build-free user-data ----

bash -n "$SCRIPTS/nvidia-spot.sh"; report "nvidia-spot.sh parses" $?
grep -qF -- "--launch-only" "$SCRIPTS/nvidia-spot.sh" && grep -qF -- "--no-build" "$SCRIPTS/nvidia-spot.sh" \
    && grep -qF "NVIDIA_SPOT_TERRAFORM_DIR" "$SCRIPTS/nvidia-spot.sh"
report "...it has --launch-only, --no-build and NVIDIA_SPOT_TERRAFORM_DIR" $?
if command -v terraform > /dev/null; then
    mkdir -p "$TEST_DIR/tf"
    cp "$SCRIPTS/../terraform/user-data.sh" "$TEST_DIR/tf/"
    render_user_data() { (cd "$TEST_DIR/tf" && echo "templatefile(\"user-data.sh\", {menger_branch=\"b\", build_menger=$1})" \
        | terraform console 2> /dev/null); }
    grep -q "git clone" <<< "$(render_user_data true)"; report "...it has the clone" $?
    ! grep -q "git clone" <<< "$(render_user_data false)" && grep -q "Initialization complete" <<< "$(render_user_data false)"
    report "...with build_menger=false there is no clone and the init still completes" $?
else
    echo "SKIP: terraform is not installed: the user-data rendering"
fi

echo
if [ "$FAILURES" -eq 0 ]; then echo "All render-cycle-spot tests passed"; else echo "$FAILURES failed"; exit 1; fi
